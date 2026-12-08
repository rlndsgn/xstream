//! System suspend/resume monitor for Steam Deck OLED (SteamOS / Linux `systemd-logind`)
//! with a `CLOCK_BOOTTIME - CLOCK_MONOTONIC` sleep-jump fallback.
//!
//! When the user presses the Steam Deck Power button to sleep:
//! 1. `systemd-logind` emits `PrepareForSleep(true)` and pauses suspend while we hold our
//!    `delay` inhibitor file descriptor (up to `InhibitDelayMaxSec`, default 5s on SteamOS).
//! 2. In `<0.1 ms` — BEFORE touching SDL or Vulkan/Gamescope, racing ahead of `NetworkManager`
//!    tearing down `wlan0` — we fire `InputCommand::PauseAndSleepDisconnect` DIRECTLY onto the
//!    active WebRTC command channel so the Xbox receives the Guide (Nexus) pause press+release
//!    immediately.
//! 3. We notify `play.rs` (`PowerEvent::GoingToSleep(ack)`), which stops rumble, waits for the
//!    WebRTC pause + REST DELETE to complete, tears down audio/video cleanly, and drops `ack`.
//! 4. We immediately release the inhibitor FD (capped at 2.5s max so we never stall sleep)
//!    so the Deck enters `s2idle` smoothly.
//! 5. On wake (`PrepareForSleep(false)` or `CLOCK_BOOTTIME` jump), we re-acquire the inhibitor
//!    FD and emit `PowerEvent::WokeUp` so `play.rs` waits for Wi-Fi, resets the Vulkan surface
//!    cache, and seamlessly reconnects.

use crate::webrtc::InputCommand;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc as tokio_mpsc;
use tokio::sync::oneshot;

/// High-level OS power transition delivered to the streaming main loop.
#[derive(Debug)]
pub enum PowerEvent {
    /// OS is about to suspend. Send/drop the inner `oneshot::Sender<()>` once Xbox pause +
    /// session teardown finishes so the `systemd-logind` delay lock is released immediately.
    GoingToSleep(oneshot::Sender<()>),
    /// OS has resumed from suspend and should wait for Wi-Fi + reconnect.
    WokeUp,
}

type SharedCmdTx = Arc<Mutex<Option<tokio_mpsc::UnboundedSender<InputCommand>>>>;

/// Active OS sleep/wake monitor handle. Dropping it stops the monitor thread and releases
/// any held `systemd-logind` sleep delay inhibitor immediately.
pub struct PowerMonitor {
    rx: Receiver<PowerEvent>,
    active_cmd_tx: SharedCmdTx,
    #[cfg(target_os = "linux")]
    stop_tx: Option<oneshot::Sender<()>>,
    #[cfg(target_os = "linux")]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PowerMonitor {
    /// Starts listening for `systemd-logind` `PrepareForSleep` events on Linux/SteamOS.
    /// `wake_ui` is invoked immediately whenever a power event is queued (e.g., to push an
    /// SDL custom wake event so the main loop reacts in `<1 ms`).
    pub fn start<F>(wake_ui: F) -> Self
    where
        F: Fn() + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<PowerEvent>();
        let active_cmd_tx: SharedCmdTx = Arc::new(Mutex::new(None));

        #[cfg(target_os = "linux")]
        {
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let cmd_slot = Arc::clone(&active_cmd_tx);
            let thread = std::thread::Builder::new()
                .name("xboxstream-power".into())
                .spawn(move || {
                    linux_logind::run_monitor_thread(tx, cmd_slot, wake_ui, stop_rx);
                })
                .ok();
            Self {
                rx,
                active_cmd_tx,
                stop_tx: Some(stop_tx),
                thread,
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = (tx, wake_ui);
            Self { rx, active_cmd_tx }
        }
    }

    /// Registers (or clears) the active WebRTC `InputCommand` channel so `PrepareForSleep(true)`
    /// can fire `PauseAndSleepDisconnect` directly in `<0.1 ms` without waiting on SDL/Vulkan.
    pub fn set_active_cmd_tx(&self, cmd_tx: Option<tokio_mpsc::UnboundedSender<InputCommand>>) {
        if let Ok(mut guard) = self.active_cmd_tx.lock() {
            *guard = cmd_tx;
        }
    }

    /// Non-blocking poll for any pending OS power event.
    pub fn try_recv(&self) -> Option<PowerEvent> {
        self.rx.try_recv().ok()
    }
}

impl Drop for PowerMonitor {
    fn drop(&mut self) {
        self.set_active_cmd_tx(None);
        #[cfg(target_os = "linux")]
        {
            if let Some(tx) = self.stop_tx.take() {
                let _ = tx.send(());
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Belt-and-suspenders suspend detector comparing `CLOCK_BOOTTIME` (keeps ticking during
/// Linux `s2idle`/RAM sleep) against `CLOCK_MONOTONIC` (pauses during sleep).
///
/// If D-Bus is ever unavailable or misses a resume notification, a `>= 2000 ms` jump in
/// `(boottime - monotonic)` proves the device just woke from OS suspend.
pub struct SuspendClockDetector {
    last_offset_ms: Option<i64>,
}

impl Default for SuspendClockDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl SuspendClockDetector {
    pub fn new() -> Self {
        Self {
            last_offset_ms: read_suspend_offset_ms(),
        }
    }

    /// Re-baselines the clock delta (call after completing a known sleep/wake cycle).
    pub fn reset(&mut self) {
        self.last_offset_ms = read_suspend_offset_ms();
    }

    /// Returns `Some(slept_ms)` if the OS suspended for at least `threshold_ms` since last check.
    pub fn check_sleep_jump_ms(&mut self, threshold_ms: i64) -> Option<i64> {
        let current = read_suspend_offset_ms()?;
        self.check_with_sample(current, threshold_ms)
    }

    fn check_with_sample(&mut self, current_offset_ms: i64, threshold_ms: i64) -> Option<i64> {
        let prev = self.last_offset_ms.replace(current_offset_ms)?;
        let delta = current_offset_ms.saturating_sub(prev);
        if delta >= threshold_ms {
            Some(delta)
        } else {
            None
        }
    }
}

#[cfg(target_os = "linux")]
fn read_suspend_offset_ms() -> Option<i64> {
    unsafe {
        let mut mono = std::mem::zeroed::<libc::timespec>();
        let mut boot = std::mem::zeroed::<libc::timespec>();
        if libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut mono) != 0 {
            return None;
        }
        if libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut boot) != 0 {
            return None;
        }
        let mono_ms = (mono.tv_sec as i64) * 1000 + (mono.tv_nsec as i64) / 1_000_000;
        let boot_ms = (boot.tv_sec as i64) * 1000 + (boot.tv_nsec as i64) / 1_000_000;
        Some(boot_ms - mono_ms)
    }
}

#[cfg(not(target_os = "linux"))]
fn read_suspend_offset_ms() -> Option<i64> {
    None
}

#[cfg(target_os = "linux")]
mod linux_logind {
    use super::{PowerEvent, SharedCmdTx};
    use crate::webrtc::InputCommand;
    use futures_lite::StreamExt;
    use std::sync::mpsc::Sender;
    use std::time::{Duration, Instant};
    use tokio::sync::oneshot;
    use tracing::warn;
    use zbus::zvariant::OwnedFd;
    use zbus::{Connection, Proxy};

    /// Hard ceiling for holding the systemd-logind delay lock so we NEVER stall SteamOS sleep.
    const SLEEP_PREP_MAX_WAIT: Duration = Duration::from_millis(2500);

    pub fn run_monitor_thread<F>(
        tx: Sender<PowerEvent>,
        active_cmd_tx: SharedCmdTx,
        wake_ui: F,
        stop_rx: oneshot::Receiver<()>,
    ) where
        F: Fn() + Send + 'static,
    {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        else {
            warn!("[POWER] Failed to create Tokio runtime for sleep monitor");
            return;
        };

        rt.block_on(async move {
            if let Err(e) = monitor_loop(tx, active_cmd_tx, wake_ui, stop_rx).await {
                println!(
                    "[POWER] systemd-logind sleep monitor unavailable ({e}); using CLOCK_BOOTTIME fallback"
                );
            }
        });
    }

    async fn acquire_delay_inhibit(proxy: &Proxy<'_>) -> Option<OwnedFd> {
        match proxy
            .call::<_, _, OwnedFd>(
                "Inhibit",
                &(
                    "sleep",
                    "xboxstream",
                    "Pause Xbox game and disconnect cleanly before sleep",
                    "delay",
                ),
            )
            .await
        {
            Ok(fd) => Some(fd),
            Err(e) => {
                println!("[POWER] Could not acquire sleep delay inhibitor: {e}");
                None
            }
        }
    }

    async fn monitor_loop<F>(
        tx: Sender<PowerEvent>,
        active_cmd_tx: SharedCmdTx,
        wake_ui: F,
        mut stop_rx: oneshot::Receiver<()>,
    ) -> zbus::Result<()>
    where
        F: Fn() + Send + 'static,
    {
        let conn = Connection::system().await?;
        let proxy = Proxy::new(
            &conn,
            "org.freedesktop.login1",
            "/org/freedesktop/login1",
            "org.freedesktop.login1.Manager",
        )
        .await?;

        let mut inhibit_fd = acquire_delay_inhibit(&proxy).await;
        let mut stream = proxy.receive_signal("PrepareForSleep").await?;
        println!(
            "[POWER] SteamOS / systemd-logind sleep/wake monitor ACTIVE (delay_inhibit={})",
            inhibit_fd.is_some()
        );

        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    drop(inhibit_fd);
                    break;
                }
                maybe_msg = stream.next() => {
                    let Some(msg) = maybe_msg else {
                        break;
                    };
                    let Ok(going_to_sleep) = msg.body().deserialize::<bool>() else {
                        continue;
                    };
                    if going_to_sleep {
                        let t0 = Instant::now();
                        // CRITICAL FAST PATH: Fire Nexus-pause + clean disconnect DIRECTLY into
                        // the WebRTC thread in <0.1 ms BEFORE touching SDL/Vulkan, racing ahead
                        // of NetworkManager tearing down wlan0!
                        let sent_direct = active_cmd_tx
                            .lock()
                            .ok()
                            .and_then(|g| g.as_ref().cloned())
                            .is_some_and(|cmd_tx| {
                                cmd_tx.send(InputCommand::PauseAndSleepDisconnect).is_ok()
                            });
                        println!(
                            "[POWER] PrepareForSleep(true) -> direct_pause_sent={sent_direct}"
                        );

                        let (ack_tx, ack_rx) = oneshot::channel::<()>();
                        if tx.send(PowerEvent::GoingToSleep(ack_tx)).is_ok() {
                            wake_ui();
                            let _ = tokio::time::timeout(SLEEP_PREP_MAX_WAIT, ack_rx).await;
                        }
                        drop(inhibit_fd.take());
                        println!(
                            "[POWER] Released sleep delay inhibitor after {} ms — entering sleep.",
                            t0.elapsed().as_millis()
                        );
                    } else {
                        println!("[POWER] PrepareForSleep(false) — Steam Deck woke up!");
                        if inhibit_fd.is_none() {
                            inhibit_fd = acquire_delay_inhibit(&proxy).await;
                        }
                        if tx.send(PowerEvent::WokeUp).is_ok() {
                            wake_ui();
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_suspend_clock_jump_above_threshold() {
        let mut det = SuspendClockDetector {
            last_offset_ms: Some(1_000),
        };
        assert_eq!(det.check_with_sample(1_050, 2_000), None);
        assert_eq!(det.check_with_sample(15_250, 2_000), Some(14_200));
        assert_eq!(det.check_with_sample(15_260, 2_000), None);
    }
}
