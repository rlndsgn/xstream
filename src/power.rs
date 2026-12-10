//! System suspend/resume monitor for Steam Deck OLED (SteamOS / Linux `systemd-logind`)
//! and macOS (`IOKit` `IORegisterForSystemPower`), with OS sleep-clock jump fallbacks.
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
    #[cfg(target_os = "macos")]
    macos_handle: Option<macos_iokit::MacosPowerHandle>,
}

impl PowerMonitor {
    /// Starts listening for OS suspend/resume events (`systemd-logind` on Linux/SteamOS,
    /// `IOKit` `IORegisterForSystemPower` on macOS).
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
                .name("xstream-power".into())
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

        #[cfg(target_os = "macos")]
        {
            let cmd_slot = Arc::clone(&active_cmd_tx);
            let macos_handle = macos_iokit::start_monitor(tx, cmd_slot, wake_ui);
            Self {
                rx,
                active_cmd_tx,
                macos_handle,
            }
        }

        #[cfg(target_os = "android")]
        {
            android_lifecycle::register(tx, Arc::clone(&active_cmd_tx), wake_ui);
            Self { rx, active_cmd_tx }
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "android")))]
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
        #[cfg(target_os = "macos")]
        {
            drop(self.macos_handle.take());
        }
        #[cfg(target_os = "android")]
        {
            android_lifecycle::unregister();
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

#[cfg(any(target_os = "linux", target_os = "android"))]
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

#[cfg(target_os = "macos")]
fn read_suspend_offset_ms() -> Option<i64> {
    unsafe {
        let mut mono = std::mem::zeroed::<libc::timespec>();
        let mut uptime = std::mem::zeroed::<libc::timespec>();
        // On macOS, CLOCK_MONOTONIC keeps advancing across system sleep while CLOCK_UPTIME_RAW
        // pauses during sleep — so (mono - uptime) jumps by the exact sleep duration!
        if libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut mono) != 0 {
            return None;
        }
        if libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut uptime) != 0 {
            return None;
        }
        let mono_ms = (mono.tv_sec as i64) * 1000 + (mono.tv_nsec as i64) / 1_000_000;
        let uptime_ms = (uptime.tv_sec as i64) * 1000 + (uptime.tv_nsec as i64) / 1_000_000;
        Some(mono_ms - uptime_ms)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "android")))]
fn read_suspend_offset_ms() -> Option<i64> {
    None
}

#[cfg(target_os = "android")]
pub fn notify_android_lifecycle(going_to_sleep: bool) {
    android_lifecycle::notify(going_to_sleep);
}

#[cfg(target_os = "android")]
mod android_lifecycle {
    use super::{PowerEvent, SharedCmdTx};
    use crate::webrtc::InputCommand;
    use std::sync::Mutex;
    use std::sync::mpsc::Sender;
    use tokio::sync::oneshot;
    use tracing::info;

    struct Hook {
        tx: Sender<PowerEvent>,
        active_cmd_tx: SharedCmdTx,
        wake_ui: Box<dyn Fn() + Send + 'static>,
    }

    static HOOK: Mutex<Option<Hook>> = Mutex::new(None);

    pub fn register<F>(tx: Sender<PowerEvent>, active_cmd_tx: SharedCmdTx, wake_ui: F)
    where
        F: Fn() + Send + 'static,
    {
        if let Ok(mut g) = HOOK.lock() {
            *g = Some(Hook {
                tx,
                active_cmd_tx,
                wake_ui: Box::new(wake_ui),
            });
        }
    }

    pub fn unregister() {
        if let Ok(mut g) = HOOK.lock() {
            *g = None;
        }
    }

    pub fn notify(going_to_sleep: bool) {
        let Ok(guard) = HOOK.lock() else {
            return;
        };
        let Some(hook) = guard.as_ref() else {
            return;
        };
        if going_to_sleep {
            let sent_direct = hook
                .active_cmd_tx
                .lock()
                .ok()
                .and_then(|g| g.as_ref().cloned())
                .is_some_and(|cmd_tx| cmd_tx.send(InputCommand::PauseAndSleepDisconnect).is_ok());
            info!("[POWER] Quest Activity paused/stopped -> direct_pause_sent={sent_direct}");
            let (ack_tx, _ack_rx) = oneshot::channel::<()>();
            if hook.tx.send(PowerEvent::GoingToSleep(ack_tx)).is_ok() {
                (hook.wake_ui)();
            }
        } else {
            info!("[POWER] Quest Activity resumed -> triggering reconnect");
            if hook.tx.send(PowerEvent::WokeUp).is_ok() {
                (hook.wake_ui)();
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_iokit {
    use super::{PowerEvent, SharedCmdTx};
    use crate::platform::os::{
        XbMacosPowerMonitor, xb_macos_power_monitor_start, xb_macos_power_monitor_stop,
    };
    use crate::webrtc::InputCommand;
    use std::ffi::c_void;
    use std::sync::mpsc::Sender;
    use std::time::{Duration, Instant};
    use tokio::sync::oneshot;
    use tracing::info;

    const SLEEP_PREP_MAX_WAIT: Duration = Duration::from_millis(2000);

    struct CallbackContext {
        tx: Sender<PowerEvent>,
        active_cmd_tx: SharedCmdTx,
        wake_ui: Box<dyn Fn() + Send + 'static>,
    }

    pub struct MacosPowerHandle {
        raw: *mut XbMacosPowerMonitor,
        ctx_ptr: *mut CallbackContext,
    }

    unsafe impl Send for MacosPowerHandle {}

    impl Drop for MacosPowerHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { xb_macos_power_monitor_stop(self.raw) };
                self.raw = std::ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                unsafe { drop(Box::from_raw(self.ctx_ptr)) };
                self.ctx_ptr = std::ptr::null_mut();
            }
        }
    }

    extern "C" fn on_power_event(userdata: *mut c_void, going_to_sleep: i32) {
        if userdata.is_null() {
            return;
        }
        let ctx = unsafe { &*(userdata as *const CallbackContext) };
        if going_to_sleep != 0 {
            let t0 = Instant::now();
            // Immediately fire Nexus-pause + clean disconnect into the WebRTC thread (<0.1 ms)
            // before macOS tears down Wi-Fi for lid sleep.
            let sent_direct = ctx
                .active_cmd_tx
                .lock()
                .ok()
                .and_then(|g| g.as_ref().cloned())
                .is_some_and(|cmd_tx| cmd_tx.send(InputCommand::PauseAndSleepDisconnect).is_ok());
            info!("[POWER] macOS IOKit SystemWillSleep -> direct_pause_sent={sent_direct}");

            let (ack_tx, mut ack_rx) = oneshot::channel::<()>();
            if ctx.tx.send(PowerEvent::GoingToSleep(ack_tx)).is_ok() {
                (ctx.wake_ui)();
                let deadline = Instant::now() + SLEEP_PREP_MAX_WAIT;
                while Instant::now() < deadline {
                    match ack_rx.try_recv() {
                        Ok(()) | Err(oneshot::error::TryRecvError::Closed) => break,
                        Err(oneshot::error::TryRecvError::Empty) => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                }
            }
            info!(
                "[POWER] macOS IOKit sleep handoff completed in {} ms",
                t0.elapsed().as_millis()
            );
        } else {
            info!("[POWER] macOS IOKit SystemHasPoweredOn — Mac woke up!");
            if ctx.tx.send(PowerEvent::WokeUp).is_ok() {
                (ctx.wake_ui)();
            }
        }
    }

    pub fn start_monitor<F>(
        tx: Sender<PowerEvent>,
        active_cmd_tx: SharedCmdTx,
        wake_ui: F,
    ) -> Option<MacosPowerHandle>
    where
        F: Fn() + Send + 'static,
    {
        let ctx = Box::new(CallbackContext {
            tx,
            active_cmd_tx,
            wake_ui: Box::new(wake_ui),
        });
        let ctx_ptr = Box::into_raw(ctx);
        let raw = unsafe { xb_macos_power_monitor_start(on_power_event, ctx_ptr.cast::<c_void>()) };
        if raw.is_null() {
            unsafe { drop(Box::from_raw(ctx_ptr)) };
            return None;
        }
        info!("[POWER] macOS IOKit sleep/wake monitor ACTIVE");
        Some(MacosPowerHandle { raw, ctx_ptr })
    }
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
                    "xstream",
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

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_power_monitor_and_suspend_clock_work_cleanly() {
        assert!(read_suspend_offset_ms().is_some());
        let mon = PowerMonitor::start(|| {});
        assert!(mon.try_recv().is_none());
        drop(mon);
    }
}
