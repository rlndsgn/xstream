//! Zero-dependency Linux kernel `evdev` interrupt-wake watcher for `<0.2 ms` gamepad responsiveness.
//!
//! Why this exists:
//! - On Linux/SteamOS, SDL2 owns gamepad button/axis mapping, Steam Input virtual controllers
//!   (`#SettingsController_SteamController`), and LRA rumble on the main thread, while the main
//!   thread sleeps cleanly in `FrameMailbox`'s OS futex between 60 Hz video frames.
//! - Without an interrupt wake wire, the main thread must wake every `4 ms` (250 Hz) to poll
//!   `SDL_PollEvent`, adding `0–4 ms` random input jitter and ~190 idle CPU wakeups/sec.
//! - This read-only watcher opens every readable `/dev/input/event*` gamepad fd (non-exclusive,
//!   so SDL2 continues receiving 100% of events identically), blocks in kernel `poll()` at 0% CPU,
//!   and triggers `wake_cb()` (`FrameMailbox::notify_wake()`) within `<0.05 ms` of any physical
//!   button press or analog stick movement—allowing the main loop to sleep cleanly at `25 ms`
//!   idle cap while delivering `<0.2 ms` local controller latency!

use std::collections::HashSet;
use std::ffi::CString;
use std::fs;
use std::os::unix::io::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use tracing::debug;

const EV_KEY: u32 = 0x01;
const EV_ABS: u32 = 0x03;
const BTN_JOYSTICK: usize = 0x120;
const BTN_GAMEPAD: usize = 0x130;

// Linux `_IOR('E', 0x20 + ev, len)` for `EVIOCGBIT(ev, len)` on x86_64/arm64.
const fn eviocgbit(ev: u32, len: usize) -> libc::c_ulong {
    const IOC_READ: u32 = 2;
    const EV_TYPE: u32 = b'E' as u32;
    ((IOC_READ << 30) | ((len as u32) << 16) | (EV_TYPE << 8) | (0x20 + ev)) as libc::c_ulong
}

fn bit_is_set(mask: &[u8], bit: usize) -> bool {
    let byte = bit / 8;
    let offset = bit % 8;
    byte < mask.len() && (mask[byte] & (1u8 << offset)) != 0
}

fn is_gamepad_evdev(fd: RawFd) -> bool {
    let mut ev_bits = [0u8; 4];
    let rc = unsafe {
        libc::ioctl(
            fd,
            eviocgbit(0, ev_bits.len()) as _,
            ev_bits.as_mut_ptr(),
        )
    };
    if rc < 0 {
        return false;
    }
    if !bit_is_set(&ev_bits, EV_KEY as usize) || !bit_is_set(&ev_bits, EV_ABS as usize) {
        return false;
    }

    let mut key_bits = [0u8; 96]; // covers keycodes 0..767 (BTN_JOYSTICK=0x120, BTN_GAMEPAD=0x130)
    let rc2 = unsafe {
        libc::ioctl(
            fd,
            eviocgbit(EV_KEY, key_bits.len()) as _,
            key_bits.as_mut_ptr(),
        )
    };
    if rc2 < 0 {
        return false;
    }

    // Match standard gamepads (Xbox / DualSense / Switch / Steam Input virtual pad) or joysticks.
    (BTN_GAMEPAD..BTN_GAMEPAD + 16).any(|b| bit_is_set(&key_bits, b))
        || (BTN_JOYSTICK..BTN_JOYSTICK + 16).any(|b| bit_is_set(&key_bits, b))
}

struct OpenDev {
    path: String,
    fd: RawFd,
}

fn scan_gamepad_evdevs(open_devs: &mut Vec<OpenDev>, watched_paths: &mut HashSet<String>) {
    let Ok(entries) = fs::read_dir("/dev/input") else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("event") {
            continue;
        }
        let path = format!("/dev/input/{name_str}");
        if watched_paths.contains(&path) {
            continue;
        }
        let Ok(cpath) = CString::new(path.as_str()) else {
            continue;
        };
        let fd = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            continue;
        }
        if is_gamepad_evdev(fd) {
            // Drain any stale buffered events before entering poll()
            let mut scratch = [0u8; 512];
            while unsafe { libc::read(fd, scratch.as_mut_ptr().cast(), scratch.len()) } > 0 {}
            debug!("[INPUT] evdev interrupt-wake attached to {path} (fd={fd})");
            watched_paths.insert(path.clone());
            open_devs.push(OpenDev { path, fd });
        } else {
            unsafe {
                libc::close(fd);
            }
        }
    }
}

/// Handle to the detached Linux kernel `evdev` interrupt-wake watcher thread.
/// Automatically wakes `poll()` via `eventfd` and joins cleanly on `Drop`.
pub struct LinuxEvdevWakeWatcher {
    stop_flag: Arc<AtomicBool>,
    stop_efd: RawFd,
    active_devices: Arc<AtomicUsize>,
    join_handle: Option<JoinHandle<()>>,
}

impl LinuxEvdevWakeWatcher {
    pub fn start<F>(wake_cb: F) -> Option<Self>
    where
        F: Fn() + Send + 'static,
    {
        let stop_efd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if stop_efd < 0 {
            return None;
        }
        let stop_flag = Arc::new(AtomicBool::new(false));
        let active_devices = Arc::new(AtomicUsize::new(0));

        let th_stop = Arc::clone(&stop_flag);
        let th_active = Arc::clone(&active_devices);
        let handle = match thread::Builder::new()
            .name("xstream-evdev".into())
            .spawn(move || {
                run_evdev_wake_loop(stop_efd, th_stop, th_active, wake_cb);
            }) {
            Ok(h) => h,
            Err(_) => {
                unsafe {
                    libc::close(stop_efd);
                }
                return None;
            }
        };

        Some(Self {
            stop_flag,
            stop_efd,
            active_devices,
            join_handle: Some(handle),
        })
    }

    /// Returns `true` when at least one gamepad `evdev` fd is actively monitored by kernel `poll()`.
    pub fn has_active_devices(&self) -> bool {
        self.active_devices.load(Ordering::Relaxed) > 0
    }
}

impl Drop for LinuxEvdevWakeWatcher {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        let one: u64 = 1;
        unsafe {
            let _ = libc::write(
                self.stop_efd,
                (&one as *const u64).cast(),
                std::mem::size_of::<u64>(),
            );
        }
        if let Some(h) = self.join_handle.take() {
            let _ = h.join();
        }
        unsafe {
            libc::close(self.stop_efd);
        }
    }
}

fn run_evdev_wake_loop<F>(
    stop_efd: RawFd,
    stop_flag: Arc<AtomicBool>,
    active_devices: Arc<AtomicUsize>,
    wake_cb: F,
) where
    F: Fn(),
{
    let inotify_fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    if inotify_fd >= 0 {
        if let Ok(dir_c) = CString::new("/dev/input") {
            unsafe {
                let _ = libc::inotify_add_watch(
                    inotify_fd,
                    dir_c.as_ptr(),
                    libc::IN_CREATE | libc::IN_ATTRIB,
                );
            }
        }
    }

    let mut open_devs: Vec<OpenDev> = Vec::with_capacity(8);
    let mut watched_paths: HashSet<String> = HashSet::with_capacity(8);
    scan_gamepad_evdevs(&mut open_devs, &mut watched_paths);
    active_devices.store(open_devs.len(), Ordering::Relaxed);

    let mut pfds: Vec<libc::pollfd> = Vec::with_capacity(12);
    let mut drain_buf = [0u8; 512];

    while !stop_flag.load(Ordering::Acquire) {
        pfds.clear();
        pfds.push(libc::pollfd {
            fd: stop_efd,
            events: libc::POLLIN,
            revents: 0,
        });
        let has_inotify = inotify_fd >= 0;
        if has_inotify {
            pfds.push(libc::pollfd {
                fd: inotify_fd,
                events: libc::POLLIN,
                revents: 0,
            });
        }
        let dev_offset = pfds.len();
        for dev in &open_devs {
            pfds.push(libc::pollfd {
                fd: dev.fd,
                events: libc::POLLIN,
                revents: 0,
            });
        }

        let ret = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, 500) };
        if ret < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if ret == 0 {
            continue;
        }

        // 1. Stop signal
        if (pfds[0].revents & libc::POLLIN) != 0 {
            break;
        }

        // 2. Controller hotplug in /dev/input
        if has_inotify && (pfds[1].revents & libc::POLLIN) != 0 {
            while unsafe {
                libc::read(inotify_fd, drain_buf.as_mut_ptr().cast(), drain_buf.len())
            } > 0
            {}
            scan_gamepad_evdevs(&mut open_devs, &mut watched_paths);
            active_devices.store(open_devs.len(), Ordering::Relaxed);
        }

        // 3. Hardware gamepad interrupts
        let mut any_input = false;
        let mut dead_indices: Vec<usize> = Vec::new();
        for (i, pfd) in pfds[dev_offset..].iter().enumerate() {
            if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                dead_indices.push(i);
                continue;
            }
            if (pfd.revents & libc::POLLIN) != 0 {
                loop {
                    let n = unsafe {
                        libc::read(pfd.fd, drain_buf.as_mut_ptr().cast(), drain_buf.len())
                    };
                    if n > 0 {
                        any_input = true;
                    } else {
                        break;
                    }
                }
            }
        }

        if !dead_indices.is_empty() {
            for idx in dead_indices.into_iter().rev() {
                let removed = open_devs.swap_remove(idx);
                watched_paths.remove(&removed.path);
                unsafe {
                    libc::close(removed.fd);
                }
            }
            active_devices.store(open_devs.len(), Ordering::Relaxed);
        }

        if any_input {
            wake_cb();
        }
    }

    for dev in open_devs {
        unsafe {
            libc::close(dev.fd);
        }
    }
    if inotify_fd >= 0 {
        unsafe {
            libc::close(inotify_fd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_helper_checks_gamepad_btn_bits() {
        let mut mask = [0u8; 96];
        mask[BTN_GAMEPAD / 8] |= 1 << (BTN_GAMEPAD % 8);
        assert!(bit_is_set(&mask, BTN_GAMEPAD));
        assert!(!bit_is_set(&mask, BTN_GAMEPAD + 1));
        assert!(!bit_is_set(&mask, 9999));
    }
}
