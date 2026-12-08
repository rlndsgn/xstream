use super::ThreadRole;
use std::ffi::{c_char, c_int, c_void};
use std::os::unix::io::RawFd;
use tracing::{debug, info};

const SO_NET_SERVICE_TYPE: c_int = 0x1116;
const NET_SERVICE_TYPE_VI: c_int = 3; // Interactive Video (Apple Wi-Fi WMM priority class)
const SO_NOSIGPIPE: c_int = 0x1022;

#[repr(C)]
pub struct XbMacosPowerMonitor {
    _private: [u8; 0],
}

pub type XbMacosPowerCallback = extern "C" fn(userdata: *mut c_void, going_to_sleep: i32);

unsafe extern "C" {
    fn xb_macos_activity_begin(reason_utf8: *const c_char) -> *mut c_void;
    fn xb_macos_activity_end(activity_token: *mut c_void);

    pub fn xb_macos_power_monitor_start(
        cb: XbMacosPowerCallback,
        userdata: *mut c_void,
    ) -> *mut XbMacosPowerMonitor;
    pub fn xb_macos_power_monitor_stop(monitor: *mut XbMacosPowerMonitor);
    pub fn xb_macos_read_battery_power(out_watts: *mut f64) -> i32;
}

/// Promotes the current thread to `QOS_CLASS_USER_INTERACTIVE` so Apple Silicon keeps latency-
/// critical networking and VideoToolbox decode on Performance cores even when running on battery.
pub fn promote_realtime_thread(role: ThreadRole) {
    let rc = unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
    debug!("[PLATFORM] macOS {role:?} thread QoS -> USER_INTERACTIVE (rc={rc})");
}

/// Configures Apple Wi-Fi WMM Interactive Video priority (`SO_NET_SERVICE_TYPE = NET_SERVICE_TYPE_VI`)
/// + `SO_NOSIGPIPE` on our WebRTC UDP socket.
///
/// On Darwin/XNU, `SO_NET_SERVICE_TYPE = NET_SERVICE_TYPE_VI` natively sets both the Wi-Fi WMM
/// Video access category and matching DSCP markings without conflicting with router AC_VO limits.
pub fn tune_udp_socket(raw_fd: RawFd) {
    unsafe {
        let svc_type: c_int = NET_SERVICE_TYPE_VI;
        let rc_svc = libc::setsockopt(
            raw_fd,
            libc::SOL_SOCKET,
            SO_NET_SERVICE_TYPE,
            (&svc_type as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );

        let one: c_int = 1;
        let _ = libc::setsockopt(
            raw_fd,
            libc::SOL_SOCKET,
            SO_NOSIGPIPE,
            (&one as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );

        debug!(
            "[PLATFORM] macOS UDP socket WMM tuned (SO_NET_SERVICE_TYPE=VI rc={rc_svc})"
        );
    }
}

/// Focus-aware `NSProcessInfo` activity guard that prevents App Nap timer throttling and stops
/// macOS from dimming/sleeping the display during controller-only gaming sessions.
pub struct MacosActivityGuard {
    token: *mut c_void,
}

impl MacosActivityGuard {
    pub fn new(initially_active: bool) -> Self {
        let mut guard = Self {
            token: std::ptr::null_mut(),
        };
        if initially_active {
            guard.set_active(true);
        }
        guard
    }

    pub fn is_active(&self) -> bool {
        !self.token.is_null()
    }

    pub fn set_active(&mut self, active: bool) {
        if active && self.token.is_null() {
            let token = unsafe {
                xb_macos_activity_begin(c"xStream low-latency Xbox Remote Play session".as_ptr())
            };
            if !token.is_null() {
                self.token = token;
                info!("[POWER] macOS App Nap & display-sleep guard ACTIVE");
            }
        } else if !active && !self.token.is_null() {
            let tok = self.token;
            self.token = std::ptr::null_mut();
            unsafe { xb_macos_activity_end(tok) };
            debug!("[POWER] macOS App Nap & display-sleep guard released (window unfocused)");
        }
    }
}

impl Drop for MacosActivityGuard {
    fn drop(&mut self) {
        self.set_active(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activity_guard_toggles_and_drops_cleanly() {
        let mut guard = MacosActivityGuard::new(true);
        assert!(guard.is_active());
        guard.set_active(false);
        assert!(!guard.is_active());
        guard.set_active(true);
        assert!(guard.is_active());
        drop(guard);
    }

    #[test]
    fn promotes_thread_qos_and_tunes_udp_socket() {
        promote_realtime_thread(ThreadRole::NetworkUdp);
        let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0) };
        assert!(fd >= 0);
        tune_udp_socket(fd);

        let mut svc_type: c_int = -1;
        let mut len = std::mem::size_of::<c_int>() as libc::socklen_t;
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                SO_NET_SERVICE_TYPE,
                (&mut svc_type as *mut c_int).cast::<c_void>(),
                &mut len,
            )
        };
        unsafe { libc::close(fd) };
        assert_eq!(rc, 0);
        assert_eq!(svc_type, NET_SERVICE_TYPE_VI);
    }

    #[test]
    fn reads_macos_battery_status_without_panicking() {
        let mut watts = 0.0f64;
        let status = unsafe { xb_macos_read_battery_power(&mut watts) };
        assert!((0..=2).contains(&status));
        if status == 2 {
            assert!(watts > 0.1 && watts < 200.0);
        }
    }
}
