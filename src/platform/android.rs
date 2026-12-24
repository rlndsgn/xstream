use super::ThreadRole;
use std::ffi::{c_int, c_void};
use std::os::unix::io::RawFd;
use std::ptr;
use std::time::Duration;
use tracing::debug;

#[repr(C)]
struct XbAdpfSession {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn xb_adpf_start_for_current_thread(target_duration_ns: i64) -> *mut XbAdpfSession;
    fn xb_adpf_report_work_ns(sess: *mut XbAdpfSession, actual_duration_ns: i64);
    fn xb_adpf_destroy(sess: *mut XbAdpfSession);
}

/// Active Android ADPF (`APerformanceHintManager`) session bound to the current streaming thread.
pub struct AndroidAdpfSession {
    raw: *mut XbAdpfSession,
}

impl AndroidAdpfSession {
    pub fn start(target: Duration) -> Self {
        let target_ns = target.as_nanos().min(i64::MAX as u128) as i64;
        let raw = unsafe { xb_adpf_start_for_current_thread(target_ns) };
        Self { raw }
    }

    pub fn is_active(&self) -> bool {
        !self.raw.is_null()
    }

    pub fn report_work(&self, actual: Duration) {
        if !self.raw.is_null() {
            let actual_ns = actual.as_nanos().min(i64::MAX as u128) as i64;
            unsafe { xb_adpf_report_work_ns(self.raw, actual_ns) };
        }
    }
}

impl Drop for AndroidAdpfSession {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { xb_adpf_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

const PR_SET_TIMERSLACK: c_int = 29;
const IPPROTO_IP: c_int = 0;
const IP_TOS: c_int = 1;
const SOL_SOCKET: c_int = 1;
const SO_PRIORITY: c_int = 12;
const SO_TIMESTAMPNS: c_int = 35;

pub fn promote_realtime_thread(role: ThreadRole) {
    unsafe {
        // Keep default thread nice value so Android's scheduler + ADPF can place us on
        // Snapdragon XR2 Gen 2 efficiency cores instead of pinning high-voltage prime cores.
        // 50 µs timer slack (matching Steam Deck) keeps pacing crisp while allowing C-state sleep.
        if role == ThreadRole::NetworkUdp {
            let _ = libc::prctl(PR_SET_TIMERSLACK, 50_000, 0, 0, 0);
            debug!("[PLATFORM] Android NetworkUdp thread timer slack=50us");
        } else {
            debug!("[PLATFORM] Android VideoDecode thread using power-efficient default scheduling");
        }
    }
}

pub fn tune_udp_socket(raw_fd: RawFd) {
    unsafe {
        // DSCP EF (46 -> 0xB8) places gamepad input & NACK/PLI in Wi-Fi 6E WMM Voice/Video queue
        let dscp_ef: c_int = 0xB8;
        let rc_tos = libc::setsockopt(
            raw_fd,
            IPPROTO_IP,
            IP_TOS,
            (&dscp_ef as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );
        let prio: c_int = 6;
        let rc_prio = libc::setsockopt(
            raw_fd,
            SOL_SOCKET,
            SO_PRIORITY,
            (&prio as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );
        // Kernel NIC RX nanosecond timestamps (SCM_TIMESTAMPNS) for exact RTP arrival timing
        let enable_ts: c_int = 1;
        let rc_ts = libc::setsockopt(
            raw_fd,
            SOL_SOCKET,
            SO_TIMESTAMPNS,
            (&enable_ts as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );
        debug!("[PLATFORM] Android UDP socket tuned (IP_TOS=EF rc={rc_tos}, SO_PRIORITY=6 rc={rc_prio}, SO_TIMESTAMPNS rc={rc_ts})");
    }
}
