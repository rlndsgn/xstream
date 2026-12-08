use super::ThreadRole;
use std::ffi::{c_int, c_void};
use std::os::unix::io::RawFd;
use tracing::debug;

const PR_SET_TIMERSLACK: c_int = 29;
const IPPROTO_IP: c_int = 0;
const IP_TOS: c_int = 1;
const SOL_SOCKET: c_int = 1;
const SO_PRIORITY: c_int = 12;

pub fn promote_realtime_thread(role: ThreadRole) {
    // Only pin 1 ns timer slack on the str0m UDP network thread so Zen 2 cores drop cleanly
    // into deep C6 sleep on the main/render thread between 60 Hz frames.
    if role == ThreadRole::NetworkUdp {
        unsafe {
            libc::prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0);
        }
        debug!("[PLATFORM] Linux NetworkUdp thread timer slack set to 1 ns");
    }
}

pub fn tune_udp_socket(raw_fd: RawFd) {
    unsafe {
        // DSCP EF (46 -> 0xB8) maps outbound gamepad input & NACK/PLI to highest Wi-Fi WMM TX queue
        let dscp_ef: c_int = 0xB8;
        libc::setsockopt(
            raw_fd,
            IPPROTO_IP,
            IP_TOS,
            (&dscp_ef as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );
        // High kernel qdisc priority for interactive traffic
        let prio: c_int = 6;
        libc::setsockopt(
            raw_fd,
            SOL_SOCKET,
            SO_PRIORITY,
            (&prio as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );
    }
}
