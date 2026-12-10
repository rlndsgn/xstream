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
    unsafe {
        // Bump thread priority onto Snapdragon XR2 Gen 2 performance cores (-8 nice)
        let _ = libc::setpriority(libc::PRIO_PROCESS as _, 0, -8);
        if role == ThreadRole::NetworkUdp {
            let _ = libc::prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0);
            debug!("[PLATFORM] Android NetworkUdp thread priority=-8, timer slack=1ns");
        } else {
            debug!("[PLATFORM] Android VideoDecode thread priority=-8");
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
        debug!("[PLATFORM] Android UDP socket WMM tuned (IP_TOS=EF rc={rc_tos}, SO_PRIORITY=6 rc={rc_prio})");
    }
}
