use super::ThreadRole;
use std::ffi::{c_int, c_void};
use std::os::unix::io::RawFd;
use tracing::debug;

const PR_SET_TIMERSLACK: c_int = 29;
const IPPROTO_IP: c_int = 0;
const IP_TOS: c_int = 1;
const SOL_SOCKET: c_int = 1;
const SO_PRIORITY: c_int = 12;
const SO_TIMESTAMPNS: c_int = 35;
/// RealtimeKit requires `RLIMIT_RTTIME <= 200_000 µs` before granting `SCHED_RR`.
const RTKIT_MAX_RTTIME_US: libc::rlim_t = 200_000;
/// Moderate real-time priority (10) for `xstream-webrtc` (below PipeWire audio IRQ threads,
/// well above all CFS desktop/Gamescope/shader-cache tasks).
const NETWORK_UDP_RT_PRIO: u32 = 10;

pub fn promote_realtime_thread(role: ThreadRole) {
    // Only pin 1 ns timer slack on the str0m UDP network thread so Zen 2 cores drop cleanly
    // into deep C6 sleep on the main/render thread between 60 Hz frames.
    if role == ThreadRole::NetworkUdp {
        unsafe {
            libc::prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0);
        }
        // Set RLIMIT_RTTIME <= 200 ms so org.freedesktop.RealtimeKit1 accepts MakeThreadRealtime.
        let mut cur = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if unsafe { libc::getrlimit(libc::RLIMIT_RTTIME, &mut cur) } == 0 {
            let capped_max = cur.rlim_max.min(RTKIT_MAX_RTTIME_US);
            let target = libc::rlimit {
                rlim_cur: capped_max,
                rlim_max: capped_max,
            };
            unsafe {
                let _ = libc::setrlimit(libc::RLIMIT_RTTIME, &target);
            }
        }
        debug!("[PLATFORM] Linux NetworkUdp thread timer slack set to 1 ns");
    }

    // Request real-time SCHED_RR (NetworkUdp) or elevated CFS priority (VideoDecode) via
    // SteamOS's unprivileged `org.freedesktop.RealtimeKit1` D-Bus service on a detached helper
    // thread so startup never stalls and IDR bursts aren't preempted by shader pre-caching.
    let target_nice: i32 = match role {
        ThreadRole::NetworkUdp => -10,
        ThreadRole::VideoDecode => -5,
    };
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as i64;
    if tid <= 0 {
        return;
    }
    let tid_u64 = tid as u64;
    let role_name = match role {
        ThreadRole::NetworkUdp => "NetworkUdp",
        ThreadRole::VideoDecode => "VideoDecode",
    };
    let try_sched_rr = role == ThreadRole::NetworkUdp;
    let _ = std::thread::Builder::new()
        .name("xstream-rtkit".into())
        .spawn(move || {
            if try_sched_rr && request_rtkit_realtime(tid_u64, NETWORK_UDP_RT_PRIO) {
                debug!(
                    "[PLATFORM] Linux {role_name} thread (tid={tid_u64}) RTKit SCHED_RR prio={NETWORK_UDP_RT_PRIO} ok=true"
                );
                return;
            }
            let ok = request_rtkit_high_priority(tid_u64, target_nice);
            if !ok {
                // Best-effort fallback if user has RLIMIT_NICE capability
                unsafe {
                    let _ = libc::setpriority(libc::PRIO_PROCESS, tid_u64 as libc::id_t, target_nice);
                }
            }
            debug!(
                "[PLATFORM] Linux {role_name} thread (tid={tid_u64}) RTKit nice={target_nice} ok={ok}"
            );
        });
}

fn request_rtkit_realtime(tid: u64, priority: u32) -> bool {
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return false;
    };
    rt.block_on(async move {
        let Ok(conn) = zbus::Connection::system().await else {
            return false;
        };
        let Ok(proxy) = zbus::Proxy::new(
            &conn,
            "org.freedesktop.RealtimeKit1",
            "/org/freedesktop/RealtimeKit1",
            "org.freedesktop.RealtimeKit1",
        )
        .await
        else {
            return false;
        };
        proxy
            .call::<_, _, ()>("MakeThreadRealtime", &(tid, priority))
            .await
            .is_ok()
    })
}

fn request_rtkit_high_priority(tid: u64, nice: i32) -> bool {
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return false;
    };
    rt.block_on(async move {
        let Ok(conn) = zbus::Connection::system().await else {
            return false;
        };
        let Ok(proxy) = zbus::Proxy::new(
            &conn,
            "org.freedesktop.RealtimeKit1",
            "/org/freedesktop/RealtimeKit1",
            "org.freedesktop.RealtimeKit1",
        )
        .await
        else {
            return false;
        };
        proxy
            .call::<_, _, ()>("MakeThreadHighPriority", &(tid, nice))
            .await
            .is_ok()
    })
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
        // Kernel NIC RX nanosecond timestamps (SCM_TIMESTAMPNS) for exact RTP arrival timing
        let enable_ts: c_int = 1;
        libc::setsockopt(
            raw_fd,
            SOL_SOCKET,
            SO_TIMESTAMPNS,
            (&enable_ts as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as libc::socklen_t,
        );
    }
}
