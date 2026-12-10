//! OS-specific low-latency "down-to-the-metal" tuning isolated cleanly by target platform.
//!
//! - On **Linux / SteamOS**: only `platform/linux.rs` compiles (0 bytes of Apple frameworks).
//! - On **macOS**: only `platform/macos.rs` compiles (0 bytes of Linux Vulkan/PipeWire/D-Bus).

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "android")]
pub mod android;

#[cfg(target_os = "linux")]
pub use linux as os;
#[cfg(target_os = "macos")]
pub use macos as os;
#[cfg(target_os = "android")]
pub use android as os;

/// Role of a latency-critical worker thread for OS scheduler tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadRole {
    /// `str0m` Sans-I/O UDP network loop (outbound gamepad input + inbound RTP).
    NetworkUdp,
    /// Hardware H.264 video decode thread (VA-API / VideoToolbox).
    VideoDecode,
}

/// Applies OS-native real-time / interactive scheduling hints to the current thread.
pub fn promote_realtime_thread(role: ThreadRole) {
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "android"))]
    os::promote_realtime_thread(role);
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "android")))]
    let _ = role;
}

/// Applies OS-native Wi-Fi WMM / DSCP / traffic-class priority tuning to a bound UDP socket.
#[cfg(unix)]
pub fn tune_udp_socket(raw_fd: std::os::unix::io::RawFd) {
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "android"))]
    os::tune_udp_socket(raw_fd);
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "android")))]
    let _ = raw_fd;
}

/// Focus-aware OS activity assertion that prevents timer throttling (App Nap) and display sleep
/// during active controller-only streaming on macOS, releasing automatically when unfocused/exited.
/// Zero-sized no-op on non-macOS platforms.
pub struct StreamingActivityGuard {
    #[cfg(target_os = "macos")]
    inner: macos::MacosActivityGuard,
}

impl StreamingActivityGuard {
    pub fn new(initially_active: bool) -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                inner: macos::MacosActivityGuard::new(initially_active),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = initially_active;
            Self {}
        }
    }

    pub fn set_active(&mut self, active: bool) {
        #[cfg(target_os = "macos")]
        self.inner.set_active(active);
        #[cfg(not(target_os = "macos"))]
        let _ = active;
    }

    pub fn is_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.inner.is_active()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }
}

/// Per-thread OS frame-pacing performance hint session (Android ADPF `APerformanceHintManager`
/// on Meta Quest 3 / Snapdragon XR2 Gen 2; zero-sized no-op on macOS and Linux).
pub struct FramePacingHintSession {
    #[cfg(target_os = "android")]
    inner: android::AndroidAdpfSession,
}

impl FramePacingHintSession {
    pub fn start_for_current_thread(target: std::time::Duration) -> Self {
        #[cfg(target_os = "android")]
        {
            Self {
                inner: android::AndroidAdpfSession::start(target),
            }
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = target;
            Self {}
        }
    }

    pub fn is_active(&self) -> bool {
        #[cfg(target_os = "android")]
        {
            self.inner.is_active()
        }
        #[cfg(not(target_os = "android"))]
        {
            false
        }
    }

    pub fn report_work(&self, actual: std::time::Duration) {
        #[cfg(target_os = "android")]
        self.inner.report_work(actual);
        #[cfg(not(target_os = "android"))]
        let _ = actual;
    }
}
