//! Focus-aware macOS AWDL (`awdl0`) Wi-Fi hitch suppressor.
//!
//! On macOS, Apple Wireless Direct Link (`awdl0`, used by AirDrop, AirPlay, Handoff, and Sidecar)
//! periodically pulls the Wi-Fi radio off the router's channel to scan for nearby Apple devices,
//! causing 50-150 ms latency spikes and visible frame hitches during Xbox Remote Play.
//!
//! Architecture:
//! - Uses a one-time scoped `/etc/sudoers.d/xstream-awdl` rule (validated with `visudo -cf`)
//!   that permits passwordless `sudo` for ONLY two literal commands:
//!     `/sbin/ifconfig awdl0 down` and `/sbin/ifconfig awdl0 up`
//! - Opens an unprivileged kernel `PF_ROUTE` socket (`socket(PF_ROUTE, SOCK_RAW, 0)`) and sleeps
//!   in `poll()` at 0% CPU until the kernel emits `RTM_IFINFO` showing macOS (`wifid`/`sharingd`)
//!   tried to revive `awdl0` while the xStream window is focused — slapping it back `down` in
//!   milliseconds before the Wi-Fi chip stalls.
//! - The instant the user switches windows (`FocusLost`), minimizes, hides, or quits xStream,
//!   suppression pauses and `/sbin/ifconfig awdl0 up` restores AirDrop/AirPlay/Continuity right away.
//! - On non-macOS platforms (Steam Deck / Linux), this module compiles to a zero-overhead no-op.

#[cfg(target_os = "macos")]
mod imp {
    use anyhow::{Context, Result, bail};
    use std::ffi::CStr;
    use std::io::Write;
    use std::mem;
    use std::os::fd::RawFd;
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};
    use tracing::{debug, info, warn};

    pub const SUDOERS_PATH: &str = "/etc/sudoers.d/xstream-awdl";
    const SUDOERS_TMP_PATH: &str = "/etc/sudoers.d/.xstream-awdl.tmp";
    const IFCONFIG_BIN: &str = "/sbin/ifconfig";
    const SUDO_BIN: &str = "/usr/bin/sudo";
    const VISUDO_BIN: &str = "/usr/sbin/visudo";

    /// Result of the one-time macOS native GUI prompt for AWDL suppression setup.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PromptOutcome {
        /// Already authorized, disabled by config, or `awdl0` not present.
        Skipped,
        /// User clicked Enable and the scoped sudoers rule was installed successfully.
        Enabled,
        /// User clicked Not Now or cancelled the admin dialog (can prompt again next launch).
        NotNow,
        /// User clicked Don't Ask Again (caller should persist `awdl_prompt_dismissed = true`).
        DontAskAgain,
    }

    /// Returns the `awdl0` kernel interface index if the interface exists on this Mac.
    pub fn awdl_interface_index() -> Option<u32> {
        let idx = unsafe { libc::if_nametoindex(c"awdl0".as_ptr()) };
        if idx == 0 { None } else { Some(idx) }
    }

    /// Queries `awdl0`'s current `IFF_UP` flag via unprivileged `getifaddrs()` (~0.03 ms, no subprocess).
    pub fn is_awdl_up() -> Option<bool> {
        let mut addrs: *mut libc::ifaddrs = std::ptr::null_mut();
        if unsafe { libc::getifaddrs(&mut addrs) } != 0 {
            return None;
        }
        let mut result = None;
        let mut cur = addrs;
        while !cur.is_null() {
            let ifa = unsafe { &*cur };
            if !ifa.ifa_name.is_null() {
                let name = unsafe { CStr::from_ptr(ifa.ifa_name) };
                if name.to_bytes() == b"awdl0" {
                    let up = (ifa.ifa_flags & (libc::IFF_UP as u32)) != 0;
                    result = Some(up);
                    break;
                }
            }
            cur = ifa.ifa_next;
        }
        unsafe { libc::freeifaddrs(addrs) };
        result
    }

    /// Returns `true` if passwordless `sudo -n` is authorized for both `awdl0 down` and `awdl0 up`.
    pub fn is_authorized() -> bool {
        check_sudo_allowed("down") && check_sudo_allowed("up")
    }

    fn check_sudo_allowed(action: &str) -> bool {
        Command::new(SUDO_BIN)
            .args(["-n", "-l", IFCONFIG_BIN, "awdl0", action])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn run_ifconfig_awdl(action: &str) -> bool {
        Command::new(SUDO_BIN)
            .args(["-n", IFCONFIG_BIN, "awdl0", action])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn is_safe_username(s: &str) -> bool {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    }

    fn sudoers_principal() -> String {
        // Prefer POSIX getpwuid(geteuid()) so Finder/LaunchServices GUI launches always resolve
        // the exact account name even when shell env vars like $USER are omitted.
        let pw = unsafe { libc::getpwuid(libc::geteuid()) };
        if !pw.is_null() {
            let name_ptr = unsafe { (*pw).pw_name };
            if !name_ptr.is_null()
                && let Ok(name) = unsafe { CStr::from_ptr(name_ptr) }.to_str()
                && is_safe_username(name)
            {
                return name.to_string();
            }
        }
        if let Ok(user) = std::env::var("USER")
            && is_safe_username(&user)
        {
            return user;
        }
        "%admin".to_string()
    }

    fn sudoers_file_contents(principal: &str) -> String {
        format!(
            "# Managed by xStream (https://github.com/rlndsgn/xstream)\n\
             # Permits focus-aware AWDL Wi-Fi hitch suppression only while xStream is active.\n\
             {principal} ALL=(root) NOPASSWD: {IFCONFIG_BIN} awdl0 down, {IFCONFIG_BIN} awdl0 up\n"
        )
    }

    fn build_install_shell_script(principal: &str) -> String {
        let line = format!(
            "{principal} ALL=(root) NOPASSWD: {IFCONFIG_BIN} awdl0 down, {IFCONFIG_BIN} awdl0 up"
        );
        format!(
            "set -e; \
             /usr/bin/install -d -m 0755 /etc/sudoers.d; \
             /usr/bin/printf '%s\\n' \
               '# Managed by xStream (https://github.com/rlndsgn/xstream)' \
               '# Permits focus-aware AWDL Wi-Fi hitch suppression only while xStream is active.' \
               '{line}' > '{SUDOERS_TMP_PATH}'; \
             /usr/sbin/chown root:wheel '{SUDOERS_TMP_PATH}'; \
             /bin/chmod 0440 '{SUDOERS_TMP_PATH}'; \
             if {VISUDO_BIN} -cf '{SUDOERS_TMP_PATH}' >/dev/null 2>&1; then \
               /bin/mv -f '{SUDOERS_TMP_PATH}' '{SUDOERS_PATH}'; \
             else \
               /bin/rm -f '{SUDOERS_TMP_PATH}'; \
               exit 1; \
             fi"
        )
    }

    fn run_privileged_gui_script(shell_script: &str) -> Result<bool> {
        let escaped = shell_script.replace('\\', "\\\\").replace('"', "\\\"");
        let applescript = format!("do shell script \"{escaped}\" with administrator privileges");
        let out = Command::new("/usr/bin/osascript")
            .args(["-e", &applescript])
            .stdin(Stdio::null())
            .output()
            .context("Failed to launch macOS administrator authorization dialog")?;
        if out.status.success() {
            return Ok(true);
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("user canceled") {
            return Ok(false);
        }
        bail!(
            "macOS administrator authorization failed: {}",
            stderr.trim()
        );
    }

    /// Installs the locked-down `/etc/sudoers.d/xstream-awdl` rule (validated via `visudo -cf`).
    /// Uses interactive `sudo` when running from a terminal TTY, or macOS's native admin dialog in GUI mode.
    pub fn install_sudoers_rule(prefer_gui: bool) -> Result<bool> {
        let principal = sudoers_principal();
        let script = build_install_shell_script(&principal);
        let stdin_tty = unsafe { libc::isatty(libc::STDIN_FILENO) == 1 };

        if !prefer_gui && stdin_tty {
            let status = Command::new(SUDO_BIN)
                .args(["/bin/sh", "-c", &script])
                .status()
                .context("Failed to execute sudo for AWDL setup")?;
            if !status.success() {
                bail!("AWDL sudoers installation was cancelled or failed.");
            }
            return Ok(true);
        }

        run_privileged_gui_script(&script)
    }

    /// Removes `/etc/sudoers.d/xstream-awdl` (and any legacy pre-rename rule) and brings `awdl0` back up.
    pub fn remove_sudoers_rule(prefer_gui: bool) -> Result<bool> {
        let script = format!(
            "/bin/rm -f '{SUDOERS_PATH}' '{SUDOERS_TMP_PATH}' /etc/sudoers.d/xboxstream-awdl /etc/sudoers.d/.xboxstream-awdl.tmp; \
             {IFCONFIG_BIN} awdl0 up >/dev/null 2>&1 || true"
        );
        let stdin_tty = unsafe { libc::isatty(libc::STDIN_FILENO) == 1 };

        if !prefer_gui && stdin_tty {
            let status = Command::new(SUDO_BIN)
                .args(["/bin/sh", "-c", &script])
                .status()
                .context("Failed to execute sudo to remove AWDL rule")?;
            if !status.success() {
                bail!("Removing AWDL sudoers rule was cancelled or failed.");
            }
            return Ok(true);
        }

        run_privileged_gui_script(&script)
    }

    /// On first GUI launch on macOS (when `awdl0` exists, suppression is enabled, and not yet
    /// authorized or dismissed), shows a clean one-time native macOS dialog offering to enable
    /// stutter-free AWDL suppression.
    pub fn maybe_prompt_first_run_setup(
        suppress_awdl: bool,
        already_dismissed: bool,
    ) -> PromptOutcome {
        if !suppress_awdl || already_dismissed {
            return PromptOutcome::Skipped;
        }
        if awdl_interface_index().is_none() || is_authorized() {
            return PromptOutcome::Skipped;
        }

        let applescript = r#"button returned of (display dialog "macOS AirDrop/AirPlay scanning (awdl0) causes periodic Wi-Fi lag spikes during Xbox streaming." & return & return & "Enable automatic stutter-free mode? xStream will pause awdl0 only while its window is focused and immediately restore AirDrop/AirPlay whenever you switch windows or quit." with title "xStream — Stutter-Free Wi-Fi Mode" buttons {"Don't Ask Again", "Not Now", "Enable (One-Time Setup)"} default button "Enable (One-Time Setup)" cancel button "Not Now")"#;

        let Ok(out) = Command::new("/usr/bin/osascript")
            .args(["-e", applescript])
            .stdin(Stdio::null())
            .output()
        else {
            return PromptOutcome::NotNow;
        };

        if !out.status.success() {
            return PromptOutcome::NotNow;
        }

        let choice = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if choice == "Don't Ask Again" {
            return PromptOutcome::DontAskAgain;
        }
        if choice != "Enable (One-Time Setup)" {
            return PromptOutcome::NotNow;
        }

        match install_sudoers_rule(true) {
            Ok(true) => {
                if is_authorized() {
                    info!("[AWDL] One-time stutter-free Wi-Fi setup complete ({SUDOERS_PATH})");
                    PromptOutcome::Enabled
                } else {
                    warn!("[AWDL] Setup finished, but sudo -n verification did not succeed.");
                    PromptOutcome::NotNow
                }
            }
            Ok(false) => {
                info!("[AWDL] User cancelled administrator authorization dialog.");
                PromptOutcome::NotNow
            }
            Err(e) => {
                warn!("[AWDL] One-time setup failed: {e:#}");
                PromptOutcome::NotNow
            }
        }
    }

    /// Focus-aware macOS AWDL suppressor backed by a kernel `PF_ROUTE` watcher thread.
    ///
    /// Automatically restores `awdl0 up` whenever unfocused (`set_focused(false)`) and on `Drop`.
    pub struct AwdlSuppressor {
        focused: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        suppressed_count: Arc<AtomicU64>,
        wake_write_fd: RawFd,
        worker: Option<JoinHandle<()>>,
        enabled: bool,
    }

    impl AwdlSuppressor {
        /// Starts focus-aware AWDL suppression if enabled, `awdl0` exists, and passwordless
        /// scoped sudo is authorized. Otherwise returns a silent inactive handle (zero threads).
        pub fn start(enabled: bool, initially_focused: bool) -> Self {
            if !enabled {
                return Self::inactive();
            }
            let Some(initial_idx) = awdl_interface_index() else {
                debug!("[AWDL] Interface awdl0 not found; skipping AWDL suppression.");
                return Self::inactive();
            };
            if !is_authorized() {
                info!(
                    "[AWDL] macOS AWDL suppression not authorized yet. Run `xstream setup-awdl` for stutter-free Wi-Fi."
                );
                return Self::inactive();
            }

            let mut pipe_fds = [-1 as RawFd; 2];
            if unsafe { libc::pipe(pipe_fds.as_mut_ptr()) } != 0 {
                warn!("[AWDL] Failed to create wake pipe; AWDL suppression disabled.");
                return Self::inactive();
            }
            let wake_read_fd = pipe_fds[0];
            let wake_write_fd = pipe_fds[1];
            unsafe {
                set_nonblocking(wake_read_fd);
                set_nonblocking(wake_write_fd);
            }

            let focused = Arc::new(AtomicBool::new(initially_focused));
            let shutdown = Arc::new(AtomicBool::new(false));
            let suppressed_count = Arc::new(AtomicU64::new(0));

            let f_clone = Arc::clone(&focused);
            let s_clone = Arc::clone(&shutdown);
            let c_clone = Arc::clone(&suppressed_count);

            let worker = thread::Builder::new()
                .name("xstream-awdl".into())
                .spawn(move || {
                    watcher_loop(wake_read_fd, initial_idx, f_clone, s_clone, c_clone);
                })
                .ok();

            if worker.is_none() {
                unsafe {
                    libc::close(wake_read_fd);
                    libc::close(wake_write_fd);
                }
                return Self::inactive();
            }

            info!(
                "[AWDL] Focus-aware macOS AWDL suppression ACTIVE (focused={initially_focused})"
            );
            Self {
                focused,
                shutdown,
                suppressed_count,
                wake_write_fd,
                worker,
                enabled: true,
            }
        }

        fn inactive() -> Self {
            Self {
                focused: Arc::new(AtomicBool::new(false)),
                shutdown: Arc::new(AtomicBool::new(true)),
                suppressed_count: Arc::new(AtomicU64::new(0)),
                wake_write_fd: -1,
                worker: None,
                enabled: false,
            }
        }

        pub fn is_active(&self) -> bool {
            self.enabled
        }

        pub fn suppression_count(&self) -> u64 {
            self.suppressed_count.load(Ordering::Relaxed)
        }

        /// Updates window focus state. Immediately suppresses `awdl0` on focus gain, or immediately
        /// restores `awdl0 up` on focus loss / minimize / hide.
        pub fn set_focused(&self, is_focused: bool) {
            if !self.enabled {
                return;
            }
            let prev = self.focused.swap(is_focused, Ordering::AcqRel);
            if prev != is_focused {
                self.notify_worker();
            }
        }

        fn notify_worker(&self) {
            if self.wake_write_fd >= 0 {
                let byte = [1u8];
                let _ = unsafe {
                    libc::write(self.wake_write_fd, byte.as_ptr().cast(), byte.len())
                };
            }
        }
    }

    impl Drop for AwdlSuppressor {
        fn drop(&mut self) {
            if !self.enabled {
                return;
            }
            self.focused.store(false, Ordering::Release);
            self.shutdown.store(true, Ordering::Release);
            self.notify_worker();
            if let Some(h) = self.worker.take() {
                let _ = h.join();
            }
            if self.wake_write_fd >= 0 {
                unsafe { libc::close(self.wake_write_fd) };
                self.wake_write_fd = -1;
            }
        }
    }

    unsafe fn set_nonblocking(fd: RawFd) {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags >= 0 {
            let _ = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
        }
    }

    fn drain_pipe(fd: RawFd) {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 {
                break;
            }
        }
    }

    fn watcher_loop(
        wake_read_fd: RawFd,
        mut awdl_idx: u32,
        focused: Arc<AtomicBool>,
        shutdown: Arc<AtomicBool>,
        suppressed_count: Arc<AtomicU64>,
    ) {
        let route_fd = unsafe { libc::socket(libc::PF_ROUTE, libc::SOCK_RAW, 0) };
        if route_fd >= 0 {
            unsafe { set_nonblocking(route_fd) };
        } else {
            warn!("[AWDL] Could not open PF_ROUTE socket; falling back to periodic IFF_UP check.");
        }

        let mut we_suppressed = false;
        let mut last_down_at = Instant::now() - Duration::from_secs(10);
        let mut auth_lost = false;

        let apply_down = |we_suppressed: &mut bool,
                          last_down_at: &mut Instant,
                          auth_lost: &mut bool,
                          count: &AtomicU64,
                          reason: &str| {
            if *auth_lost {
                return;
            }
            if last_down_at.elapsed() < Duration::from_millis(20) {
                return;
            }
            if is_awdl_up() == Some(false) {
                return;
            }
            *last_down_at = Instant::now();
            if run_ifconfig_awdl("down") {
                *we_suppressed = true;
                let n = count.fetch_add(1, Ordering::Relaxed) + 1;
                debug!("[AWDL] awdl0 -> DOWN ({reason}, count={n})");
            } else {
                warn!("[AWDL] `sudo -n /sbin/ifconfig awdl0 down` failed; disabling AWDL suppression for this session.");
                *auth_lost = true;
            }
        };

        let apply_up = |we_suppressed: &mut bool, reason: &str| {
            if !*we_suppressed {
                return;
            }
            if is_awdl_up() != Some(true) {
                if run_ifconfig_awdl("up") {
                    debug!("[AWDL] awdl0 -> UP ({reason})");
                }
            }
            *we_suppressed = false;
        };

        let mut last_focused = focused.load(Ordering::Acquire);
        if last_focused {
            apply_down(
                &mut we_suppressed,
                &mut last_down_at,
                &mut auth_lost,
                &suppressed_count,
                "initial-focus",
            );
        }

        let mut rtm_buf = [0u8; 4096];
        while !shutdown.load(Ordering::Acquire) {
            let mut poll_fds = [
                libc::pollfd {
                    fd: wake_read_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: route_fd,
                    events: if route_fd >= 0 { libc::POLLIN } else { 0 },
                    revents: 0,
                },
            ];
            let nfds: libc::nfds_t = if route_fd >= 0 { 2 } else { 1 };
            // While focused, use a 1500 ms backstop timeout (cheap getifaddrs check);
            // while unfocused, sleep indefinitely (-1) at 0.00% CPU until focus returns or quit!
            let timeout_ms: libc::c_int = if last_focused && !auth_lost {
                if route_fd >= 0 { 1500 } else { 250 }
            } else {
                -1
            };

            let rc = unsafe { libc::poll(poll_fds.as_mut_ptr(), nfds, timeout_ms) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                break;
            }

            if (poll_fds[0].revents & libc::POLLIN) != 0 {
                drain_pipe(wake_read_fd);
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                let now_focused = focused.load(Ordering::Acquire);
                if now_focused != last_focused {
                    last_focused = now_focused;
                    if now_focused {
                        info!("[AWDL] Window focused -> suppressing awdl0");
                        apply_down(
                            &mut we_suppressed,
                            &mut last_down_at,
                            &mut auth_lost,
                            &suppressed_count,
                            "focus-gained",
                        );
                    } else {
                        info!("[AWDL] Window unfocused -> restoring awdl0 (AirDrop/AirPlay active)");
                        apply_up(&mut we_suppressed, "focus-lost");
                    }
                }
            }

            if route_fd >= 0 && (poll_fds[1].revents & libc::POLLIN) != 0 {
                let mut saw_awdl_up = false;
                loop {
                    let n = unsafe {
                        libc::read(route_fd, rtm_buf.as_mut_ptr().cast(), rtm_buf.len())
                    };
                    if n <= 0 {
                        break;
                    }
                    let n = n as usize;
                    if n >= mem::size_of::<libc::if_msghdr>() {
                        let hdr = unsafe {
                            std::ptr::read_unaligned(rtm_buf.as_ptr().cast::<libc::if_msghdr>())
                        };
                        if hdr.ifm_type == libc::RTM_IFINFO as u8 {
                            if awdl_idx == 0 {
                                awdl_idx = awdl_interface_index().unwrap_or(0);
                            }
                            if u32::from(hdr.ifm_index) == awdl_idx
                                && (hdr.ifm_flags & libc::IFF_UP) != 0
                            {
                                saw_awdl_up = true;
                            }
                        }
                    }
                }
                if saw_awdl_up && last_focused && !shutdown.load(Ordering::Acquire) {
                    apply_down(
                        &mut we_suppressed,
                        &mut last_down_at,
                        &mut auth_lost,
                        &suppressed_count,
                        "pf-route-rtm-ifinfo",
                    );
                }
            } else if rc == 0 && last_focused && !shutdown.load(Ordering::Acquire) {
                // Cheap belt-and-suspenders check via unprivileged getifaddrs()
                if is_awdl_up() == Some(true) {
                    apply_down(
                        &mut we_suppressed,
                        &mut last_down_at,
                        &mut auth_lost,
                        &suppressed_count,
                        "backstop-check",
                    );
                }
            }
        }

        // Always restore awdl0 before exiting!
        apply_up(&mut we_suppressed, "shutdown");
        if route_fd >= 0 {
            unsafe { libc::close(route_fd) };
        }
        unsafe { libc::close(wake_read_fd) };
        let _ = std::io::stdout().flush();
    }

    pub fn print_status_summary() {
        let iface = awdl_interface_index();
        let up = is_awdl_up();
        let auth = is_authorized();
        println!("macOS AWDL (awdl0) Stutter Suppression Status:");
        println!(
            "  Interface awdl0:  {}",
            match (iface, up) {
                (Some(idx), Some(true)) => format!("present (index={idx}, currently UP)"),
                (Some(idx), Some(false)) => format!("present (index={idx}, currently DOWN)"),
                (Some(idx), None) => format!("present (index={idx})"),
                (None, _) => "not present on this Mac".to_string(),
            }
        );
        println!(
            "  Sudoers rule:     {} ({})",
            if auth { "AUTHORIZED" } else { "not installed" },
            SUDOERS_PATH
        );
        if auth {
            println!(
                "  Policy snippet:   {}",
                sudoers_file_contents(&sudoers_principal())
                    .lines()
                    .last()
                    .unwrap_or("")
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn sudoers_content_restricts_only_ifconfig_awdl0() {
            let content = sudoers_file_contents("alice");
            assert!(content.contains(
                "alice ALL=(root) NOPASSWD: /sbin/ifconfig awdl0 down, /sbin/ifconfig awdl0 up"
            ));
            assert!(!content.contains("*"));
        }

        #[test]
        fn install_script_uses_visudo_validation() {
            let script = build_install_shell_script("alice");
            assert!(script.contains("/usr/sbin/visudo -cf"));
            assert!(script.contains("/etc/sudoers.d/xstream-awdl"));
            assert!(script.contains("0440"));
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use anyhow::{Result, bail};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PromptOutcome {
        Skipped,
        Enabled,
        NotNow,
        DontAskAgain,
    }

    pub fn is_authorized() -> bool {
        false
    }

    pub fn install_sudoers_rule(_prefer_gui: bool) -> Result<bool> {
        bail!("AWDL suppression is only needed on macOS (SteamOS/Linux does not have awdl0).")
    }

    pub fn remove_sudoers_rule(_prefer_gui: bool) -> Result<bool> {
        bail!("AWDL suppression is only needed on macOS (SteamOS/Linux does not have awdl0).")
    }

    pub fn maybe_prompt_first_run_setup(
        _suppress_awdl: bool,
        _already_dismissed: bool,
    ) -> PromptOutcome {
        PromptOutcome::Skipped
    }

    pub fn print_status_summary() {
        println!("AWDL (awdl0) suppression is a macOS-only feature; not needed on this OS.");
    }

    pub struct AwdlSuppressor;

    impl AwdlSuppressor {
        pub fn start(_enabled: bool, _initially_focused: bool) -> Self {
            Self
        }

        pub fn is_active(&self) -> bool {
            false
        }

        pub fn suppression_count(&self) -> u64 {
            0
        }

        pub fn set_focused(&self, _is_focused: bool) {}
    }
}

pub use imp::{
    AwdlSuppressor, PromptOutcome, install_sudoers_rule, is_authorized,
    maybe_prompt_first_run_setup, print_status_summary, remove_sudoers_rule,
};
