//! Zero-dependency on-screen telemetry HUD renderer (embedded 5x7 pixel font, RGBA8888 output).
//!
//! Renders cleanly on both macOS (SDL2 Metal alpha-blended overlay) and Linux / SteamOS
//! (raw `ash` Vulkan alpha-blended pass inside the same render pass), with **0% GPU/CPU cost
//! when toggled off**.

pub const HUD_WIDTH: u32 = 560;
pub const HUD_HEIGHT: u32 = 172;

/// Native 16:10 half-resolution retro BIOS boot console canvas (exact 2x integer scale on 1280x800
/// Steam Deck OLED -> crisp 10x14 physical pixel monospace characters, zero external font deps).
pub const BOOT_WIDTH: u32 = 640;
pub const BOOT_HEIGHT: u32 = 400;

/// Severity tag for a line in the retro BIOS/terminal boot log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootLogLevel {
    Ok,
    Info,
    Warn,
    Fail,
}

/// Live connection milestone sent from background auth/wake/WebRTC threads to the boot terminal.
#[derive(Debug, Clone)]
pub enum BootStatusEvent {
    /// Appends a completed timestamped line (`[ OK ]`, `[INFO]`, `[WARN]`, `[FAIL]`).
    Line {
        level: BootLogLevel,
        text: String,
    },
    /// Updates the live bottom spinner line (`[ .. ] <text> /`) without duplicating lines.
    Busy(String),
    /// Appends a completed line AND immediately updates the next active `[ .. ]` line.
    Step {
        level: BootLogLevel,
        done: String,
        next_busy: Option<String>,
    },
}

#[derive(Debug, Clone)]
struct BootLogEntry {
    elapsed_s: f64,
    level: BootLogLevel,
    text: String,
}

/// Interactive option rendered inside the retro BIOS boot menu selector.
#[derive(Debug, Clone)]
pub struct BootMenuOption {
    pub label: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
struct BootMenuState {
    heading: String,
    options: Vec<BootMenuOption>,
    selected: usize,
}

/// Barebones retro BIOS / kernel-style boot terminal rendered directly into an RGBA8888 bitmap
/// during startup and sleep-wake reconnects. Vanishes with 0% CPU/GPU cost on frame #1.
pub struct BootConsole {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    started_at: std::time::Instant,
    title: String,
    hw_line: String,
    right_badge: String,
    footer_left: String,
    footer_right: String,
    entries: Vec<BootLogEntry>,
    active_busy: Option<String>,
    menu: Option<BootMenuState>,
    dirty: bool,
    spinner_idx: usize,
    last_spinner_tick: std::time::Instant,
}

impl BootConsole {
    pub fn new(
        title: impl Into<String>,
        hw_line: impl Into<String>,
        right_badge: impl Into<String>,
        footer_right: impl Into<String>,
    ) -> Self {
        let now = std::time::Instant::now();
        Self {
            width: BOOT_WIDTH,
            height: BOOT_HEIGHT,
            rgba: vec![0u8; (BOOT_WIDTH * BOOT_HEIGHT * 4) as usize],
            started_at: now,
            title: title.into(),
            hw_line: hw_line.into(),
            right_badge: right_badge.into(),
            footer_left: "[B / ESC] CANCEL".into(),
            footer_right: footer_right.into(),
            entries: Vec::with_capacity(32),
            active_busy: None,
            menu: None,
            dirty: true,
            spinner_idx: 0,
            last_spinner_tick: now,
        }
    }

    pub fn reset(&mut self, title: impl Into<String>, right_badge: impl Into<String>) {
        let now = std::time::Instant::now();
        self.started_at = now;
        self.title = title.into();
        self.right_badge = right_badge.into();
        self.footer_left = "[B / ESC] CANCEL".into();
        self.entries.clear();
        self.active_busy = None;
        self.menu = None;
        self.spinner_idx = 0;
        self.last_spinner_tick = now;
        self.dirty = true;
    }

    /// Shows an interactive BIOS selector box inside the boot screen (e.g. Remote Play vs xCloud).
    pub fn set_menu(&mut self, heading: impl Into<String>, options: Vec<BootMenuOption>, selected: usize) {
        let clamped = if options.is_empty() {
            0
        } else {
            selected.min(options.len() - 1)
        };
        self.menu = Some(BootMenuState {
            heading: heading.into(),
            options,
            selected: clamped,
        });
        self.active_busy = None;
        self.footer_left = "[UP/DN] SELECT  [A/ENTER] BOOT  [B/ESC] QUIT".into();
        self.dirty = true;
    }

    pub fn set_menu_selected(&mut self, selected: usize) {
        if let Some(ref mut menu) = self.menu {
            let clamped = if menu.options.is_empty() {
                0
            } else {
                selected.min(menu.options.len() - 1)
            };
            if menu.selected != clamped {
                menu.selected = clamped;
                self.dirty = true;
            }
        }
    }

    pub fn clear_menu(&mut self) {
        if self.menu.is_some() {
            self.menu = None;
            self.footer_left = "[B / ESC] CANCEL".into();
            self.dirty = true;
        }
    }

    pub fn set_footer_left(&mut self, text: impl Into<String>) {
        self.footer_left = text.into();
        self.dirty = true;
    }

    pub fn push_line(&mut self, level: BootLogLevel, text: impl AsRef<str>) {
        let elapsed_s = self.started_at.elapsed().as_secs_f64();
        // Wrap long lines cleanly at 68 chars so error messages remain fully readable.
        const MAX_MSG_CHARS: usize = 68;
        let raw = text.as_ref().trim();
        if raw.chars().count() <= MAX_MSG_CHARS {
            self.entries.push(BootLogEntry {
                elapsed_s,
                level,
                text: raw.to_string(),
            });
        } else {
            let mut first = true;
            let mut current = String::new();
            for word in raw.split_whitespace() {
                if !current.is_empty() && current.chars().count() + 1 + word.chars().count() > MAX_MSG_CHARS {
                    self.entries.push(BootLogEntry {
                        elapsed_s,
                        level: if first { level } else { BootLogLevel::Info },
                        text: std::mem::take(&mut current),
                    });
                    first = false;
                }
                if !current.is_empty() {
                    current.push(' ');
                }
                // Guard against single unbreakable tokens longer than MAX_MSG_CHARS
                if word.chars().count() > MAX_MSG_CHARS {
                    for chunk in word.chars().collect::<Vec<_>>().chunks(MAX_MSG_CHARS) {
                        if !current.is_empty() {
                            self.entries.push(BootLogEntry {
                                elapsed_s,
                                level: if first { level } else { BootLogLevel::Info },
                                text: std::mem::take(&mut current),
                            });
                            first = false;
                        }
                        current.extend(chunk);
                    }
                } else {
                    current.push_str(word);
                }
            }
            if !current.is_empty() {
                self.entries.push(BootLogEntry {
                    elapsed_s,
                    level: if first { level } else { BootLogLevel::Info },
                    text: current,
                });
            }
        }
        if self.entries.len() > 64 {
            let drain = self.entries.len() - 64;
            self.entries.drain(0..drain);
        }
        self.dirty = true;
    }

    pub fn set_busy(&mut self, text: Option<String>) {
        if self.active_busy != text {
            self.active_busy = text;
            self.dirty = true;
        }
    }

    pub fn apply_event(&mut self, ev: BootStatusEvent) {
        match ev {
            BootStatusEvent::Line { level, text } => self.push_line(level, text),
            BootStatusEvent::Busy(text) => self.set_busy(Some(text)),
            BootStatusEvent::Step {
                level,
                done,
                next_busy,
            } => {
                self.push_line(level, done);
                self.set_busy(next_busy);
            }
        }
    }

    /// Advances the spinner animation at ~10 Hz when a busy task is active. Returns `true` if a
    /// redraw + present is needed.
    pub fn tick_and_render_if_needed(&mut self, force: bool) -> bool {
        if self.active_busy.is_some()
            && self.last_spinner_tick.elapsed() >= std::time::Duration::from_millis(100)
        {
            self.last_spinner_tick = std::time::Instant::now();
            self.spinner_idx = (self.spinner_idx + 1) % 8;
            self.dirty = true;
        }
        if !force && !self.dirty {
            return false;
        }
        self.render();
        self.dirty = false;
        true
    }

    /// Renders the retro BIOS / terminal boot screen into `self.rgba` (`640x400` RGBA8888).
    pub fn render(&mut self) {
        const BG: [u8; 4] = [3, 5, 8, 255];
        const HEADER_BG: [u8; 4] = [9, 15, 22, 255];
        const FOOTER_BG: [u8; 4] = [8, 13, 19, 255];
        const RULE: [u8; 4] = [34, 58, 70, 255];
        const GREEN: [u8; 4] = [74, 222, 128, 255];
        const CYAN: [u8; 4] = [56, 189, 248, 255];
        const AMBER: [u8; 4] = [251, 191, 36, 255];
        const RED: [u8; 4] = [248, 113, 113, 255];
        const TEXT: [u8; 4] = [226, 232, 240, 255];
        const MUTED: [u8; 4] = [126, 146, 166, 255];

        for px in self.rgba.as_chunks_mut::<4>().0 {
            *px = BG;
        }
        let w = self.width;
        let h = self.height;
        let rgba = &mut self.rgba;

        // Top BIOS header bar
        fill_rgba_rect(rgba, w, h, 0, 0, w, 40, HEADER_BG);
        fill_rgba_rect(rgba, w, h, 0, 0, w, 2, GREEN);
        fill_rgba_rect(rgba, w, h, 0, 40, w, 1, RULE);

        draw_rgba_text_1x(rgba, w, h, 14, 10, &truncate(&self.title, 66), GREEN);
        let badge = truncate(&self.right_badge, 20);
        let badge_w = (badge.chars().count() as u32) * 7;
        let badge_x = w.saturating_sub(badge_w + 14);
        draw_rgba_text_1x(rgba, w, h, badge_x, 10, &badge, CYAN);
        draw_rgba_text_1x(rgba, w, h, 14, 24, &truncate(&self.hw_line, 86), MUTED);

        // Scrolling terminal log area: shrinks cleanly above the BIOS boot menu when active.
        let max_visible_lines: usize = if self.menu.is_some() { 11 } else { 25 };
        let busy_slots = usize::from(self.active_busy.is_some() && self.menu.is_none());
        let max_history = max_visible_lines.saturating_sub(busy_slots);
        let start_idx = self.entries.len().saturating_sub(max_history);

        let mut y = 50u32;
        for entry in &self.entries[start_idx..] {
            let ts = format!("[{:5.2}S]", entry.elapsed_s.min(999.99));
            let (tag, tag_color, msg_color) = match entry.level {
                BootLogLevel::Ok => ("[ OK ]", GREEN, TEXT),
                BootLogLevel::Info => ("[INFO]", CYAN, MUTED),
                BootLogLevel::Warn => ("[WARN]", AMBER, AMBER),
                BootLogLevel::Fail => ("[FAIL]", RED, RED),
            };
            draw_rgba_text_1x(rgba, w, h, 14, y, &ts, MUTED);
            draw_rgba_text_1x(rgba, w, h, 74, y, tag, tag_color);
            draw_rgba_text_1x(rgba, w, h, 122, y, &truncate(&entry.text, 72), msg_color);
            y += 12;
        }

        if let Some(ref menu) = self.menu {
            const BOX_BG: [u8; 4] = [8, 14, 21, 255];
            const SEL_BG: [u8; 4] = [16, 78, 34, 255];
            const WHITE: [u8; 4] = [255, 255, 255, 255];

            let row_h = 34u32;
            let box_x = 18u32;
            let box_w = w - 36;
            let box_h = 32 + (menu.options.len() as u32) * row_h + 8;
            let box_y = (h - 26 - box_h - 8).max(y + 8);

            fill_rgba_rect(rgba, w, h, box_x, box_y, box_w, box_h, BOX_BG);
            // Crisp 1px BIOS border + 2px top green bar
            fill_rgba_rect(rgba, w, h, box_x, box_y, box_w, 2, GREEN);
            fill_rgba_rect(rgba, w, h, box_x, box_y + box_h - 1, box_w, 1, RULE);
            fill_rgba_rect(rgba, w, h, box_x, box_y, 1, box_h, RULE);
            fill_rgba_rect(rgba, w, h, box_x + box_w - 1, box_y, 1, box_h, RULE);

            draw_rgba_text_1x(
                rgba,
                w,
                h,
                box_x + 12,
                box_y + 10,
                &truncate(&menu.heading, 78),
                CYAN,
            );
            fill_rgba_rect(rgba, w, h, box_x + 8, box_y + 24, box_w - 16, 1, RULE);

            for (idx, opt) in menu.options.iter().enumerate() {
                let ry = box_y + 30 + (idx as u32) * row_h;
                let selected = idx == menu.selected;
                if selected {
                    fill_rgba_rect(rgba, w, h, box_x + 8, ry, box_w - 16, row_h - 4, SEL_BG);
                    fill_rgba_rect(rgba, w, h, box_x + 8, ry, 4, row_h - 4, GREEN);
                }
                let prefix = if selected { ">" } else { " " };
                let title_line = format!("{prefix} [{}] {}", idx + 1, opt.label);
                draw_rgba_text_1x(
                    rgba,
                    w,
                    h,
                    box_x + 18,
                    ry + 5,
                    &truncate(&title_line, 76),
                    if selected { WHITE } else { TEXT },
                );
                if !opt.detail.is_empty() {
                    draw_rgba_text_1x(
                        rgba,
                        w,
                        h,
                        box_x + 60,
                        ry + 17,
                        &truncate(&opt.detail, 70),
                        if selected { GREEN } else { MUTED },
                    );
                }
            }
        } else if let Some(ref busy) = self.active_busy {
            const SPINNER: [char; 4] = ['|', '/', '-', '\\'];
            let spin = SPINNER[self.spinner_idx % SPINNER.len()];
            let ts = format!(
                "[{:5.2}S]",
                self.started_at.elapsed().as_secs_f64().min(999.99)
            );
            draw_rgba_text_1x(rgba, w, h, 14, y, &ts, MUTED);
            draw_rgba_text_1x(rgba, w, h, 74, y, "[ .. ]", AMBER);
            let line = format!("{} {spin}", truncate(busy, 68));
            draw_rgba_text_1x(rgba, w, h, 122, y, &line, TEXT);
            // Retro blinking phosphor block cursor
            if (self.spinner_idx / 2).is_multiple_of(2) {
                let cursor_x = 122 + ((line.chars().count() as u32) + 1) * 7;
                if cursor_x + 6 < w {
                    fill_rgba_rect(rgba, w, h, cursor_x, y, 5, 7, GREEN);
                }
            }
        }

        // Bottom BIOS status bar
        fill_rgba_rect(rgba, w, h, 0, h - 26, w, 1, RULE);
        fill_rgba_rect(rgba, w, h, 0, h - 25, w, 25, FOOTER_BG);
        draw_rgba_text_1x(rgba, w, h, 14, h - 16, &truncate(&self.footer_left, 52), AMBER);
        let right = truncate(&self.footer_right, 34);
        let right_w = (right.chars().count() as u32) * 7;
        let right_x = w.saturating_sub(right_w + 14);
        draw_rgba_text_1x(rgba, w, h, right_x, h - 16, &right, MUTED);
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_rgba_rect(
    rgba: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    color: [u8; 4],
) {
    let x_end = (x + w).min(buf_w);
    let y_end = (y + h).min(buf_h);
    for py in y..y_end {
        let row = (py * buf_w) as usize;
        for px in x..x_end {
            let idx = (row + px as usize) * 4;
            rgba[idx..idx + 4].copy_from_slice(&color);
        }
    }
}

fn draw_rgba_text_1x(
    rgba: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    text: &str,
    color: [u8; 4],
) {
    let mut cx = x;
    for ch in text.chars() {
        if cx + 6 >= buf_w {
            break;
        }
        let glyph = glyph_5x7(ch);
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits & (1 << (4 - col))) != 0 {
                    let px = cx + col;
                    let py = y + row_idx as u32;
                    fill_rgba_rect(rgba, buf_w, buf_h, px, py, 1, 1, color);
                }
            }
        }
        cx += 7;
    }
}

/// Live snapshot rendered onto the telemetry HUD (updated at ~2 Hz when visible).
#[derive(Debug, Clone, Default)]
pub struct HudSnapshot {
    pub console_name: String,
    pub ice_route: String,
    pub is_direct_lan: bool,
    pub is_relay: bool,
    pub rtt_ms: Option<f64>,
    pub rtt_max_ms: Option<f64>,
    pub jitter_ms: f64,
    pub gaps_total: u64,
    pub recent_gaps: bool,
    pub pli_count: u64,
    pub video_width: u32,
    pub video_height: u32,
    pub rx_fps: f64,
    pub presented_fps: f64,
    pub bitrate_mbps: f64,
    pub decode_backend: String,
    pub is_hw_decode: bool,
    pub render_backend: String,
    pub reasm_ms: f64,
    pub decode_ms: f64,
    pub present_ms: f64,
    pub stale_dropped: u64,
    pub audio_backend: String,
    pub audio_underruns: u64,
    pub audio_plc: u64,
    pub audio_trims: u64,
    pub power_watts: Option<f64>,
    pub power_charging: bool,
    pub quest_status: Option<String>,
}

impl HudSnapshot {
    /// Generates a single-line actionable optimization hint from live metrics.
    pub fn bottleneck_hint(&self) -> (&'static str, [u8; 4]) {
        const GREEN: [u8; 4] = [74, 222, 128, 255];
        const AMBER: [u8; 4] = [251, 191, 36, 255];
        const RED: [u8; 4] = [248, 113, 113, 255];

        if self.is_relay {
            return (
                "WAN TURN RELAY: Strict NAT fallback (adaptive buffer active)",
                AMBER,
            );
        }
        if !self.is_hw_decode {
            return (
                "WARN: CPU SOFTWARE DECODE! Check VA-API / VideoToolbox",
                RED,
            );
        }
        if self.is_direct_lan {
            if let Some(rtt) = self.rtt_ms
                && rtt > 15.0
            {
                return (
                    "WARN: High LAN RTT (>15ms)! Check 5GHz 80MHz & interference",
                    AMBER,
                );
            }
            if let Some(max_rtt) = self.rtt_max_ms
                && max_rtt > 20.0
            {
                return (
                    "HINT: Wi-Fi spikes >20ms -> 5GHz 80MHz + WiFi PowerMgmt OFF",
                    AMBER,
                );
            }
            if self.recent_gaps {
                return (
                    "HINT: RTP packet loss -> disable Airtime Fairness & SmartConnect",
                    AMBER,
                );
            }
            if self.audio_underruns > 5 {
                return ("HINT: Audio underruns detected -> check Wi-Fi jitter", AMBER);
            }
            return (
                "OK: Optimal Direct-LAN + HW Zero-Copy pipeline active",
                GREEN,
            );
        }
        if self.rtt_ms.is_some() {
            if self.gaps_total > 20 || self.audio_underruns > 15 {
                return (
                    "WAN P2P: High cellular/WAN jitter (adaptive NACK+audio active)",
                    AMBER,
                );
            }
            return (
                "OK: Direct P2P WAN (adaptive NACK + audio buffer active)",
                GREEN,
            );
        }
        ("STATUS: Negotiating optimal ICE route...", AMBER)
    }
}

/// Reusable RGBA8888 canvas for rendering the telemetry HUD at ~2 Hz with zero allocations.
pub struct HudCanvas {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Default for HudCanvas {
    fn default() -> Self {
        Self::new()
    }
}

impl HudCanvas {
    pub fn new() -> Self {
        Self {
            width: HUD_WIDTH,
            height: HUD_HEIGHT,
            rgba: vec![0u8; (HUD_WIDTH * HUD_HEIGHT * 4) as usize],
        }
    }

    /// Renders `snap` into `self.rgba` (RGBA8888 premultiplied-safe straight alpha).
    pub fn render(&mut self, snap: &HudSnapshot) {
        const BG: [u8; 4] = [10, 14, 20, 212];
        const WHITE: [u8; 4] = [243, 244, 246, 255];
        const MUTED: [u8; 4] = [156, 163, 175, 255];
        const GREEN: [u8; 4] = [74, 222, 128, 255];
        const AMBER: [u8; 4] = [251, 191, 36, 255];
        const RED: [u8; 4] = [248, 113, 113, 255];
        const CYAN: [u8; 4] = [56, 189, 248, 255];

        // Fill translucent dark panel
        for px in self.rgba.as_chunks_mut::<4>().0 {
            *px = BG;
        }

        let (hint_text, accent) = snap.bottleneck_hint();

        // Crisp 2px left accent bar + 1px border
        self.fill_rect(0, 0, self.width, 1, [255, 255, 255, 40]);
        self.fill_rect(0, self.height - 1, self.width, 1, [255, 255, 255, 40]);
        self.fill_rect(self.width - 1, 0, 1, self.height, [255, 255, 255, 40]);
        self.fill_rect(0, 0, 3, self.height, accent);

        let scale = 1u32; // 6px wide x 9px tall chars -> fits ~90 chars cleanly in 560px? Wait: scale=1 on 1280x800 is small!
        // Use scale=1 with 8px step or scale=1.5? Wait: integer scale=2 on 5x7 = 10x14 (12px pitch) -> 45 chars in 560px!
        // Actually 10x14 is SUPER crisp on 1280x800 Deck OLED, and 560px fits 45 chars, OR let's check:
        // With 1px gap = 6px * 1 = 6px? Too tiny on 1440p Retina!
        // With 8px pitch? No, 5x7 at scale 2 = 10x14, pitch 12px -> 44 chars fits in 544px.
        // Wait: if we make HUD_WIDTH = 560 and pitch = 9px? No, integer scale 1 of an 8x8 or scale 1 with 1px horizontal pad:
        // Let's keep text <= 64 chars at 8px pitch OR use crisp 2x scale (12px pitch) with concise lines!
        // Wait: 560 / 9 = 62 chars. Let's inspect line length:
        // "VID 2560x1440 60.0fps 28.4Mbps | VA-API ZERO-COPY" = 49 chars!
        // At scale=1, 5x7 is 5px wide -> too small on 1440p Retina. At scale=2, 49*12 = 588px!
        // Let's draw with 2x vertical & 1x-or-2x? No, uniform 2x looks way sharper, OR make HUD_WIDTH = 720, HUD_HEIGHT = 176
        // OR scale=2 on 5x7 (10x14) with 1px spacing = 11px pitch: 50 chars = 550px!
        // Let's use pitch=10px (5x7 at scale=2 is 10px wide -> wait, 10px touches next char, so 11px pitch fits 49 chars in 540px!).
        let _ = scale;

        let pwr_str = if snap.power_charging {
            " | AC/CHG".to_string()
        } else {
            snap.power_watts
                .map(|w| format!(" | {w:.1}W"))
                .unwrap_or_default()
        };
        let line0 = format!(
            "XSTREAM [{}]{pwr_str} (VIEW+MENU/F3)",
            snap.console_name
        );

        let ice_color = if snap.is_relay {
            RED
        } else if snap.is_direct_lan {
            GREEN
        } else {
            AMBER
        };
        let line1 = format!("ICE {}", truncate(&snap.ice_route, 44));

        let rtt_str = snap
            .rtt_ms
            .map(|v| format!("{v:.1}ms"))
            .unwrap_or_else(|| "n/a".into());
        let max_str = snap
            .rtt_max_ms
            .map(|v| format!("{v:.1}ms"))
            .unwrap_or_else(|| "-".into());
        let net_color = if snap.rtt_ms.is_some_and(|v| v > 15.0) || snap.recent_gaps {
            AMBER
        } else {
            WHITE
        };
        let line2 = format!(
            "NET RTT {rtt_str} (max {max_str}) JIT {:.1}ms GAP {} PLI {}",
            snap.jitter_ms, snap.gaps_total, snap.pli_count
        );

        let dec_color = if snap.is_hw_decode { CYAN } else { RED };
        let line3 = format!(
            "VID {}x{} {:.1}/{:.1}fps {:.1}Mbps | {}",
            snap.video_width,
            snap.video_height,
            snap.presented_fps,
            snap.rx_fps,
            snap.bitrate_mbps,
            short_backend(&snap.decode_backend),
        );

        let line4 = format!(
            "LAT Reasm {:.1}ms Dec {:.1}ms Pres {:.1}ms Drop {}",
            snap.reasm_ms, snap.decode_ms, snap.present_ms, snap.stale_dropped
        );

        let line5 = format!(
            "AUD {} | Und {} PLC {} Trim {}",
            short_backend(&snap.audio_backend),
            snap.audio_underruns,
            snap.audio_plc,
            snap.audio_trims
        );

        let line6 = if let Some(ref q) = snap.quest_status {
            truncate(q, 48)
        } else {
            format!("REN {}", truncate(&snap.render_backend, 44))
        };
        let line6_color = if snap.quest_status.is_some() { CYAN } else { MUTED };

        let x = 10u32;
        self.draw_text(x, 8, &line0, WHITE);
        self.draw_text(x, 28, &line1, ice_color);
        self.draw_text(x, 48, &line2, net_color);
        self.draw_text(x, 68, &line3, dec_color);
        self.draw_text(x, 88, &line4, MUTED);
        self.draw_text(x, 108, &line5, MUTED);
        self.draw_text(x, 128, &line6, line6_color);
        // Bottom accent hint bar (clean separation below line6)
        self.fill_rect(3, self.height - 20, self.width - 4, 19, [0, 0, 0, 160]);
        self.draw_text_small(x, self.height - 14, hint_text, accent);
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 4]) {
        let x_end = (x + w).min(self.width);
        let y_end = (y + h).min(self.height);
        for py in y..y_end {
            let row = (py * self.width) as usize;
            for px in x..x_end {
                let idx = (row + px as usize) * 4;
                self.rgba[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    /// Crisp 5x7 glyphs rendered at 2x height/width (10x14 px, 11px pitch) -> 49 chars in 560px.
    fn draw_text(&mut self, x: u32, y: u32, text: &str, color: [u8; 4]) {
        let mut cx = x;
        for ch in text.chars() {
            if cx + 10 >= self.width {
                break;
            }
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5u32 {
                    if (bits & (1 << (4 - col))) != 0 {
                        let px = cx + col * 2;
                        let py = y + (row_idx as u32) * 2;
                        self.fill_rect(px, py, 2, 2, color);
                    }
                }
            }
            cx += 11;
        }
    }

    /// Renders the in-game Quick Stream Menu (opened via long-press `View+Menu` or `F1`) directly
    /// into the existing alpha-blended `560x172` HUD overlay slot (works on Metal, Vulkan, & SDL2).
    pub fn render_quick_menu(&mut self, header: &str, items: &[&str], selected: usize) {
        const BG: [u8; 4] = [12, 16, 22, 238];
        const SEL_BG: [u8; 4] = [16, 108, 32, 248];
        const GREEN: [u8; 4] = [74, 222, 128, 255];
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const TEXT: [u8; 4] = [215, 222, 232, 255];
        const MUTED: [u8; 4] = [148, 163, 184, 255];

        for px in self.rgba.as_chunks_mut::<4>().0 {
            *px = BG;
        }
        // Border + Xbox green accent bar
        self.fill_rect(0, 0, self.width, 2, GREEN);
        self.fill_rect(0, self.height - 1, self.width, 1, [255, 255, 255, 48]);
        self.fill_rect(self.width - 1, 0, 1, self.height, [255, 255, 255, 48]);
        self.fill_rect(0, 0, 4, self.height, GREEN);

        self.draw_text(14, 10, &truncate(header, 48), GREEN);
        self.fill_rect(12, 28, self.width - 24, 1, [255, 255, 255, 36]);

        let row_h = 24u32;
        let max_rows = 5usize;
        let scroll_top = if items.len() <= max_rows || selected < 2 {
            0
        } else if selected + 3 >= items.len() {
            items.len() - max_rows
        } else {
            selected - 2
        };
        for (slot, (idx, item)) in items
            .iter()
            .enumerate()
            .skip(scroll_top)
            .take(max_rows)
            .enumerate()
        {
            let y = 34 + (slot as u32) * row_h;
            let is_sel = idx == selected;
            if is_sel {
                self.fill_rect(10, y - 2, self.width - 20, row_h - 2, SEL_BG);
                self.fill_rect(10, y - 2, 4, row_h - 2, GREEN);
            }
            let line = if is_sel {
                format!("> {item}")
            } else {
                format!("  {item}")
            };
            self.draw_text(18, y + 3, &truncate(&line, 46), if is_sel { WHITE } else { TEXT });
        }
        if scroll_top > 0 {
            self.draw_text_small(self.width - 26, 36, "^", GREEN);
        }
        if scroll_top + max_rows < items.len() {
            self.draw_text_small(self.width - 26, 34 + (max_rows as u32 - 1) * row_h + 6, "v", GREEN);
        }

        self.draw_text_small(
            14,
            self.height - 14,
            "UP/DOWN: SELECT   A/ENTER: CONFIRM   B/ESC: RESUME",
            MUTED,
        );
    }

    /// Compact 1x (5x7 px, 7px pitch) text for longer hint line (~75 chars in 560px).
    fn draw_text_small(&mut self, x: u32, y: u32, text: &str, color: [u8; 4]) {
        let mut cx = x;
        for ch in text.chars() {
            if cx + 6 >= self.width {
                break;
            }
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5u32 {
                    if (bits & (1 << (4 - col))) != 0 {
                        let px = cx + col;
                        let py = y + row_idx as u32;
                        self.fill_rect(px, py, 1, 1, color);
                    }
                }
            }
            cx += 7;
        }
    }
}

/// Battery / AC power telemetry sampled from Linux sysfs (`/sys/class/power_supply/BAT*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SystemPowerReading {
    Discharging(f64),
    Charging,
    Unknown,
}

/// Reads total Steam Deck / Linux laptop battery discharge draw in Watts, or detects AC charging
/// so plugging into a 45W charger displays `AC/CHG` instead of misleading charging watts.
pub fn read_system_power_status() -> SystemPowerReading {
    #[cfg(target_os = "linux")]
    {
        for bat in ["BAT1", "BAT0"] {
            let base = format!("/sys/class/power_supply/{bat}");
            if let Ok(status) = std::fs::read_to_string(format!("{base}/status")) {
                let s = status.trim();
                if s.eq_ignore_ascii_case("Charging")
                    || s.eq_ignore_ascii_case("Full")
                    || s.eq_ignore_ascii_case("Not charging")
                {
                    return SystemPowerReading::Charging;
                }
            }
            if let Ok(raw) = std::fs::read_to_string(format!("{base}/power_now"))
                && let Ok(uw) = raw.trim().parse::<f64>()
                && uw > 0.0
            {
                return SystemPowerReading::Discharging(uw / 1_000_000.0);
            }
            if let (Ok(cur_raw), Ok(volt_raw)) = (
                std::fs::read_to_string(format!("{base}/current_now")),
                std::fs::read_to_string(format!("{base}/voltage_now")),
            ) && let (Ok(ua), Ok(uv)) = (
                cur_raw.trim().parse::<f64>(),
                volt_raw.trim().parse::<f64>(),
            ) {
                let watts = (ua.abs() * uv) / 1_000_000_000_000.0;
                if watts > 0.1 && watts < 100.0 {
                    return SystemPowerReading::Discharging(watts);
                }
            }
        }
        SystemPowerReading::Unknown
    }
    #[cfg(target_os = "macos")]
    {
        let mut watts = 0.0f64;
        match unsafe { crate::platform::os::xb_macos_read_battery_power(&mut watts) } {
            1 => SystemPowerReading::Charging,
            2 => SystemPowerReading::Discharging(watts),
            _ => SystemPowerReading::Unknown,
        }
    }
    #[cfg(target_os = "android")]
    {
        let tel = crate::render::quest_xr::read_quest_power_telemetry();
        if tel.charging {
            SystemPowerReading::Charging
        } else if let Some(w) = tel.watts {
            SystemPowerReading::Discharging(w)
        } else {
            SystemPowerReading::Unknown
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "android")))]
    {
        SystemPowerReading::Unknown
    }
}

/// Reads total Steam Deck / Linux laptop battery discharge draw in Watts (returns `None` on AC).
pub fn read_system_power_watts() -> Option<f64> {
    match read_system_power_status() {
        SystemPowerReading::Discharging(w) => Some(w),
        _ => None,
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(2)).collect();
        out.push_str("..");
        out
    }
}

fn short_backend(s: &str) -> &str {
    if s.contains("VA-API") {
        "VA-API"
    } else if s.contains("VideoToolbox") {
        "VideoToolbox"
    } else if s.contains("PipeWire") {
        "PipeWire RT"
    } else if s.contains("CoreAudio") {
        "CoreAudio"
    } else if s.contains("SDL2 Audio") {
        "SDL2 Audio"
    } else if s.contains("SOFTWARE") {
        "SW-CPU(!)"
    } else {
        s
    }
}

/// Clean 5x7 monochrome bitmap font (uppercase-folded for maximum legibility on handheld screens).
pub fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '\\' => [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        ';' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_hud_canvas_and_detects_bottlenecks() {
        let mut canvas = HudCanvas::new();
        let snap = HudSnapshot {
            console_name: "Xbox Series X".into(),
            ice_route: "DIRECT-LAN(192.168.1.10 <-> 192.168.1.50)".into(),
            is_direct_lan: true,
            is_relay: false,
            rtt_ms: Some(2.4),
            rtt_max_ms: Some(4.8),
            video_width: 2560,
            video_height: 1440,
            rx_fps: 60.0,
            presented_fps: 60.0,
            bitrate_mbps: 28.5,
            decode_backend: "VA-API ZERO-COPY".into(),
            is_hw_decode: true,
            render_backend: "Vulkan Zero-Copy DMA-BUF (IMMEDIATE)".into(),
            audio_backend: "PipeWire RT (5.3ms)".into(),
            power_watts: Some(5.2),
            ..Default::default()
        };
        canvas.render(&snap);
        assert_eq!(canvas.rgba.len(), (HUD_WIDTH * HUD_HEIGHT * 4) as usize);
        assert!(snap.bottleneck_hint().0.starts_with("OK:"));

        let mut relay_snap = snap.clone();
        relay_snap.is_direct_lan = false;
        relay_snap.is_relay = true;
        assert!(relay_snap.bottleneck_hint().0.contains("RELAY"));

        let mut wan_snap = snap.clone();
        wan_snap.is_direct_lan = false;
        wan_snap.rtt_ms = Some(39.8);
        assert!(wan_snap.bottleneck_hint().0.contains("Direct P2P WAN"));
    }

    #[test]
    fn renders_boot_console_without_panics() {
        let mut boot = BootConsole::new(
            "XSTREAM BIOS v0.1.0 // BARE-METAL xHOME",
            "DEC: VA-API ZERO-COPY | REN: VK DMA-BUF | AUD: PipeWire RT",
            "DIRECT-LAN",
            "1440P60 | 30000KBPS",
        );
        boot.push_line(BootLogLevel::Ok, "Display initialized");
        boot.push_line(
            BootLogLevel::Fail,
            "Very long error line that should automatically word wrap across multiple BIOS console lines cleanly without panicking",
        );
        boot.set_busy(Some("Waiting for first H.264 IDR keyframe...".into()));
        assert!(boot.tick_and_render_if_needed(true));
        assert_eq!(boot.rgba.len(), (BOOT_WIDTH * BOOT_HEIGHT * 4) as usize);
        assert!(boot.rgba.iter().any(|&b| b > 100));
    }
}
