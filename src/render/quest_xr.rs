//! Meta Quest 3 Hybrid 2D <-> OpenXR state, live power/thermal telemetry, and lazy AI Stereo 3D
//! depth-map mailbox (zero overhead on macOS/Linux and zero AI overhead on Quest when OFF).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const DEPTH_INPUT_W: u32 = 224;
pub const DEPTH_INPUT_H: u32 = 126;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ai3dStrength {
    #[default]
    Off,
    Subtle,
    Medium,
    Strong,
}

impl Ai3dStrength {
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Subtle,
            Self::Subtle => Self::Medium,
            Self::Medium => Self::Strong,
            Self::Strong => Self::Off,
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Calibrated cinema-IPD horizontal stereo parallax in normalized UV units
    /// (~2.1cm Subtle, ~3.6cm Medium, ~5.7cm Strong on our 2.6m floating Quest 3 screen).
    pub fn parallax_uv(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::Subtle => 0.008,
            Self::Medium => 0.014,
            Self::Strong => 0.022,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Subtle => "SUBTLE",
            Self::Medium => "MEDIUM",
            Self::Strong => "STRONG",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Subtle => "LOW",
            Self::Medium => "MED",
            Self::Strong => "HI",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum XrEnvironment {
    #[default]
    Passthrough,
    DarkTheater,
}

impl XrEnvironment {
    pub fn toggle(self) -> Self {
        match self {
            Self::Passthrough => Self::DarkTheater,
            Self::DarkTheater => Self::Passthrough,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Passthrough => "PASSTHROUGH",
            Self::DarkTheater => "DARK THEATER",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum XrScreenShape {
    #[default]
    Flat,
    Curved,
}

impl XrScreenShape {
    pub fn toggle(self) -> Self {
        match self {
            Self::Flat => Self::Curved,
            Self::Curved => Self::Flat,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Flat => "FLAT",
            Self::Curved => "CURVED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuestXrSettings {
    pub ai_3d: Ai3dStrength,
    pub native_sbs: bool,
    pub environment: XrEnvironment,
    pub screen_shape: XrScreenShape,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct QuestPowerTelemetry {
    pub watts: Option<f64>,
    pub charging: bool,
    pub battery_pct: Option<u8>,
    /// Android PowerManager thermal status (`0=COOL, 1=LIGHT, 2=WARM, 3=HOT, 4+=CRIT`)
    pub thermal_status: i32,
}

impl QuestPowerTelemetry {
    pub fn thermal_label(self) -> &'static str {
        match self.thermal_status {
            ..=0 => "COOL",
            1 => "LIGHT",
            2 => "WARM",
            3 => "HOT",
            _ => "CRIT",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Ai3dRuntimeStats {
    pub infer_us: u32,
    /// `0 = idle`, `1 = CPU`, `2 = NNAPI`
    pub ep_code: i32,
    pub frames_completed: u64,
}

impl Ai3dRuntimeStats {
    pub fn ep_label(self) -> &'static str {
        match self.ep_code {
            2 => "NPU",
            1 => "CPU",
            -1 => "ERR",
            _ => "LOAD",
        }
    }
}

struct SharedQuestState {
    settings: QuestXrSettings,
    depth_bytes: Vec<u8>,
    depth_w: u32,
    depth_h: u32,
    depth_gen: u64,
    ai_stats: Ai3dRuntimeStats,
}

static STATE: OnceLock<Mutex<SharedQuestState>> = OnceLock::new();
static DEPTH_FRAMES_COMPLETED: AtomicU64 = AtomicU64::new(0);

fn state() -> &'static Mutex<SharedQuestState> {
    STATE.get_or_init(|| {
        Mutex::new(SharedQuestState {
            settings: QuestXrSettings::default(),
            depth_bytes: vec![128u8; (DEPTH_INPUT_W * DEPTH_INPUT_H) as usize],
            depth_w: DEPTH_INPUT_W,
            depth_h: DEPTH_INPUT_H,
            depth_gen: 0,
            ai_stats: Ai3dRuntimeStats::default(),
        })
    })
}

pub fn get_settings() -> QuestXrSettings {
    state().lock().map(|g| g.settings).unwrap_or_default()
}

pub fn update_settings<F: FnOnce(&mut QuestXrSettings)>(f: F) -> QuestXrSettings {
    let mut g = state().lock().unwrap_or_else(|e| e.into_inner());
    f(&mut g.settings);
    let updated = g.settings;
    drop(g);
    sync_native_ai_state(updated);
    updated
}

pub fn ai_stats() -> Ai3dRuntimeStats {
    let mut s = state().lock().map(|g| g.ai_stats).unwrap_or_default();
    s.frames_completed = DEPTH_FRAMES_COMPLETED.load(Ordering::Relaxed);
    s
}

/// Copies the latest AI depth map if its generation is newer than `last_gen`.
pub fn copy_latest_depth_if_newer(last_gen: &mut u64, out: &mut Vec<u8>) -> Option<(u32, u32)> {
    let g = state().lock().ok()?;
    if g.depth_gen == *last_gen || g.depth_bytes.is_empty() {
        return None;
    }
    *last_gen = g.depth_gen;
    out.clear();
    out.extend_from_slice(&g.depth_bytes);
    Some((g.depth_w, g.depth_h))
}

#[cfg(target_os = "android")]
unsafe extern "C" {
    fn xb_android_is_xr_mode() -> i32;
    fn xb_android_xr_generation() -> u64;
    fn xb_android_request_xr_mode(enable_xr: i32);
    fn xb_android_read_power_telemetry(
        out_mw: *mut i32,
        out_charging: *mut i32,
        out_pct: *mut i32,
        out_thermal: *mut i32,
    ) -> i32;
    fn xb_android_depth_set_enabled(enabled: i32);
    fn xb_android_depth_submit_rgba(rgba: *const u8, w: u32, h: u32);
}

pub fn sync_ai_depth_engine() {
    sync_native_ai_state(get_settings());
}

#[cfg(target_os = "android")]
fn sync_native_ai_state(s: QuestXrSettings) {
    let want_ai = s.ai_3d.is_enabled() && !s.native_sbs;
    unsafe { xb_android_depth_set_enabled(i32::from(want_ai)) };
    if !want_ai {
        DEPTH_FRAMES_COMPLETED.store(0, Ordering::Relaxed);
        if let Ok(mut g) = state().lock() {
            g.ai_stats = Ai3dRuntimeStats::default();
            g.depth_bytes.fill(128);
            g.depth_gen = g.depth_gen.wrapping_add(1);
        }
    }
}

#[cfg(not(target_os = "android"))]
fn sync_native_ai_state(_s: QuestXrSettings) {}

pub fn is_in_xr_mode() -> bool {
    #[cfg(target_os = "android")]
    {
        unsafe { xb_android_is_xr_mode() != 0 }
    }
    #[cfg(not(target_os = "android"))]
    {
        false
    }
}

pub fn xr_generation() -> u64 {
    #[cfg(target_os = "android")]
    {
        unsafe { xb_android_xr_generation() }
    }
    #[cfg(not(target_os = "android"))]
    {
        0
    }
}

pub fn request_xr_mode(enable_xr: bool) {
    #[cfg(target_os = "android")]
    {
        if !enable_xr {
            // Returning to 2D multitasking cleanly turns off AI 3D so 0 MB stays in RAM
            let _ = update_settings(|s| {
                s.ai_3d = Ai3dStrength::Off;
                s.native_sbs = false;
            });
        }
        unsafe { xb_android_request_xr_mode(i32::from(enable_xr)) };
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = enable_xr;
    }
}

pub fn submit_depth_rgba(rgba: &[u8], w: u32, h: u32) {
    #[cfg(target_os = "android")]
    {
        if rgba.len() >= (w as usize * h as usize * 4) {
            unsafe { xb_android_depth_submit_rgba(rgba.as_ptr(), w, h) };
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (rgba, w, h);
    }
}

pub fn read_quest_power_telemetry() -> QuestPowerTelemetry {
    #[cfg(target_os = "android")]
    {
        let mut mw = -1i32;
        let mut charging = 0i32;
        let mut pct = -1i32;
        let mut thermal = 0i32;
        let ok = unsafe {
            xb_android_read_power_telemetry(&mut mw, &mut charging, &mut pct, &mut thermal)
        };
        if ok == 0 {
            return QuestPowerTelemetry::default();
        }
        QuestPowerTelemetry {
            watts: (mw > 0).then(|| f64::from(mw) / 1000.0),
            charging: charging != 0,
            battery_pct: (0..=100).contains(&pct).then_some(pct as u8),
            thermal_status: thermal,
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        QuestPowerTelemetry::default()
    }
}

/// Formats a compact one-line Quest HUD summary showing live AI 3D latency, thermal status, and battery %.
pub fn format_quest_hud_line(power: QuestPowerTelemetry) -> String {
    let settings = get_settings();
    let in_xr = is_in_xr_mode();
    let bat = power
        .battery_pct
        .map(|p| format!("BAT {p}%"))
        .unwrap_or_else(|| "BAT --".into());
    let therm = power.thermal_label();

    if in_xr && settings.native_sbs {
        format!("XR SBS 3D | {therm} | {bat}")
    } else if in_xr && settings.ai_3d.is_enabled() {
        let ai = ai_stats();
        let ep = ai.ep_label();
        if ai.ep_code < 0 {
            format!("XR AI3D:ERR (MODEL FAIL) | {therm} | {bat}")
        } else if ai.frames_completed == 0 {
            format!(
                "XR AI3D:{} (LOADING...) | {therm} | {bat}",
                settings.ai_3d.short_label()
            )
        } else {
            let ai_ms = ai.infer_us as f64 / 1000.0;
            format!(
                "XR AI3D:{} ({ep} {ai_ms:.0}ms #{}) | {therm} | {bat}",
                settings.ai_3d.short_label(),
                ai.frames_completed % 1000
            )
        }
    } else if in_xr {
        let env = match settings.environment {
            XrEnvironment::Passthrough => "PT",
            XrEnvironment::DarkTheater => "VOID",
        };
        let shape = settings.screen_shape.label();
        format!("XR 2D ({env}/{shape}) | {therm} | {bat}")
    } else {
        format!("QUEST 2D PANEL | {therm} | {bat}")
    }
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xb_android_rust_on_depth_map(
    depth_u8: *const u8,
    width: u32,
    height: u32,
    infer_us: u32,
    ep_code: i32,
) {
    if ep_code < 0 {
        if let Ok(mut g) = state().lock() {
            g.ai_stats.ep_code = ep_code;
        }
        return;
    }
    if depth_u8.is_null() || width == 0 || height == 0 {
        return;
    }
    let len = (width as usize).saturating_mul(height as usize);
    if len > 1_048_576 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(depth_u8, len) };
    if let Ok(mut g) = state().lock() {
        g.depth_bytes.clear();
        g.depth_bytes.extend_from_slice(slice);
        g.depth_w = width;
        g.depth_h = height;
        g.depth_gen = g.depth_gen.wrapping_add(1);
        g.ai_stats.infer_us = infer_us;
        g.ai_stats.ep_code = ep_code;
    }
    DEPTH_FRAMES_COMPLETED.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ai3d_strength_cycles_cleanly_and_increases_parallax() {
        assert_eq!(Ai3dStrength::Off.next(), Ai3dStrength::Subtle);
        assert_eq!(Ai3dStrength::Subtle.next(), Ai3dStrength::Medium);
        assert_eq!(Ai3dStrength::Medium.next(), Ai3dStrength::Strong);
        assert_eq!(Ai3dStrength::Strong.next(), Ai3dStrength::Off);
        assert_eq!(Ai3dStrength::Off.parallax_uv(), 0.0);
        assert!(Ai3dStrength::Subtle.parallax_uv() < Ai3dStrength::Medium.parallax_uv());
        assert!(Ai3dStrength::Medium.parallax_uv() < Ai3dStrength::Strong.parallax_uv());
    }

    #[test]
    fn quest_power_telemetry_maps_thermal_levels() {
        assert_eq!(QuestPowerTelemetry { thermal_status: 0, ..Default::default() }.thermal_label(), "COOL");
        assert_eq!(QuestPowerTelemetry { thermal_status: 2, ..Default::default() }.thermal_label(), "WARM");
        assert_eq!(QuestPowerTelemetry { thermal_status: 3, ..Default::default() }.thermal_label(), "HOT");
        assert_eq!(QuestPowerTelemetry { thermal_status: 5, ..Default::default() }.thermal_label(), "CRIT");
    }
}
