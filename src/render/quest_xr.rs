//! Meta Quest 3 Hybrid 2D <-> OpenXR state, live power/thermal telemetry, and lazy AI Stereo 3D
//! depth-map mailbox (zero overhead on macOS/Linux and zero AI overhead on Quest when OFF).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
pub enum Ai3dDetail {
    Fast,
    #[default]
    Fine,
    Ultra,
    Cinema,
}

impl Ai3dDetail {
    pub fn next(self) -> Self {
        match self {
            Self::Fast => Self::Fine,
            Self::Fine => Self::Ultra,
            Self::Ultra => Self::Cinema,
            Self::Cinema => Self::Fast,
        }
    }

    /// Exact 16:9-friendly multiples of 14 (Depth Anything V2 DINOv2 patch size).
    pub fn dims(self) -> (u32, u32) {
        match self {
            Self::Fast => (224, 126),
            Self::Fine => (280, 154),
            Self::Ultra => (336, 196),
            Self::Cinema => (448, 252),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "FAST (224P)",
            Self::Fine => "FINE (280P)",
            Self::Ultra => "ULTRA (336P)",
            Self::Cinema => "CINEMA (448P)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Fast => "224",
            Self::Fine => "280",
            Self::Ultra => "336",
            Self::Cinema => "448",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuestXrSettings {
    pub ai_3d: Ai3dStrength,
    pub ai_detail: Ai3dDetail,
    pub native_sbs: bool,
    pub environment: XrEnvironment,
    pub screen_shape: XrScreenShape,
}

impl QuestXrSettings {
    const fn to_bits(self) -> u32 {
        let ai_3d = match self.ai_3d {
            Ai3dStrength::Off => 0u32,
            Ai3dStrength::Subtle => 1u32,
            Ai3dStrength::Medium => 2u32,
            Ai3dStrength::Strong => 3u32,
        };
        let ai_detail = match self.ai_detail {
            Ai3dDetail::Fast => 0u32,
            Ai3dDetail::Fine => 1u32,
            Ai3dDetail::Ultra => 2u32,
            Ai3dDetail::Cinema => 3u32,
        };
        let native_sbs = if self.native_sbs { 1u32 } else { 0u32 };
        let env = match self.environment {
            XrEnvironment::Passthrough => 0u32,
            XrEnvironment::DarkTheater => 1u32,
        };
        let shape = match self.screen_shape {
            XrScreenShape::Flat => 0u32,
            XrScreenShape::Curved => 1u32,
        };
        ai_3d | (ai_detail << 2) | (native_sbs << 4) | (env << 5) | (shape << 6)
    }

    const fn from_bits(bits: u32) -> Self {
        let ai_3d = match bits & 0b11 {
            1 => Ai3dStrength::Subtle,
            2 => Ai3dStrength::Medium,
            3 => Ai3dStrength::Strong,
            _ => Ai3dStrength::Off,
        };
        let ai_detail = match (bits >> 2) & 0b11 {
            0 => Ai3dDetail::Fast,
            2 => Ai3dDetail::Ultra,
            3 => Ai3dDetail::Cinema,
            _ => Ai3dDetail::Fine,
        };
        let native_sbs = ((bits >> 4) & 1) != 0;
        let environment = if ((bits >> 5) & 1) != 0 {
            XrEnvironment::DarkTheater
        } else {
            XrEnvironment::Passthrough
        };
        let screen_shape = if ((bits >> 6) & 1) != 0 {
            XrScreenShape::Curved
        } else {
            XrScreenShape::Flat
        };
        Self {
            ai_3d,
            ai_detail,
            native_sbs,
            environment,
            screen_shape,
        }
    }
}

const DEFAULT_SETTINGS_BITS: u32 = QuestXrSettings {
    ai_3d: Ai3dStrength::Off,
    ai_detail: Ai3dDetail::Fine,
    native_sbs: false,
    environment: XrEnvironment::Passthrough,
    screen_shape: XrScreenShape::Flat,
}
.to_bits();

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
    /// `0 = idle/load`, `1 = CPU`, `2 = XNNPACK`, `3 = QNN HTP (NPU)`, `4 = QNN GPU`, `-1 = ERR`
    pub ep_code: i32,
    pub frames_completed: u64,
}

impl Ai3dRuntimeStats {
    pub fn ep_label(self) -> &'static str {
        match self.ep_code {
            4 => "GPU",
            3 => "NPU",
            2 => "XNN",
            1 => "CPU",
            -1 => "ERR",
            _ => "LOAD",
        }
    }
}

struct SharedQuestState {
    settings: QuestXrSettings,
    /// Little-endian 16-bit (`u16` per pixel, `2 * w * h` bytes) normalized depth map (`0..=65535`).
    depth_bytes: Vec<u8>,
    depth_w: u32,
    depth_h: u32,
    depth_is_16bit: bool,
    depth_gen: u64,
    ai_stats: Ai3dRuntimeStats,
}

static STATE: OnceLock<Mutex<SharedQuestState>> = OnceLock::new();
static SETTINGS_BITS: AtomicU32 = AtomicU32::new(DEFAULT_SETTINGS_BITS);
static DEPTH_FRAMES_COMPLETED: AtomicU64 = AtomicU64::new(0);
static DEPTH_GEN_ATOMIC: AtomicU64 = AtomicU64::new(0);
static DEPTH_WORKER_BUSY: AtomicBool = AtomicBool::new(false);

pub fn depth_generation() -> u64 {
    DEPTH_GEN_ATOMIC.load(Ordering::Acquire)
}

pub fn is_depth_worker_busy() -> bool {
    DEPTH_WORKER_BUSY.load(Ordering::Acquire)
}

pub fn mark_depth_worker_busy() {
    DEPTH_WORKER_BUSY.store(true, Ordering::Release);
}

fn fill_neutral_depth_u16(buf: &mut Vec<u8>, w: u32, h: u32) {
    let pixels = (w as usize).saturating_mul(h as usize);
    buf.resize(pixels * 2, 0);
    let mid = 32768u16.to_le_bytes();
    for chunk in buf.chunks_exact_mut(2) {
        chunk[0] = mid[0];
        chunk[1] = mid[1];
    }
}

fn state() -> &'static Mutex<SharedQuestState> {
    STATE.get_or_init(|| {
        let (init_w, init_h) = Ai3dDetail::default().dims();
        let mut depth_bytes = Vec::new();
        fill_neutral_depth_u16(&mut depth_bytes, init_w, init_h);
        Mutex::new(SharedQuestState {
            settings: QuestXrSettings::default(),
            depth_bytes,
            depth_w: init_w,
            depth_h: init_h,
            depth_is_16bit: true,
            depth_gen: 0,
            ai_stats: Ai3dRuntimeStats::default(),
        })
    })
}

/// Lock-free hot-path read of `QuestXrSettings` (zero mutex contention with AI depth uploads).
pub fn get_settings() -> QuestXrSettings {
    QuestXrSettings::from_bits(SETTINGS_BITS.load(Ordering::Acquire))
}

pub fn update_settings<F: FnOnce(&mut QuestXrSettings)>(f: F) -> QuestXrSettings {
    let mut g = state().lock().unwrap_or_else(|e| e.into_inner());
    f(&mut g.settings);
    let updated = g.settings;
    SETTINGS_BITS.store(updated.to_bits(), Ordering::Release);
    drop(g);
    sync_native_ai_state(updated);
    updated
}

pub fn ai_stats() -> Ai3dRuntimeStats {
    let mut s = state().lock().map(|g| g.ai_stats).unwrap_or_default();
    s.frames_completed = DEPTH_FRAMES_COMPLETED.load(Ordering::Relaxed);
    s
}

/// Peeks whether a newer AI depth map is available and returns its `(width, height)` without copying.
pub fn peek_latest_depth_dims(last_gen: u64) -> Option<(u32, u32)> {
    if DEPTH_GEN_ATOMIC.load(Ordering::Acquire) == last_gen {
        return None;
    }
    let g = state().lock().ok()?;
    if g.depth_gen == last_gen || g.depth_bytes.is_empty() {
        return None;
    }
    Some((g.depth_w, g.depth_h))
}

/// Copies the latest AI depth map DIRECTLY into Vulkan's mapped `staging_ptr` slice
/// (eliminating the intermediate `depth_tex.scratch` Vec copy completely!).
pub fn copy_latest_depth_into_staging(
    last_gen: &mut u64,
    dst_staging: &mut [u8],
    dst_16bit: bool,
    expected_w: u32,
    expected_h: u32,
) -> bool {
    let Ok(g) = state().lock() else {
        return false;
    };
    if g.depth_gen == *last_gen || g.depth_bytes.is_empty() {
        return false;
    }
    if g.depth_w != expected_w || g.depth_h != expected_h {
        return false;
    }
    let pixels = (expected_w as usize).saturating_mul(expected_h as usize);
    if dst_16bit {
        if dst_staging.len() < pixels * 2 {
            return false;
        }
        if g.depth_is_16bit && g.depth_bytes.len() >= pixels * 2 {
            dst_staging[..pixels * 2].copy_from_slice(&g.depth_bytes[..pixels * 2]);
        } else if !g.depth_is_16bit && g.depth_bytes.len() >= pixels {
            for (i, &b) in g.depth_bytes[..pixels].iter().enumerate() {
                dst_staging[i * 2] = b;
                dst_staging[i * 2 + 1] = b;
            }
        } else {
            return false;
        }
    } else {
        if dst_staging.len() < pixels {
            return false;
        }
        if g.depth_is_16bit && g.depth_bytes.len() >= pixels * 2 {
            for i in 0..pixels {
                dst_staging[i] = g.depth_bytes[i * 2 + 1];
            }
        } else if !g.depth_is_16bit && g.depth_bytes.len() >= pixels {
            dst_staging[..pixels].copy_from_slice(&g.depth_bytes[..pixels]);
        } else {
            return false;
        }
    }
    *last_gen = g.depth_gen;
    true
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
        DEPTH_WORKER_BUSY.store(false, Ordering::Release);
        if let Ok(mut g) = state().lock() {
            g.ai_stats = Ai3dRuntimeStats::default();
            let (dw, dh) = s.ai_detail.dims();
            fill_neutral_depth_u16(&mut g.depth_bytes, dw, dh);
            g.depth_w = dw;
            g.depth_h = dh;
            g.depth_is_16bit = true;
            g.depth_gen = g.depth_gen.wrapping_add(1);
            DEPTH_GEN_ATOMIC.store(g.depth_gen, Ordering::Release);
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
                "XR AI3D:{} {} ({ep} {ai_ms:.0}ms #{}) | {therm} | {bat}",
                settings.ai_3d.short_label(),
                settings.ai_detail.short_label(),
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
    depth_bytes: *const u8,
    byte_len: u32,
    width: u32,
    height: u32,
    infer_us: u32,
    ep_code: i32,
) {
    if ep_code < 0 {
        DEPTH_WORKER_BUSY.store(false, Ordering::Release);
        if let Ok(mut g) = state().lock() {
            g.ai_stats.ep_code = ep_code;
        }
        return;
    }
    if depth_bytes.is_null() || width == 0 || height == 0 {
        DEPTH_WORKER_BUSY.store(false, Ordering::Release);
        return;
    }
    let pixels = (width as usize).saturating_mul(height as usize);
    let len = byte_len as usize;
    let is_16bit = if len >= pixels.saturating_mul(2) {
        true
    } else if len >= pixels {
        false
    } else {
        DEPTH_WORKER_BUSY.store(false, Ordering::Release);
        return;
    };
    let copy_len = if is_16bit { pixels * 2 } else { pixels };
    if copy_len > 2_097_152 {
        DEPTH_WORKER_BUSY.store(false, Ordering::Release);
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(depth_bytes, copy_len) };
    if let Ok(mut g) = state().lock() {
        g.depth_bytes.clear();
        g.depth_bytes.extend_from_slice(slice);
        g.depth_w = width;
        g.depth_h = height;
        g.depth_is_16bit = is_16bit;
        g.depth_gen = g.depth_gen.wrapping_add(1);
        g.ai_stats.infer_us = infer_us;
        g.ai_stats.ep_code = ep_code;
        DEPTH_GEN_ATOMIC.store(g.depth_gen, Ordering::Release);
    }
    DEPTH_WORKER_BUSY.store(false, Ordering::Release);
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
    fn ai3d_detail_presets_are_exact_vit_patch_multiples() {
        for detail in [
            Ai3dDetail::Fast,
            Ai3dDetail::Fine,
            Ai3dDetail::Ultra,
            Ai3dDetail::Cinema,
        ] {
            let (w, h) = detail.dims();
            assert_eq!(w % 14, 0, "width {w} must be multiple of 14");
            assert_eq!(h % 14, 0, "height {h} must be multiple of 14");
        }
        assert_eq!(Ai3dDetail::Fast.next(), Ai3dDetail::Fine);
        assert_eq!(Ai3dDetail::Fine.next(), Ai3dDetail::Ultra);
        assert_eq!(Ai3dDetail::Ultra.next(), Ai3dDetail::Cinema);
        assert_eq!(Ai3dDetail::Cinema.next(), Ai3dDetail::Fast);
    }

    #[test]
    fn quest_power_telemetry_maps_thermal_levels() {
        assert_eq!(QuestPowerTelemetry { thermal_status: 0, ..Default::default() }.thermal_label(), "COOL");
        assert_eq!(QuestPowerTelemetry { thermal_status: 2, ..Default::default() }.thermal_label(), "WARM");
        assert_eq!(QuestPowerTelemetry { thermal_status: 3, ..Default::default() }.thermal_label(), "HOT");
        assert_eq!(QuestPowerTelemetry { thermal_status: 5, ..Default::default() }.thermal_label(), "CRIT");
    }

    #[test]
    fn quest_xr_settings_bitpack_roundtrips_all_combinations() {
        assert_eq!(
            QuestXrSettings::from_bits(DEFAULT_SETTINGS_BITS),
            QuestXrSettings::default()
        );
        for ai_3d in [
            Ai3dStrength::Off,
            Ai3dStrength::Subtle,
            Ai3dStrength::Medium,
            Ai3dStrength::Strong,
        ] {
            for ai_detail in [
                Ai3dDetail::Fast,
                Ai3dDetail::Fine,
                Ai3dDetail::Ultra,
                Ai3dDetail::Cinema,
            ] {
                for native_sbs in [false, true] {
                    for environment in [XrEnvironment::Passthrough, XrEnvironment::DarkTheater] {
                        for screen_shape in [XrScreenShape::Flat, XrScreenShape::Curved] {
                            let s = QuestXrSettings {
                                ai_3d,
                                ai_detail,
                                native_sbs,
                                environment,
                                screen_shape,
                            };
                            assert_eq!(QuestXrSettings::from_bits(s.to_bits()), s);
                        }
                    }
                }
            }
        }
    }
}
