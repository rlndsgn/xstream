use crate::audio::{AudioEngine, UiSound};
use crate::auth::{AuthClient, BootCapabilities, XCloudCredentials, XHomeCredentials};
use crate::awdl::AwdlSuppressor;
use crate::config::{is_always_remote_stamped, save_always_remote_stamp};
use crate::diagnose::{
    FlightEvent, FrameTraceSample, SessionDiagnostics, SessionFlightHeader, SessionFlightRecorder,
};
#[cfg(target_os = "linux")]
use crate::input::linux_evdev_wake::LinuxEvdevWakeWatcher;
use crate::input::{AppAction, InputManager, MenuNav, UiHaptic};
use crate::platform::{self, StreamingActivityGuard, ThreadRole};
use crate::power::{PowerEvent, PowerMonitor, SuspendClockDetector};
use crate::protocol::input::GamepadInputFrame;
use crate::render::cloud_ui::{
    CLOUD_UI_H, CLOUD_UI_W, CloudUi, CloudUiAction, ControllerFamily, UiFeedback,
};
use crate::render::hud::{
    BootConsole, BootLogLevel, BootMenuOption, BootStatusEvent, HudCanvas, HudSnapshot,
    SystemPowerReading, read_system_power_status,
};
#[cfg(target_os = "macos")]
use crate::input::macos_gc::{
    self as native_keys, KEY_1, KEY_2, KEY_3, KEY_BACKSPACE, KEY_DOWN, KEY_ESCAPE, KEY_F1,
    KEY_LEFT, KEY_RETURN, KEY_RIGHT, KEY_S, KEY_SPACE, KEY_UP, KEY_W,
};
#[cfg(target_os = "android")]
use crate::input::android_input::{
    self as native_keys, KEY_1, KEY_2, KEY_3, KEY_BACKSPACE, KEY_DOWN, KEY_ESCAPE, KEY_F1,
    KEY_LEFT, KEY_RETURN, KEY_RIGHT, KEY_S, KEY_SPACE, KEY_UP, KEY_W,
};
#[cfg(target_os = "macos")]
use crate::render::metal_macos::{
    KEYMOD_CMD, KEYMOD_CTRL, MetalMacosPresenter as NativePresenter,
    RawMacosWinEvent as RawNativeWinEvent, WIN_EVENT_CLOSE, WIN_EVENT_FOCUS_GAINED,
    WIN_EVENT_FOCUS_LOST, WIN_EVENT_KEY_DOWN, WIN_EVENT_MINIMIZED, WIN_EVENT_MOUSE_DOWN,
    WIN_EVENT_MOUSE_MOVE, WIN_EVENT_QUIT, WIN_EVENT_RESIZED, WIN_EVENT_SCROLL,
    wake_macos_window as wake_native_window,
};
#[cfg(target_os = "android")]
use crate::render::vulkan_android::{
    KEYMOD_CMD, KEYMOD_CTRL, RawAndroidWinEvent as RawNativeWinEvent,
    VulkanAndroidPresenter as NativePresenter, WIN_EVENT_CLOSE, WIN_EVENT_FOCUS_GAINED,
    WIN_EVENT_FOCUS_LOST, WIN_EVENT_KEY_DOWN, WIN_EVENT_MINIMIZED, WIN_EVENT_MOUSE_DOWN,
    WIN_EVENT_MOUSE_MOVE, WIN_EVENT_QUIT, WIN_EVENT_RESIZED, WIN_EVENT_SCROLL,
    wake_android_window as wake_native_window,
};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use crate::render::sdl_presenter::{SdlPresenter, SdlTextureCache};
#[cfg(target_os = "linux")]
use crate::render::vulkan_linux::{VulkanLinuxPresenter, VulkanPresentTimings};
use crate::render::{PresentModePref, RenderConfig, compute_aspect_rect};
#[cfg(target_os = "linux")]
use crate::video::decoder::DecodeBackend;
use crate::video::decoder::{DecodedFrame, VideoDecoder};
use crate::video::depacketizer::VideoAccessUnit;
use crate::video::mailbox::FrameMailbox;
use crate::video::pacer::AdaptiveFramePacer;
use crate::webrtc::lan::discover_local_ipv4_interfaces;
use crate::webrtc::{
    InputCommand, LiveSessionTelemetry, MediaSinks, SessionEndKind, SessionRunConfig,
    run_streaming_session,
};
use crate::xcloud::{CloudCatalog, CloudGame, XCloudCatalogClient};
use crate::xhome::wake::wake_console;
use crate::xhome::{RemoteConsole, XHomeClient};
use anyhow::{Result, anyhow};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::controller::Button as SdlButton;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::event::Event;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::keyboard::Keycode;
use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tokio_mpsc;
use tokio::sync::oneshot;
use tracing::{debug, info, warn};

/// Zero-sized custom SDL2 event pushed when the background WebRTC session terminates.
#[cfg(not(any(target_os = "macos", target_os = "android")))]
struct SessionEndedWake;
/// Zero-sized custom SDL2 event pushed when OS suspend/resume (`systemd-logind`) fires.
#[cfg(not(any(target_os = "macos", target_os = "android")))]
struct PowerEventWake;
/// Zero-sized custom SDL2 event pushed when background Cloud UI cover art or metadata arrives.
#[cfg(not(any(target_os = "macos", target_os = "android")))]
struct ArtReadyWake;

#[cfg(not(any(target_os = "macos", target_os = "android")))]
static SDL_ART_WAKE_SENDER: std::sync::OnceLock<std::sync::Mutex<sdl2::event::EventSender>> =
    std::sync::OnceLock::new();

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn wake_sdl_cloud_art() {
    if let Some(lock) = SDL_ART_WAKE_SENDER.get()
        && let Ok(sender) = lock.lock()
    {
        let _ = sender.push_custom_event(ArtReadyWake);
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
type PlatformEventPump = sdl2::EventPump;

#[cfg(any(target_os = "macos", target_os = "android"))]
struct PlatformEventPump {
    session_ended: Arc<AtomicBool>,
    scratch: Vec<RawNativeWinEvent>,
}

#[cfg(any(target_os = "macos", target_os = "android"))]
struct SdlTextureCache<'a>(std::marker::PhantomData<&'a ()>);

/// Metadata needed to refresh tokens, optionally wake the Xbox, and reconnect cleanly after
/// Steam Deck wakes from sleep.
#[derive(Debug, Clone)]
pub struct ReconnectContext {
    pub token_path: PathBuf,
    pub region: Option<String>,
    pub console_query: Option<String>,
    pub wake_ip: Option<Ipv4Addr>,
}

/// Startup boot-target preference (CLI override or automatic adaptive BIOS selector).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BootModePreference {
    #[default]
    Auto,
    ForceXbox,
    ForceCloud,
    ForceBootMenu,
}

#[derive(Debug, Clone)]
pub struct PlayOptions {
    pub session: SessionRunConfig,
    pub boot_mode: BootModePreference,
    pub present_mode: PresentModePref,
    pub fullscreen: bool,
    pub show_hud: bool,
    pub enable_audio: bool,
    pub audio_gain: f32,
    pub deadzone: f32,
    pub rumble_gain: f32,
    pub drm_render_node: Option<String>,
    pub allow_sw_decode: bool,
    pub force_sdl_presenter: bool,
    pub cpu_vasync: bool,
    pub raw_pacing: bool,
    pub suppress_awdl: bool,
    pub enable_session_log: bool,
    pub reconnect: ReconnectContext,
}

enum DesktopPresenter {
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    Sdl(SdlPresenter),
    #[cfg(any(target_os = "macos", target_os = "android"))]
    Native(NativePresenter),
}

impl DesktopPresenter {
    fn backend_label(&self) -> &str {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => p.backend_label(),
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => p.backend_label(),
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    fn sdl_texture_creator(
        &self,
    ) -> Option<sdl2::render::TextureCreator<sdl2::video::WindowContext>> {
        match self {
            Self::Sdl(p) => Some(p.texture_creator()),
        }
    }

    fn set_window_title(&mut self, title: &str) {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => p.set_window_title(title),
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => p.set_window_title(title),
        }
    }

    fn toggle_fullscreen(&mut self) -> Result<bool> {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => p.toggle_fullscreen(),
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => p.toggle_fullscreen(),
        }
    }

    fn set_cursor_auto_hide(&mut self, enabled: bool) {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(_) => {
                let _ = enabled;
            }
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => p.set_cursor_auto_hide(enabled),
        }
    }

    fn drawable_size(&self) -> (u32, u32) {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => p.output_size(),
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => p.drawable_size(),
        }
    }

    fn present_rgba(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        rgba: &[u8],
        w: u32,
        h: u32,
    ) -> Result<()> {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_rgba(cache, rgba, w, h)?;
                }
                Ok(())
            }
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => {
                let _ = sdl_cache;
                p.present_rgba(rgba, w, h)
            }
        }
    }

    fn release_boot_texture(&mut self, sdl_cache: &mut Option<SdlTextureCache<'_>>) {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(_) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    cache.release_boot_texture();
                }
            }
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => {
                let _ = sdl_cache;
                p.release_boot_texture();
            }
        }
    }

    fn present_boot_screen(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        rgba: &[u8],
    ) -> Result<()> {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_boot_screen(cache, rgba)?;
                }
                Ok(())
            }
            #[cfg(any(target_os = "macos", target_os = "android"))]
            Self::Native(p) => {
                let _ = sdl_cache;
                p.present_boot_screen(rgba)
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    fn present_frame(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<(u64, u64, u64, u64)> {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_frame(cache, frame, hud_overlay)?;
                    Ok((p.last_present_us, 0, 0, p.last_present_us))
                } else {
                    Ok((0, 0, 0, 0))
                }
            }
            #[cfg(target_os = "macos")]
            Self::Native(p) => {
                let _ = sdl_cache;
                p.present_frame(frame, hud_overlay)?;
                Ok((p.last_present_us, 0, 0, p.last_present_us))
            }
        }
    }

    #[cfg(target_os = "android")]
    fn present_frame_with_fresher<F>(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<(u64, u64, u64, u64)>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        match self {
            Self::Native(p) => {
                let _ = sdl_cache;
                p.present_frame_with_fresher(frame, hud_overlay, take_fresher)?;
                Ok((
                    p.last_present_us,
                    p.last_fence_us,
                    p.last_acquire_us,
                    p.last_submit_us,
                ))
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    fn present_cached_hud(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        match self {
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_cached_hud(cache, hud_overlay)?;
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Self::Native(p) => {
                let _ = sdl_cache;
                p.present_cached_hud(hud_overlay)
            }
        }
    }

    #[cfg(target_os = "android")]
    fn present_cached_hud_with_fresher<F>(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        hud_overlay: Option<(&[u8], bool)>,
        take_fresher: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Option<DecodedFrame>,
    {
        match self {
            Self::Native(p) => {
                let _ = sdl_cache;
                p.present_cached_hud_with_fresher(hud_overlay, take_fresher)
            }
        }
    }
}

enum SessionLoopExit {
    UserQuit,
    ReturnToCloudUi,
    SwitchToRemotePlay,
    SessionEnded,
    StreamStalled,
    GoingToSleep(oneshot::Sender<()>),
    WokeFromSleep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuickMenuChoice {
    Resume,
    ToggleHud,
    TogglePacing,
    #[cfg(target_os = "android")]
    QuestCycleAi3d,
    #[cfg(target_os = "android")]
    QuestCycleAiDetail,
    #[cfg(target_os = "android")]
    QuestToggleDisplayMode,
    #[cfg(target_os = "android")]
    QuestToggleEnvironment,
    #[cfg(target_os = "android")]
    QuestToggleScreenShape,
    #[cfg(target_os = "android")]
    QuestToggleNativeSbs,
    ReturnToCloudUi,
    SwitchToRemotePlay,
    QuitApp,
}

fn build_quick_menu_items(
    is_cloud_session: bool,
    hud_visible: bool,
    smooth_pacing: bool,
    has_xbox: bool,
    has_xcloud: bool,
) -> Vec<(String, QuickMenuChoice)> {
    let mut items: Vec<(String, QuickMenuChoice)> = Vec::with_capacity(11);
    items.push(("RESUME GAME".into(), QuickMenuChoice::Resume));
    items.push((
        if hud_visible {
            "PERFORMANCE HUD: ON  (TOGGLE OFF)".into()
        } else {
            "PERFORMANCE HUD: OFF (TOGGLE ON)".into()
        },
        QuickMenuChoice::ToggleHud,
    ));
    items.push((
        if smooth_pacing {
            "FRAME PACING: SMOOTH (AUTO)".into()
        } else {
            "FRAME PACING: RAW (0MS)".into()
        },
        QuickMenuChoice::TogglePacing,
    ));
    #[cfg(target_os = "android")]
    {
        let q = crate::render::quest_xr::get_settings();
        let in_xr = crate::render::quest_xr::is_in_xr_mode();
        items.push((
            format!("AI STEREO 3D: {} (CYCLE)", q.ai_3d.label()),
            QuickMenuChoice::QuestCycleAi3d,
        ));
        if q.ai_3d.is_enabled() || in_xr {
            items.push((
                format!("AI 3D DETAIL: {} (CYCLE)", q.ai_detail.label()),
                QuickMenuChoice::QuestCycleAiDetail,
            ));
        }
        items.push((
            if in_xr {
                "DISPLAY: XR MODE -> 2D MULTITASK".into()
            } else {
                "DISPLAY: 2D WINDOW -> XR THEATER".into()
            },
            QuickMenuChoice::QuestToggleDisplayMode,
        ));
        if in_xr {
            items.push((
                format!("XR SPACE: {}", q.environment.label()),
                QuickMenuChoice::QuestToggleEnvironment,
            ));
            items.push((
                format!("XR SCREEN: {}", q.screen_shape.label()),
                QuickMenuChoice::QuestToggleScreenShape,
            ));
        }
        items.push((
            if q.native_sbs {
                "NATIVE SBS 3D: ON  (TOGGLE OFF)".into()
            } else {
                "NATIVE SBS 3D: OFF (TOGGLE ON)".into()
            },
            QuickMenuChoice::QuestToggleNativeSbs,
        ));
    }
    if is_cloud_session {
        items.push((
            "EXIT GAME -> XCLOUD LIBRARY".into(),
            QuickMenuChoice::ReturnToCloudUi,
        ));
        if has_xbox {
            items.push((
                "SWITCH TO REMOTE PLAY ON XBOX".into(),
                QuickMenuChoice::SwitchToRemotePlay,
            ));
        }
    } else if has_xcloud {
        items.push((
            "OPEN XCLOUD GAME LIBRARY".into(),
            QuickMenuChoice::ReturnToCloudUi,
        ));
    }
    items.push(("QUIT XSTREAM".into(), QuickMenuChoice::QuitApp));
    items
}

#[derive(Default)]
struct DecodeTelemetry {
    decoded_frames: AtomicU64,
    last_decode_us: AtomicU64,
    last_reasm_us: AtomicU64,
    last_au_gap_us: AtomicU64,
    decode_errors: AtomicU64,
    vcn_busy_handoffs: AtomicU64,
}

/// Launches the playable low-latency native Xbox Remote Play client on the OS main thread.
///
/// Opens the Vulkan/SDL window immediately (~50 ms) with a retro BIOS / terminal boot log so
/// startup auth, Wake-on-Xbox, provisioning, SDP, ICE, and DataChannel progress are visible in
/// real time (zero scary black screen!) and cancellable at any moment with `B` / `Esc`.
///
/// Thread topology (5 threads, zero busy-waiting):
/// 1. Main Thread: SDL2 Window + Vulkan/Metal NV12 presentation + BIOS Boot / Telemetry HUD + Gamepad/Rumble
/// 2. WebRTC Thread: Tokio + `str0m` Sans-I/O UDP loop + RFC 6184 H.264 depacketizer
/// 3. Video Decode Thread: `libavcodec` HW decode (VA-API / VideoToolbox) -> 1-slot `FrameMailbox`
/// 4. Audio Decode Thread: `libopus` 48kHz stereo f32 -> lock-free `rtrb` SPSC ring buffer
/// 5. Audio Output RT Thread: PipeWire RT (Linux) / CoreAudio via SDL2 (macOS)
pub fn run_playable_client(rt: tokio::runtime::Runtime, opts: PlayOptions) -> Result<()> {
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let (
        sdl,
        video_subsys,
        event_subsys,
        controller_subsys,
        power_monitor,
    ) = {
        // On SteamOS / Linux, prefer native Wayland directly into Gamescope (VK_KHR_wayland_surface)
        // before X11 fallback. Keep default kernel timer slack on the SDL main thread so Zen 2 cores
        // drop cleanly into deep C6 sleep between 60 Hz frames (1 ns PR_SET_TIMERSLACK stays exclusively
        // on the str0m UDP network thread where sub-millisecond timing matters).
        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("SDL_VIDEODRIVER").is_none() {
                let _ = sdl2::hint::set("SDL_VIDEODRIVER", "wayland,x11");
            }
            let _ = sdl2::hint::set("SDL_VIDEO_WAYLAND_PREFER_LIBDECOR", "0");
        }

        // Let Tokio handle Ctrl+C cleanly so SIGINT triggers single-DELETE teardown & wakes SDL2
        let _ = sdl2::hint::set("SDL_NO_SIGNAL_HANDLERS", "1");
        // Keep gamepad events active even when window loses focus momentarily
        let _ = sdl2::hint::set("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1");

        let sdl = sdl2::init().map_err(|e| anyhow!("SDL2 init failed: {e}"))?;
        let video_subsys = sdl
            .video()
            .map_err(|e| anyhow!("SDL2 video subsystem init failed: {e}"))?;
        let event_subsys = sdl
            .event()
            .map_err(|e| anyhow!("SDL2 event subsystem init failed: {e}"))?;
        let controller_subsys = sdl
            .game_controller()
            .map_err(|e| anyhow!("SDL2 game_controller subsystem init failed: {e}"))?;

        let _ = event_subsys.register_custom_event::<SessionEndedWake>();
        let _ = event_subsys.register_custom_event::<PowerEventWake>();
        let _ = event_subsys.register_custom_event::<ArtReadyWake>();
        let _ = SDL_ART_WAKE_SENDER.set(std::sync::Mutex::new(event_subsys.event_sender()));

        let power_wake_sender = event_subsys.event_sender();
        let power_monitor = PowerMonitor::start(move || {
            let _ = power_wake_sender.push_custom_event(PowerEventWake);
        });
        (sdl, video_subsys, event_subsys, controller_subsys, power_monitor)
    };

    #[cfg(any(target_os = "macos", target_os = "android"))]
    let power_monitor = PowerMonitor::start(wake_native_window);

    let mut suspend_clock = SuspendClockDetector::new();

    // 1. Initialize hardware H.264 decoder (VA-API on Linux / VideoToolbox on macOS)
    let mut initial_decoder = Some(VideoDecoder::new(
        opts.drm_render_node.as_deref(),
        opts.allow_sw_decode,
    )?);
    let decode_backend = initial_decoder.as_ref().unwrap().backend();
    if !decode_backend.is_hardware() {
        println!();
        println!("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
        println!("WARNING: Hardware H.264 decode unavailable — running CPU FALLBACK");
        println!("         Expect higher CPU usage and battery draw!");
        println!("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
        println!();
    }

    // 2. Open audio engine; on Linux with PipeWire, `sdl.audio()` is initialized LAZILY only if
    //    native PipeWire fails (avoids spawning an unused 2nd PipeWire client + hotplug thread).
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let mut audio_subsys: Option<sdl2::AudioSubsystem> = None;
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let mut initial_audio_engine = if opts.enable_audio {
        match AudioEngine::start(&sdl, &mut audio_subsys, opts.audio_gain) {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("Audio output initialization failed ({e}); continuing with video only");
                None
            }
        }
    } else {
        None
    };

    #[cfg(any(target_os = "macos", target_os = "android"))]
    let mut initial_audio_engine = if opts.enable_audio {
        match AudioEngine::start(opts.audio_gain) {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("Native RT audio initialization failed ({e}); continuing with video only");
                None
            }
        }
    } else {
        None
    };

    // 3. Create optimal GPU presenter FIRST on macOS so NSApplication + NSWindow are active
    //    before Apple GameController.framework enumerates paired Bluetooth controllers.
    let (init_w, init_h) = default_window_size(opts.session.resolution.dimensions());
    let render_cfg = RenderConfig {
        title: format!("XSTREAM | {} | Connecting...", opts.session.console_name),
        initial_width: init_w,
        initial_height: init_h,
        fullscreen: opts.fullscreen,
        present_mode: opts.present_mode,
    };

    #[cfg(target_os = "linux")]
    let mut vulkan_presenter =
        if decode_backend == DecodeBackend::VaapiZeroCopy && !opts.force_sdl_presenter {
            match VulkanLinuxPresenter::new(&video_subsys, &render_cfg, !opts.cpu_vasync) {
                Ok(vk) => Some(vk),
                Err(e) => {
                    warn!(
                        "Vulkan Zero-Copy DMA-BUF init failed ({e}); falling back to SDL2 presenter"
                    );
                    None
                }
            }
        } else {
            None
        };

    #[cfg(target_os = "linux")]
    let use_async_vaapi_sync = vulkan_presenter
        .as_ref()
        .is_some_and(VulkanLinuxPresenter::supports_gpu_vcn_sync)
        && !opts.cpu_vasync;
    #[cfg(not(target_os = "linux"))]
    let use_async_vaapi_sync = false;

    if let Some(ref mut dec) = initial_decoder {
        dec.set_async_vaapi_sync(use_async_vaapi_sync);
    }

    #[cfg(target_os = "linux")]
    let mut sdl_presenter = if vulkan_presenter.is_none() {
        Some(DesktopPresenter::Sdl(SdlPresenter::new(
            &video_subsys,
            &render_cfg,
        )?))
    } else {
        None
    };

    #[cfg(any(target_os = "macos", target_os = "android"))]
    let mut sdl_presenter = {
        let _ = decode_backend;
        Some(DesktopPresenter::Native(NativePresenter::new(&render_cfg)?))
    };

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "android")))]
    let mut sdl_presenter = Some(DesktopPresenter::Sdl(SdlPresenter::new(
        &video_subsys,
        &render_cfg,
    )?));

    // 4. Initialize physical gamepad + rumble + keyboard input manager
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let mut input_mgr = InputManager::new(controller_subsys, opts.deadzone, opts.rumble_gain);
    #[cfg(any(target_os = "macos", target_os = "android"))]
    let mut input_mgr = InputManager::new(opts.deadzone, opts.rumble_gain);

    let presenter_label: String = {
        #[cfg(target_os = "linux")]
        if let Some(ref vk) = vulkan_presenter {
            vk.backend_label().to_string()
        } else {
            sdl_presenter
                .as_ref()
                .map(|p| p.backend_label().to_string())
                .unwrap_or_default()
        }
        #[cfg(not(target_os = "linux"))]
        sdl_presenter
            .as_ref()
            .map(|p| p.backend_label().to_string())
            .unwrap_or_default()
    };

    let audio_label = initial_audio_engine
        .as_ref()
        .map_or("Disabled (--no-audio)", AudioEngine::backend_name);

    let swapchain_info: String = {
        #[cfg(target_os = "linux")]
        {
            vulkan_presenter
                .as_ref()
                .map(VulkanLinuxPresenter::swapchain_debug_info)
                .unwrap_or_default()
        }
        #[cfg(not(target_os = "linux"))]
        {
            String::new()
        }
    };
    let display_mode_info: String = {
        #[cfg(target_os = "linux")]
        {
            vulkan_presenter
                .as_ref()
                .map(VulkanLinuxPresenter::display_mode_summary)
                .unwrap_or_default()
        }
        #[cfg(not(target_os = "linux"))]
        {
            String::new()
        }
    };

    let controller_label = input_mgr
        .controller_name()
        .unwrap_or_else(|| "None detected yet (hot-plug ready; Keyboard active)".into());

    // 5. Persistent UI / Presenter / Boot Console state shared across startup & sleep/wake
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let sdl_tex_creator = sdl_presenter
        .as_ref()
        .and_then(DesktopPresenter::sdl_texture_creator);
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let mut sdl_tex_cache = sdl_tex_creator.as_ref().map(SdlTextureCache::new);
    #[cfg(any(target_os = "macos", target_os = "android"))]
    let mut sdl_tex_cache: Option<SdlTextureCache<'_>> = None;

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let mut event_pump = sdl
        .event_pump()
        .map_err(|e| anyhow!("SDL2 event_pump failed: {e}"))?;
    #[cfg(any(target_os = "macos", target_os = "android"))]
    let mut event_pump = PlatformEventPump {
        session_ended: Arc::new(AtomicBool::new(false)),
        scratch: Vec::with_capacity(64),
    };
    #[cfg(any(target_os = "macos", target_os = "android"))]
    input_mgr.set_wake_callback(Some(wake_native_window));

    // Start focus-aware macOS AWDL (`awdl0`) Wi-Fi hitch suppressor + App Nap / display-sleep
    // guard (both are zero-overhead no-ops on Linux/SteamOS). Automatically release on window
    // FocusLost / Minimize / Hide / Sleep and on Drop/exit.
    let mut focus_guards = FocusGuards {
        awdl: AwdlSuppressor::start(opts.suppress_awdl, true),
        activity: StreamingActivityGuard::new(true),
    };

    let route_badge = if opts.session.strict_lan {
        "DIRECT-LAN"
    } else {
        "AUTO-ROUTE"
    };
    let footer_specs = format!(
        "{}@60 | {}KBPS",
        opts.session.resolution.label().to_uppercase(),
        opts.session.max_video_bitrate_kbps
    );
    let hw_line = format!(
        "DEC: {} | REN: {} | AUD: {}",
        decode_backend.label(),
        short_render_label(&presenter_label),
        audio_label
    );
    let mut boot_console = BootConsole::new(
        format!(
            "XSTREAM BIOS v{} // BARE-METAL xHOME",
            env!("CARGO_PKG_VERSION")
        ),
        hw_line,
        route_badge,
        footer_specs,
    );
    boot_console.push_line(
        BootLogLevel::Ok,
        format!("Display ready: {presenter_label}"),
    );
    boot_console.push_line(
        if decode_backend.is_hardware() {
            BootLogLevel::Ok
        } else {
            BootLogLevel::Warn
        },
        format!("Video decoder: {}", decode_backend.label()),
    );
    boot_console.push_line(
        BootLogLevel::Ok,
        format!("Audio: {audio_label} | Pad: {controller_label}"),
    );
    #[cfg(target_os = "macos")]
    {
        if focus_guards.activity.is_active() {
            boot_console.push_line(
                BootLogLevel::Ok,
                "macOS native: P-core QoS + WMM VI + App Nap/Display guard",
            );
        }
        if focus_guards.awdl.is_active() {
            boot_console.push_line(
                BootLogLevel::Ok,
                "macOS AWDL Wi-Fi guard: ACTIVE (focus-aware)",
            );
        } else if opts.suppress_awdl {
            boot_console.push_line(
                BootLogLevel::Info,
                "macOS AWDL guard inactive (run `xstream setup-awdl` to eliminate Wi-Fi hitches)",
            );
        }
    }
    #[cfg(target_os = "android")]
    {
        boot_console.push_line(
            BootLogLevel::Ok,
            "Quest native: 0-alloc AHB cache + SYNC_FD GPU sync + ADPF",
        );
    }
    boot_console.set_busy(Some("Probing Xbox Remote Play & xCloud...".into()));
    if boot_console.tick_and_render_if_needed(true) {
        present_boot_screen(
            &boot_console,
            #[cfg(target_os = "linux")]
            &mut vulkan_presenter,
            &mut sdl_presenter,
            &mut sdl_tex_cache,
        );
    }

    // Probe BOTH xHome (paired Xbox consoles) and xCloud (Game Pass / Free-to-Play) on every boot,
    // show the 3-option BIOS Boot Selector when both are available (unless install-stamped Always
    // Remote), and optionally run the Microsoft-style Cover-Art Cloud UI right inside this window!
    let mut boot_ctx = BootSessionContext::default();
    let (mut current_rt, mut current_xhome, mut active_session_cfg) =
        match run_boot_and_select_session(
            rt,
            &opts,
            &mut boot_ctx,
            &mut event_pump,
            &power_monitor,
            &mut focus_guards,
            &mut input_mgr,
            initial_audio_engine.as_ref(),
            &mut boot_console,
            route_badge,
            #[cfg(target_os = "linux")]
            &mut vulkan_presenter,
            &mut sdl_presenter,
            &mut sdl_tex_cache,
        ) {
            BootFlowOutcome::StartSession {
                rt,
                xhome,
                session_cfg,
            } => (Some(rt), xhome, session_cfg),
            BootFlowOutcome::QuitApp => {
                if focus_guards.awdl.is_active() {
                    info!(
                        "[AWDL] Restoring awdl0 on exit (suppressed {} wakeups during session)",
                        focus_guards.awdl.suppression_count()
                    );
                }
                drop(focus_guards);
                drop(power_monitor);
                drop(sdl_tex_cache);
                #[cfg(not(any(target_os = "macos", target_os = "android")))]
                drop(sdl_tex_creator);
                drop(sdl_presenter);
                #[cfg(target_os = "linux")]
                drop(vulkan_presenter);
                return Ok(());
            }
        };

    let init_title = format!(
        "XSTREAM | {} | Connecting...",
        active_session_cfg.console_name
    );
    #[cfg(target_os = "linux")]
    if let Some(ref mut vk) = vulkan_presenter {
        vk.set_window_title(&init_title);
    }
    if let Some(ref mut pres) = sdl_presenter {
        pres.set_window_title(&init_title);
    }

    // Re-check connected controllers after startup auth (Steam Input often spawns its virtual
    // gamepad ~0.5-1s after launch) so the flight log header reflects every active controller.
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    input_mgr.attach_all_available();
    #[cfg(any(target_os = "macos", target_os = "android"))]
    {
        let _ = input_mgr.poll_gamepad();
    }
    let controller_label = input_mgr
        .controller_name()
        .unwrap_or_else(|| "None detected yet (hot-plug ready; Keyboard active)".into());

    let flight_recorder = if opts.enable_session_log {
        SessionFlightRecorder::start(SessionFlightHeader {
            console_name: active_session_cfg.console_name.clone(),
            requested_resolution: active_session_cfg.resolution.label().to_string(),
            bitrate_kbps: active_session_cfg.max_video_bitrate_kbps,
            strict_lan: active_session_cfg.strict_lan,
            present_mode_pref: format!("{:?}", opts.present_mode),
            decode_backend: decode_backend.label().to_string(),
            render_backend: presenter_label.clone(),
            swapchain_info,
            display_mode: display_mode_info.clone(),
            audio_backend: audio_label.to_string(),
            controller_name: controller_label.clone(),
        })
    } else {
        SessionFlightRecorder::disabled()
    };
    let flight_handle = flight_recorder.handle();

    println!();
    println!("=== XSTREAM Playable Pipeline Ready ===");
    println!("  Console:      {}", active_session_cfg.console_name);
    println!("  Video Decode: {}", decode_backend.label());
    println!("  Video Render: {presenter_label}");
    if !display_mode_info.is_empty() {
        println!("  Display Mode: {display_mode_info}");
    }
    println!("  Audio Output: {audio_label}");
    println!("  Controller:   {controller_label}");
    if let Some(log_path) = flight_recorder.path() {
        println!("  Session Log:  {}", log_path.display());
    }
    if let Some(csv_path) = flight_recorder.csv_path() {
        println!("  Frametime CSV:{}", csv_path.display());
    }
    println!(
        "  Controls:     Arrows=D-Pad | WASD=LStick | IJKL=RStick | Enter/Space=A | Esc/Bksp=B | X/Y | Q/E=LB/RB | 1/3=LT/RT | P/G=Guide | Tab=View | M=Menu"
    );
    println!(
        "  Hotkeys:      View+Menu or F3/`=Telemetry HUD | F11/Cmd+F=Fullscreen | F5=Keyframe | Ctrl+Q/Cmd+Q=Quit"
    );

    let mut diagnostics = SessionDiagnostics::new(
        active_session_cfg.console_name.clone(),
        decode_backend.label().to_string(),
        decode_backend.is_hardware(),
        presenter_label.clone(),
        audio_label.to_string(),
    );
    diagnostics.display_mode = display_mode_info;

    let mut hud_visible = opts.show_hud;
    let mut smooth_pacing_enabled = !opts.raw_pacing;
    let mut hud_canvas = HudCanvas::new();
    let mut last_xbox_ip: Option<Ipv4Addr> = opts.reconnect.wake_ip;
    let mut consecutive_auto_reconnects: u32 = 0;
    let final_net_res: Result<()>;

    'session_outer: loop {
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        input_mgr.attach_all_available();
        #[cfg(any(target_os = "macos", target_os = "android"))]
        {
            let _ = input_mgr.poll_gamepad();
        }
        for msg in input_mgr.drain_log_events() {
            flight_handle.record(FlightEvent::SessionNote {
                t_ms: flight_handle.elapsed_ms(),
                tag: "CTRL",
                msg,
            });
        }
        let session_started_at = Instant::now();
        let end_kind = Arc::new(AtomicU8::new(SessionEndKind::Unknown as u8));
        let mut decoder = match initial_decoder.take() {
            Some(dec) => dec,
            None => VideoDecoder::new(opts.drm_render_node.as_deref(), opts.allow_sw_decode)?,
        };
        decoder.set_async_vaapi_sync(use_async_vaapi_sync);
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        let mut audio_engine = match initial_audio_engine.take() {
            Some(eng) => Some(eng),
            None => if opts.enable_audio {
                match AudioEngine::start(&sdl, &mut audio_subsys, opts.audio_gain) {
                    Ok(engine) => Some(engine),
                    Err(e) => {
                        warn!("Audio reopen after wake failed ({e}); continuing with video only");
                        None
                    }
                }
            } else {
                None
            },
        };
        #[cfg(any(target_os = "macos", target_os = "android"))]
        let mut audio_engine = match initial_audio_engine.take() {
            Some(eng) => Some(eng),
            None => if opts.enable_audio {
                match AudioEngine::start(opts.audio_gain) {
                    Ok(engine) => Some(engine),
                    Err(e) => {
                        warn!("Native audio reopen after wake failed ({e}); continuing with video only");
                        None
                    }
                }
            } else {
                None
            },
        };

        let mailbox = Arc::new(FrameMailbox::<DecodedFrame>::new());
        let decode_telemetry = Arc::new(DecodeTelemetry::default());
        let decoded_height = Arc::new(AtomicU32::new(0));
        let last_take_us = Arc::new(AtomicU64::new(0));
        let stop_decode = Arc::new(AtomicBool::new(false));
        // 16-slot pre-decode burst queue prevents giant 1440p IDRs (~18 ms VCN decode) or short Wi-Fi
        // delivery bursts from overflowing and triggering false PLI/IDR stutter cascades (0 ms added
        // latency in steady state since burst-drain coalescing + FrameMailbox always present latest).
        let (video_tx, video_rx) = std_mpsc::sync_channel::<VideoAccessUnit>(16);
        let (video_buf_tx, video_buf_rx) = std_mpsc::sync_channel::<Vec<u8>>(16);
        let (vibration_tx, vibration_rx) = std_mpsc::channel();
        let (telemetry_tx, telemetry_rx) = std_mpsc::channel::<LiveSessionTelemetry>();
        let (status_tx, status_rx) = std_mpsc::channel::<BootStatusEvent>();
        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel::<InputCommand>();
        power_monitor.set_active_cmd_tx(Some(cmd_tx.clone()));

        // Spawn Thread 3: Video Decode Thread
        let dec_mailbox = Arc::clone(&mailbox);
        let dec_stats = Arc::clone(&decode_telemetry);
        let dec_height = Arc::clone(&decoded_height);
        let dec_last_take_us = Arc::clone(&last_take_us);
        let dec_flight = flight_handle.clone();
        let dec_stop = Arc::clone(&stop_decode);
        let decode_handle = thread::Builder::new()
            .name("xstream-video-dec".into())
            .spawn(move || {
                platform::promote_realtime_thread(ThreadRole::VideoDecode);
                let mut decoder = decoder;
                let mut prev_au_assembled: Option<Instant> = None;
                let mut prev_dec_done: Option<Instant> = None;
                let mut burst_queue: VecDeque<VideoAccessUnit> = VecDeque::with_capacity(16);
                while let Ok(first_au) = video_rx.recv() {
                    if dec_stop.load(Ordering::Relaxed) {
                        let _ = video_buf_tx.try_send(first_au.annex_b);
                        break;
                    }
                    burst_queue.push_back(first_au);
                    // Drain any back-to-back burst frames already sitting in `video_rx` (~20 ns when empty).
                    while let Ok(more) = video_rx.try_recv() {
                        burst_queue.push_back(more);
                    }

                    let mut latest_ready: Option<(DecodedFrame, usize, u64, u64, bool)> = None;
                    let mut coalesced_in_burst: usize = 0;

                    while !burst_queue.is_empty() && coalesced_in_burst < 12 {
                        // IDR Fast-Forward: if a newer IDR keyframe is already queued in this burst,
                        // discard every obsolete P-frame before it without wasting VCN decode time!
                        if burst_queue.len() > 1
                            && let Some(last_idr_pos) =
                                burst_queue.iter().rposition(|au| au.is_keyframe)
                        {
                            for _ in 0..last_idr_pos {
                                if let Some(skipped) = burst_queue.pop_front() {
                                    prev_au_assembled = Some(skipped.assembled_at);
                                    let _ = video_buf_tx.try_send(skipped.annex_b);
                                }
                            }
                        }

                        let Some(au) = burst_queue.pop_front() else {
                            break;
                        };
                        if dec_stop.load(Ordering::Relaxed) {
                            let _ = video_buf_tx.try_send(au.annex_b);
                            latest_ready = None;
                            break;
                        }
                        coalesced_in_burst += 1;

                        let au_bytes = au.payload_len;
                        let au_gap_us = prev_au_assembled.map(|p| {
                            au.assembled_at.saturating_duration_since(p).as_micros() as u64
                        });
                        prev_au_assembled = Some(au.assembled_at);
                        if let Some(gap) = au_gap_us {
                            dec_stats.last_au_gap_us.store(gap, Ordering::Relaxed);
                        }

                        let reasm_us = au
                            .assembled_at
                            .saturating_duration_since(au.first_packet_at)
                            .as_micros() as u64;
                        let dec_res = decoder.decode_access_unit(
                            &au.annex_b,
                            au.payload_len,
                            au.rtp_timestamp,
                            au.is_keyframe,
                            au.first_packet_at,
                            au.assembled_at,
                        );
                        // Return buffer to depacketizer pool immediately (libavcodec already finished reading it)
                        let _ = video_buf_tx.try_send(au.annex_b);
                        match dec_res {
                            Ok(Some(mut frame)) => {
                                frame.au_gap_us = au_gap_us.unwrap_or(0);
                                let dec_ms = frame.decode_us as f64 / 1000.0;
                                let reasm_ms = reasm_us as f64 / 1000.0;

                                dec_height.store(frame.height, Ordering::Relaxed);
                                dec_stats
                                    .last_decode_us
                                    .store(frame.decode_us, Ordering::Relaxed);
                                dec_stats.last_reasm_us.store(reasm_us, Ordering::Relaxed);
                                dec_stats.decoded_frames.fetch_add(1, Ordering::Relaxed);
                                if frame.vcn_was_busy() {
                                    dec_stats.vcn_busy_handoffs.fetch_add(1, Ordering::Relaxed);
                                }

                                if let Some(gap) = au_gap_us {
                                    let gap_ms = gap as f64 / 1000.0;
                                    if gap_ms > 28.0 || gap_ms < 5.0 {
                                        dec_flight.record_anomaly(FlightEvent::NetFrameTiming {
                                            t_ms: dec_flight.elapsed_ms(),
                                            au_gap_ms: gap_ms,
                                            reasm_ms,
                                            dec_ms,
                                            au_bytes,
                                            is_idr: au.is_keyframe,
                                        });
                                    }
                                }
                                if dec_ms > 9.0 {
                                    dec_flight.record_anomaly(FlightEvent::DecodeSlow {
                                        t_ms: dec_flight.elapsed_ms(),
                                        dec_ms,
                                        reasm_ms,
                                        au_bytes,
                                        is_idr: au.is_keyframe,
                                    });
                                }

                                // Keep only the newest decoded frame in the burst; any earlier
                                // intermediate P-frame drops here without waking Vulkan or
                                // pinning a swapchain slot!
                                latest_ready = Some((
                                    frame,
                                    au_bytes,
                                    reasm_us,
                                    au_gap_us.unwrap_or(0),
                                    au.is_keyframe,
                                ));
                            }
                            Ok(None) => {}
                            Err(e) => {
                                dec_stats.decode_errors.fetch_add(1, Ordering::Relaxed);
                                debug!("H.264 decode error (keyframe={}): {e}", au.is_keyframe);
                            }
                        }

                        // Catch any frame that arrived during this ~0.5 ms VCN decode before waking Vulkan.
                        while let Ok(more) = video_rx.try_recv() {
                            burst_queue.push_back(more);
                        }
                    }

                    if let Some((frame, au_bytes, reasm_us, au_gap_us, is_keyframe)) = latest_ready
                    {
                        let dec_done = Instant::now();
                        let dec_gap_ms = prev_dec_done
                            .map(|p| {
                                dec_done.saturating_duration_since(p).as_secs_f64() * 1000.0
                            })
                            .unwrap_or(0.0);
                        prev_dec_done = Some(dec_done);
                        let dec_ms = frame.decode_us as f64 / 1000.0;
                        let reasm_ms = reasm_us as f64 / 1000.0;
                        let au_gap_ms = au_gap_us as f64 / 1000.0;

                        let replaced = dec_mailbox.publish(frame);
                        if replaced {
                            let now_ms = dec_flight.elapsed_ms();
                            let last_take = dec_last_take_us.load(Ordering::Relaxed);
                            let last_take_age_ms = if last_take > 0 {
                                (now_ms * 1000).saturating_sub(last_take) as f64 / 1000.0
                            } else {
                                0.0
                            };
                            dec_flight.record_anomaly(FlightEvent::StaleDrop {
                                t_ms: now_ms,
                                drop_total: dec_mailbox.stats().dropped_stale,
                                dec_gap_ms,
                                au_gap_ms,
                                reasm_ms,
                                dec_ms,
                                last_take_age_ms,
                                au_bytes,
                                is_idr: is_keyframe,
                            });
                        }
                    }
                }
                while let Some(rem) = burst_queue.pop_front() {
                    let _ = video_buf_tx.try_send(rem.annex_b);
                }
                info!("Video decode thread exiting cleanly.");
            })?;

        // Spawn Thread 2: WebRTC / str0m Network Thread (returns Runtime on exit so wake can reuse it!)
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        let ended_wake = event_subsys.event_sender();
        #[cfg(any(target_os = "macos", target_os = "android"))]
        let ended_flag = {
            event_pump.session_ended.store(false, Ordering::Release);
            Arc::clone(&event_pump.session_ended)
        };
        #[cfg(target_os = "linux")]
        let evdev_wake = {
            let wake_mb = Arc::clone(&mailbox);
            LinuxEvdevWakeWatcher::start(move || {
                wake_mb.notify_wake();
            })
        };
        #[cfg(any(target_os = "macos", target_os = "android"))]
        {
            // Wake the FrameMailbox condvar immediately (<0.02 ms!) whenever native gamepad
            // receives a button/stick/trigger event.
            let gp_mailbox = Arc::clone(&mailbox);
            input_mgr.set_wake_callback(Some(move || {
                gp_mailbox.notify_wake();
            }));
        }
        let ended_mailbox = Arc::clone(&mailbox);
        let sinks = MediaSinks {
            video_tx: Some(video_tx),
            video_buf_rx: Some(video_buf_rx),
            decoded_height: Some(Arc::clone(&decoded_height)),
            audio_tx: audio_engine.as_ref().and_then(AudioEngine::packet_sender),
            vibration_tx: Some(vibration_tx),
            telemetry_tx: Some(telemetry_tx),
            status_tx: Some(status_tx),
            end_kind: Some(Arc::clone(&end_kind)),
            on_session_ended: Some(Box::new(move || {
                #[cfg(not(any(target_os = "macos", target_os = "android")))]
                let _ = ended_wake.push_custom_event(SessionEndedWake);
                #[cfg(any(target_os = "macos", target_os = "android"))]
                {
                    ended_flag.store(true, Ordering::Release);
                    wake_native_window();
                }
                ended_mailbox.notify_wake();
            })),
        };
        let rt_for_session = current_rt
            .take()
            .ok_or_else(|| anyhow!("Missing Tokio runtime for session"))?;
        let xhome_for_session = current_xhome.clone();
        let cfg_for_session = active_session_cfg.clone();

        let net_handle = thread::Builder::new()
            .name("xstream-webrtc".into())
            .spawn(move || {
                let res = rt_for_session.block_on(run_streaming_session(
                    xhome_for_session,
                    cfg_for_session,
                    cmd_rx,
                    sinks,
                ));
                (rt_for_session, res)
            })?;

        let mut hud_needs_redraw = hud_visible;
        let mut hud_upload_dirty = false;
        let mut hud_needs_present = false;
        let mut first_frame_presented = false;
        let mut first_frame_at: Option<Instant> = None;
        let mut stall_pli_sent = false;
        let mut last_video_frame_at = Instant::now();
        let mut last_hud_redraw = Instant::now() - Duration::from_secs(2);
        let mut last_power_watts: Option<f64> = None;
        let mut last_power_charging = false;
        #[cfg(target_os = "android")]
        let mut last_quest_power = crate::render::quest_xr::QuestPowerTelemetry::default();
        #[cfg(target_os = "android")]
        let mut last_seen_depth_gen: u64 = crate::render::quest_xr::depth_generation();
        let mut last_power_sample = Instant::now() - Duration::from_secs(10);
        let mut last_clock_check = Instant::now();
        let is_cloud_session = active_session_cfg.cloud_title_id.is_some();
        let mut quick_menu_open = false;
        let mut quick_menu_sel: usize = 0;
        let mut quick_menu_dirty = false;
        if let Some(ref mut pres) = sdl_presenter {
            pres.set_cursor_auto_hide(true);
        }

        let mut exit_reason: Option<SessionLoopExit> = None;
        let mut last_telemetry: Option<LiveSessionTelemetry> = None;
        let mut max_rtt_ms: Option<f64> = None;
        let mut last_gap_at: Option<Instant> = None;
        #[cfg(not(target_os = "android"))]
        let mut last_title_update = Instant::now() - Duration::from_secs(2);
        let mut presented_in_window: u64 = 0;
        let mut total_presented_ok: u64 = 0;
        let mut startup_drop_baseline: Option<u64> = None;
        let mut fps_window_start = Instant::now();
        let mut presented_fps: f64 = 0.0;
        struct PacedFrameSlot {
            frame: DecodedFrame,
            deadline: Instant,
            taken_at: Instant,
            wake_us: u64,
        }
        let mut last_wake_us: u64 = 0;
        let mut last_pace_us: u64 = 0;
        let mut last_client_cpu_us: u64 = 0;
        let mut last_present_us: u64 = 0;
        let mut last_fence_us: u64 = 0;
        let mut last_acquire_us: u64 = 0;
        let mut last_submit_us: u64 = 0;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut last_present_call_us: u64 = 0;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut last_img_idx: u32 = 0;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut last_vcn_gpu_sync_ok = false;
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut last_fresher_swap = false;
        let mut last_present_done_at: Option<Instant> = None;
        let mut prev_presented_rtp_ts: Option<u32> = None;
        let mut last_vid_dims: (u32, u32) = (0, 0);
        let mut mailbox_wake_gen: u64 = 0;
        let mut frame_pacer = AdaptiveFramePacer::new(smooth_pacing_enabled);
        let mut pending_paced_frame: Option<PacedFrameSlot> = None;

        // Running counters for 1 Hz flight-recorder deltas
        let mut prev_log_drops: u64 = 0;
        let mut prev_log_gaps: u64 = 0;
        let mut prev_log_pli: u64 = 0;
        let mut prev_log_und: u64 = 0;
        let mut prev_log_plc: u64 = 0;
        let mut prev_log_trim: u64 = 0;
        let mut prev_log_ice = String::new();
        let mut logged_sock_buf = false;
        let adpf_render = platform::FramePacingHintSession::start_for_current_thread(
            Duration::from_nanos(16_666_667),
        );
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        let mut last_mouse_activity = Instant::now();
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        let mut cursor_hidden = false;
        suspend_clock.reset();

        while exit_reason.is_none() {
            // Sleep cleanly in OS futex (`FrameMailbox` Condvar) until a decoded frame arrives
            // (~0.02 ms wake!) or a gamepad interrupt wakes us (<0.05 ms via Linux evdev watcher /
            // macOS GCController / Android Input). Raise idle cap to 25 ms on Linux when evdev
            // interrupt-wake is active (50 ms on Android) so CPU cores stay in deep C6 sleep.
            let mut wait_cap = if cfg!(target_os = "android") {
                Duration::from_millis(50)
            } else if first_frame_presented {
                #[cfg(target_os = "linux")]
                let linux_evdev_active = !quick_menu_open
                    && evdev_wake
                        .as_ref()
                        .is_some_and(LinuxEvdevWakeWatcher::has_active_devices);
                #[cfg(not(target_os = "linux"))]
                let linux_evdev_active = false;
                if linux_evdev_active {
                    Duration::from_millis(25)
                } else {
                    Duration::from_millis(4)
                }
            } else {
                Duration::from_millis(16)
            };
            if let Some(ref slot) = pending_paced_frame {
                let rem = slot.deadline.saturating_duration_since(Instant::now());
                wait_cap = wait_cap.min(rem);
            }
            if !wait_cap.is_zero() {
                mailbox.wait_for_frame_or_wake(wait_cap, &mut mailbox_wake_gen);
            }

            let iter_start = Instant::now();
            #[cfg(not(any(target_os = "macos", target_os = "android")))]
            {
                // Coalesce all simultaneous controller axis/button events within one SDL poll batch
                // into a single 38-byte binary Xbox packet (cuts half-duplex Wi-Fi TX packets by ~65%!).
                let mut latest_changed_frame: Option<GamepadInputFrame> = None;
                let mut qm_nav = MenuNav::default();
                for ev in event_pump.poll_iter() {
                    if matches!(
                        ev,
                        Event::MouseMotion { .. }
                            | Event::MouseButtonDown { .. }
                            | Event::MouseWheel { .. }
                    ) {
                        last_mouse_activity = Instant::now();
                        if cursor_hidden {
                            sdl.mouse().show_cursor(true);
                            cursor_hidden = false;
                        }
                    } else if matches!(
                        ev,
                        Event::Window {
                            win_event: sdl2::event::WindowEvent::FocusLost
                                | sdl2::event::WindowEvent::Leave,
                            ..
                        }
                    ) && cursor_hidden
                    {
                        sdl.mouse().show_cursor(true);
                        cursor_hidden = false;
                    }
                    update_window_focus_from_event(&ev, &mut focus_guards);
                    if quick_menu_open {
                        input_mgr.handle_hotplug_event(&ev);
                        match ev {
                            Event::Quit { .. }
                            | Event::Window {
                                win_event: sdl2::event::WindowEvent::Close,
                                ..
                            } => {
                                exit_reason = Some(SessionLoopExit::UserQuit);
                            }
                            Event::KeyDown {
                                keycode: Some(Keycode::Q),
                                keymod,
                                repeat: false,
                                ..
                            } if keymod.intersects(
                                sdl2::keyboard::Mod::LCTRLMOD
                                    | sdl2::keyboard::Mod::RCTRLMOD
                                    | sdl2::keyboard::Mod::LGUIMOD
                                    | sdl2::keyboard::Mod::RGUIMOD,
                            ) =>
                            {
                                exit_reason = Some(SessionLoopExit::UserQuit);
                            }
                            Event::KeyDown {
                                keycode: Some(Keycode::Up | Keycode::W),
                                ..
                            } => qm_nav.up = true,
                            Event::KeyDown {
                                keycode: Some(Keycode::Down | Keycode::S),
                                ..
                            } => qm_nav.down = true,
                            Event::KeyDown {
                                keycode: Some(Keycode::Return | Keycode::Space),
                                repeat: false,
                                ..
                            } => qm_nav.confirm = true,
                            Event::KeyDown {
                                keycode: Some(Keycode::Escape | Keycode::F1),
                                repeat: false,
                                ..
                            } => qm_nav.back = true,
                            Event::Window {
                                win_event:
                                    sdl2::event::WindowEvent::Resized(_, _)
                                    | sdl2::event::WindowEvent::SizeChanged(_, _),
                                ..
                            } => {
                                #[cfg(target_os = "linux")]
                                if let Some(vk) = vulkan_presenter.as_mut() {
                                    vk.on_resize();
                                }
                            }
                            Event::User { .. } => {
                                if ev.is_user_event()
                                    && ev.as_user_event_type::<SessionEndedWake>().is_some()
                                    && exit_reason.is_none()
                                {
                                    exit_reason = Some(SessionLoopExit::SessionEnded);
                                }
                            }
                            Event::ControllerButtonDown { .. }
                            | Event::ControllerButtonUp { .. }
                            | Event::ControllerAxisMotion { .. } => {
                                let _ = input_mgr.handle_sdl_event(&ev);
                            }
                            _ => {}
                        }
                        continue;
                    }
                    process_event(
                        &ev,
                        &mut exit_reason,
                        !first_frame_presented,
                        is_cloud_session && boot_ctx.has_xcloud(),
                        &mut hud_visible,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &mut quick_menu_open,
                        &mut quick_menu_sel,
                        &mut quick_menu_dirty,
                        &mut input_mgr,
                        &mut latest_changed_frame,
                        &cmd_tx,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                    );
                }
                if !quick_menu_open {
                    if input_mgr.tick_chord_timer() == AppAction::OpenQuickMenu {
                        quick_menu_open = true;
                        quick_menu_sel = 0;
                        quick_menu_dirty = true;
                        input_mgr.reset_menu_nav();
                        let _ = cmd_tx.send(InputCommand::SetGamepadState(GamepadInputFrame::neutral(0)));
                    }
                } else {
                    let pad_nav = input_mgr.poll_menu_nav_edges();
                    qm_nav.up |= pad_nav.up;
                    qm_nav.down |= pad_nav.down;
                    qm_nav.confirm |= pad_nav.confirm;
                    qm_nav.back |= pad_nav.back;
                    handle_quick_menu_nav(
                        qm_nav,
                        is_cloud_session,
                        boot_ctx.has_xbox(),
                        boot_ctx.has_xcloud(),
                        &mut quick_menu_open,
                        &mut quick_menu_sel,
                        &mut quick_menu_dirty,
                        &mut hud_visible,
                        &mut smooth_pacing_enabled,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &mut exit_reason,
                    );
                    if frame_pacer.is_enabled() != smooth_pacing_enabled {
                        frame_pacer.set_enabled(smooth_pacing_enabled);
                        if !smooth_pacing_enabled
                            && let Some(ref mut slot) = pending_paced_frame
                        {
                            slot.deadline = Instant::now();
                        }
                    }
                }
                if !cursor_hidden && last_mouse_activity.elapsed() >= Duration::from_millis(2500) {
                    sdl.mouse().show_cursor(false);
                    cursor_hidden = true;
                }
                if !quick_menu_open
                    && let Some(frame) = latest_changed_frame
                {
                    let _ = cmd_tx.send(InputCommand::SetGamepadState(frame));
                }
            }
            #[cfg(any(target_os = "macos", target_os = "android"))]
            {
                if event_pump.session_ended.swap(false, Ordering::Acquire)
                    && exit_reason.is_none()
                {
                    exit_reason = Some(SessionLoopExit::SessionEnded);
                }

                let mut latest_changed_frame: Option<GamepadInputFrame> = None;
                let mut qm_nav = MenuNav::default();
                if let Some(DesktopPresenter::Native(ref mut native)) = sdl_presenter {
                    native.poll_events(&mut event_pump.scratch);
                }
                for ev in event_pump.scratch.iter() {
                    update_macos_focus_from_event(ev, &mut focus_guards);
                    if quick_menu_open {
                        let cmd_or_ctrl = (ev.mods & (KEYMOD_CTRL | KEYMOD_CMD)) != 0;
                        if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                            || (ev.kind == WIN_EVENT_KEY_DOWN
                                && cmd_or_ctrl
                                && ev.key == native_keys::KEY_Q)
                        {
                            exit_reason = Some(SessionLoopExit::UserQuit);
                        } else if ev.kind == WIN_EVENT_KEY_DOWN {
                            match ev.key {
                                KEY_UP | KEY_W => qm_nav.up = true,
                                KEY_DOWN | KEY_S => qm_nav.down = true,
                                KEY_RETURN | KEY_SPACE if ev.repeat == 0 => qm_nav.confirm = true,
                                KEY_ESCAPE | KEY_F1 if ev.repeat == 0 => qm_nav.back = true,
                                _ => {}
                            }
                        }
                        continue;
                    }
                    if !first_frame_presented
                        && ev.kind == WIN_EVENT_KEY_DOWN
                        && ev.key == KEY_ESCAPE
                    {
                        exit_reason = Some(if is_cloud_session && boot_ctx.has_xcloud() {
                            SessionLoopExit::ReturnToCloudUi
                        } else {
                            SessionLoopExit::UserQuit
                        });
                        continue;
                    }
                    let (action, changed) = input_mgr.handle_window_event(ev);
                    if let Some(frame) = changed {
                        latest_changed_frame = Some(frame);
                    }
                    let was_open = quick_menu_open;
                    apply_app_action(
                        action,
                        &mut exit_reason,
                        &mut hud_visible,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &mut quick_menu_open,
                        &mut quick_menu_sel,
                        &mut quick_menu_dirty,
                        &cmd_tx,
                        &mut sdl_presenter,
                    );
                    if !was_open && quick_menu_open {
                        input_mgr.reset_menu_nav();
                        latest_changed_frame = Some(GamepadInputFrame::neutral(0));
                    }
                }

                if quick_menu_open {
                    let pad_nav = input_mgr.poll_menu_nav_edges();
                    qm_nav.up |= pad_nav.up;
                    qm_nav.down |= pad_nav.down;
                    qm_nav.confirm |= pad_nav.confirm;
                    qm_nav.back |= pad_nav.back;
                    handle_quick_menu_nav(
                        qm_nav,
                        is_cloud_session,
                        boot_ctx.has_xbox(),
                        boot_ctx.has_xcloud(),
                        &mut quick_menu_open,
                        &mut quick_menu_sel,
                        &mut quick_menu_dirty,
                        &mut hud_visible,
                        &mut smooth_pacing_enabled,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &mut exit_reason,
                    );
                    if frame_pacer.is_enabled() != smooth_pacing_enabled {
                        frame_pacer.set_enabled(smooth_pacing_enabled);
                        if !smooth_pacing_enabled
                            && let Some(ref mut slot) = pending_paced_frame
                        {
                            slot.deadline = Instant::now();
                        }
                    }
                } else {
                    let (gp_action, gp_frame, gp_b_edge) = input_mgr.poll_gamepad();
                    if !first_frame_presented && gp_b_edge {
                        exit_reason = Some(if is_cloud_session && boot_ctx.has_xcloud() {
                            SessionLoopExit::ReturnToCloudUi
                        } else {
                            SessionLoopExit::UserQuit
                        });
                    } else {
                        if let Some(frame) = gp_frame {
                            latest_changed_frame = Some(frame);
                        }
                        let was_open = quick_menu_open;
                        apply_app_action(
                            gp_action,
                            &mut exit_reason,
                            &mut hud_visible,
                            &mut hud_needs_redraw,
                            &mut hud_needs_present,
                            &mut quick_menu_open,
                            &mut quick_menu_sel,
                            &mut quick_menu_dirty,
                            &cmd_tx,
                            &mut sdl_presenter,
                        );
                        if !was_open && quick_menu_open {
                            input_mgr.reset_menu_nav();
                            latest_changed_frame = Some(GamepadInputFrame::neutral(0));
                        }
                    }

                    if let Some(frame) = latest_changed_frame {
                        let _ = cmd_tx.send(InputCommand::SetGamepadState(frame));
                    }
                }
            }
            for msg in input_mgr.drain_log_events() {
                flight_handle.record(FlightEvent::SessionNote {
                    t_ms: flight_handle.elapsed_ms(),
                    tag: "CTRL",
                    msg,
                });
            }

            // Mid-stream media stall watchdog: if Xbox stops sending video completely mid-session
            // (e.g. xHome stale-session cleanup race), nudge with a PLI at 3s and auto-reconnect
            // cleanly via BIOS at 8s instead of sitting frozen for 24s until ICE timeout!
            if first_frame_presented && exit_reason.is_none() {
                let since_video = last_video_frame_at.elapsed();
                if !stall_pli_sent && since_video >= Duration::from_secs(3) {
                    stall_pli_sent = true;
                    let _ = cmd_tx.send(InputCommand::RequestKeyframe);
                    flight_handle.record(FlightEvent::SessionNote {
                        t_ms: flight_handle.elapsed_ms(),
                        tag: "STALL",
                        msg: format!(
                            "no video for {:.1}s -> requesting keyframe (PLI)",
                            since_video.as_secs_f64()
                        ),
                    });
                } else if since_video >= Duration::from_secs(8) {
                    warn!(
                        "[STREAM] No video received for {:.1}s — auto-reconnecting...",
                        since_video.as_secs_f64()
                    );
                    flight_handle.record(FlightEvent::SessionNote {
                        t_ms: flight_handle.elapsed_ms(),
                        tag: "STALL",
                        msg: format!(
                            "no video for {:.1}s -> triggering clean reconnect",
                            since_video.as_secs_f64()
                        ),
                    });
                    exit_reason = Some(SessionLoopExit::StreamStalled);
                }
            }

            // Check OS suspend/resume notifications (systemd-logind PrepareForSleep)
            if let Some(pev) = power_monitor.try_recv() {
                match pev {
                    PowerEvent::GoingToSleep(ack) => {
                        exit_reason = Some(SessionLoopExit::GoingToSleep(ack));
                    }
                    PowerEvent::WokeUp => {
                        exit_reason = Some(SessionLoopExit::WokeFromSleep);
                    }
                }
            }
            // Fallback: CLOCK_BOOTTIME - CLOCK_MONOTONIC jump >= 2s catches wake even without D-Bus
            if last_clock_check.elapsed() >= Duration::from_secs(1) {
                last_clock_check = Instant::now();
                if let Some(slept_ms) = suspend_clock.check_sleep_jump_ms(2_000) {
                    info!(
                        "[POWER] Detected OS suspend/wake clock jump ({:.1}s) — reconnecting...",
                        slept_ms as f64 / 1000.0
                    );
                    if !matches!(exit_reason, Some(SessionLoopExit::UserQuit)) {
                        exit_reason = Some(SessionLoopExit::WokeFromSleep);
                    }
                }
            } else if matches!(exit_reason, Some(SessionLoopExit::SessionEnded))
                && suspend_clock.check_sleep_jump_ms(2_000).is_some()
            {
                exit_reason = Some(SessionLoopExit::WokeFromSleep);
            }

            if exit_reason.is_some() {
                break;
            }
            let ev_ms = iter_start.elapsed().as_secs_f64() * 1000.0;

        // Coalesce queued Xbox rumble bursts (e.g. after a Wi-Fi stall) so we only issue one
        // HID ioctl with the freshest motor state instead of replaying stale queued pulses.
        let mut latest_vib = None;
        while let Ok(vib) = vibration_rx.try_recv() {
            latest_vib = Some(vib);
        }
        let did_rumble = latest_vib.is_some();
        if let Some(vib) = latest_vib {
            input_mgr.apply_vibration(vib);
        }

        // Drain 1 Hz network telemetry snapshots & record into session diagnostics
        let mut did_power = false;
        while let Ok(tel) = telemetry_rx.try_recv() {
            if !logged_sock_buf && !tel.socket_buf_info.is_empty() {
                logged_sock_buf = true;
                flight_handle.record(FlightEvent::SocketBufInfo {
                    t_ms: flight_handle.elapsed_ms(),
                    info: tel.socket_buf_info.clone(),
                });
            }
            if tel.is_direct_lan
                && let Some(IpAddr::V4(ip)) = tel.remote_ip
            {
                last_xbox_ip = Some(ip);
            }
            if tel.ice_route != prev_log_ice {
                prev_log_ice = tel.ice_route.clone();
                flight_handle.record(FlightEvent::IceRouteChanged {
                    t_ms: flight_handle.elapsed_ms(),
                    route: tel.ice_route.clone(),
                });
            }
            diagnostics.ice_route = tel.ice_route.clone();
            diagnostics.is_direct_lan = tel.is_direct_lan;
            diagnostics.is_relay = tel.is_relay;
            diagnostics.total_rtp_gaps = tel.gaps_total;
            diagnostics.total_pli_requests = tel.pli_count;
            if tel.gaps_window > 0 {
                last_gap_at = Some(Instant::now());
            }
            if let Some(rtt) = tel.rtt_ms {
                SessionDiagnostics::push_sample(&mut diagnostics.rtt_ms, rtt);
                max_rtt_ms = Some(max_rtt_ms.map_or(rtt, |prev| prev.max(rtt)));
            }
            SessionDiagnostics::push_sample(&mut diagnostics.jitter_ms, tel.jitter_ms);
            SessionDiagnostics::push_sample(&mut diagnostics.bitrate_mbps, tel.bitrate_mbps);
            SessionDiagnostics::push_sample(&mut diagnostics.rx_fps, tel.rx_fps);
            if let Some(ref audio) = audio_engine
                && (tel.is_direct_lan || tel.is_relay || tel.rtt_ms.is_some())
            {
                audio.update_network_profile(
                    tel.is_direct_lan,
                    tel.is_relay,
                    tel.rtt_ms,
                    tel.jitter_ms,
                );
            }
            if presented_fps > 0.0 {
                SessionDiagnostics::push_sample(&mut diagnostics.presented_fps, presented_fps);
            }
            // Sample sysfs battery wattage at 1 Hz when HUD is visible, or every 5s when hidden
            // so synchronous /sys/class/power_supply reads stay off the hot input/render loop.
            let power_interval = if hud_visible {
                Duration::from_secs(1)
            } else {
                Duration::from_secs(5)
            };
            if last_power_sample.elapsed() >= power_interval {
                did_power = true;
                last_power_sample = Instant::now();
                #[cfg(target_os = "android")]
                if hud_visible || quick_menu_open {
                    last_quest_power = crate::render::quest_xr::read_quest_power_telemetry();
                    if last_quest_power.charging {
                        last_power_watts = None;
                        last_power_charging = true;
                    } else if let Some(w) = last_quest_power.watts {
                        last_power_watts = Some(w);
                        last_power_charging = false;
                        SessionDiagnostics::push_sample(&mut diagnostics.power_watts, w);
                    } else {
                        last_power_watts = None;
                        last_power_charging = false;
                    }
                }
                #[cfg(not(target_os = "android"))]
                match read_system_power_status() {
                    SystemPowerReading::Discharging(w) => {
                        last_power_watts = Some(w);
                        last_power_charging = false;
                        SessionDiagnostics::push_sample(&mut diagnostics.power_watts, w);
                    }
                    SystemPowerReading::Charging => {
                        last_power_watts = None;
                        last_power_charging = true;
                    }
                    SystemPowerReading::Unknown => {
                        last_power_watts = None;
                        last_power_charging = false;
                    }
                }
            }

            // Emit compact 1 Hz flight-recorder telemetry line (lock-free, never blocks)
            let mb = mailbox.stats();
            let aud = audio_engine
                .as_ref()
                .map(AudioEngine::telemetry)
                .unwrap_or_default();
            let ice_tag = if tel.ice_route.starts_with("NEGOTIATING") {
                "NEGOTIATING"
            } else if tel.is_direct_lan {
                "DIRECT-LAN"
            } else if tel.is_relay {
                "TURN-RELAY"
            } else {
                "DIRECT-WAN"
            };
            let drop_delta = mb.dropped_stale.saturating_sub(prev_log_drops);
            let gap_delta = tel.gaps_total.saturating_sub(prev_log_gaps);
            let pli_delta = tel.pli_count.saturating_sub(prev_log_pli);
            let und_delta = aud.underruns.saturating_sub(prev_log_und);
            let plc_delta = aud.plc_frames.saturating_sub(prev_log_plc);
            let trim_delta = aud.drift_trims.saturating_sub(prev_log_trim);

            flight_handle.record(FlightEvent::OneHz {
                t_ms: flight_handle.elapsed_ms(),
                rtt_ms: tel.rtt_ms,
                jit_ms: tel.jitter_ms,
                rx_fps: tel.rx_fps,
                pres_fps: presented_fps,
                mbps: tel.bitrate_mbps,
                reasm_ms: decode_telemetry.last_reasm_us.load(Ordering::Relaxed) as f64 / 1000.0,
                dec_ms: decode_telemetry.last_decode_us.load(Ordering::Relaxed) as f64 / 1000.0,
                wake_ms: last_wake_us as f64 / 1000.0,
                pace_ms: last_pace_us as f64 / 1000.0,
                pres_ms: last_present_us as f64 / 1000.0,
                client_cpu_ms: last_client_cpu_us as f64 / 1000.0,
                fence_ms: last_fence_us as f64 / 1000.0,
                acq_ms: last_acquire_us as f64 / 1000.0,
                sub_ms: last_submit_us as f64 / 1000.0,
                drop_delta,
                drop_total: mb.dropped_stale,
                gap_delta,
                gap_total: tel.gaps_total,
                pli_delta,
                pli_total: tel.pli_count,
                und_delta,
                und_total: aud.underruns,
                plc_delta,
                plc_total: aud.plc_frames,
                trim_delta,
                trim_total: aud.drift_trims,
                aud_q_ms: aud.queued_ms,
                aud_prime_ms: aud.prime_ms,
                aud_max_ms: aud.max_queued_ms,
                power_w: last_power_watts,
                charging: last_power_charging,
                ice_tag,
            });

            // In `--log` mode on Direct-LAN, auto-run a detached background forensic probe
            // (router gateway ping + Xbox UDP 5050 + kernel RcvbufErrors + live `iw` stats)
            // whenever a lag meltdown begins (rate-limited to once every 30s).
            if flight_handle.is_enabled()
                && tel.is_direct_lan
                && (tel.rtt_ms.is_some_and(|r| r >= 40.0) || gap_delta >= 20 || und_delta >= 5)
                && let Some(std::net::IpAddr::V4(xbox_ip)) = tel.remote_ip
            {
                let reason = format!(
                    "rtt={:.1}ms gap=+{gap_delta} und=+{und_delta}",
                    tel.rtt_ms.unwrap_or(0.0)
                );
                flight_handle.maybe_trigger_spike_probe(xbox_ip, reason);
            }

            prev_log_drops = mb.dropped_stale;
            prev_log_gaps = tel.gaps_total;
            prev_log_pli = tel.pli_count;
            prev_log_und = aud.underruns;
            prev_log_plc = aud.plc_frames;
            prev_log_trim = aud.drift_trims;

            last_telemetry = Some(tel);
        }

        // Redraw Quick Stream Menu (takes priority over Telemetry HUD) or HUD bitmap at 2 Hz
        let t_hud = Instant::now();
        if quick_menu_open {
            if quick_menu_dirty {
                let items = build_quick_menu_items(
                    is_cloud_session,
                    hud_visible,
                    smooth_pacing_enabled,
                    boot_ctx.has_xbox(),
                    boot_ctx.has_xcloud(),
                );
                let labels: Vec<&str> = items.iter().map(|(l, _)| l.as_str()).collect();
                let header = format!("XSTREAM MENU // {}", active_session_cfg.console_name);
                hud_canvas.render_quick_menu(&header, &labels, quick_menu_sel);
                quick_menu_dirty = false;
                hud_upload_dirty = true;
                hud_needs_present = true;
            }
        } else if hud_visible
            && (hud_needs_redraw || last_hud_redraw.elapsed() >= Duration::from_millis(500))
        {
            let mb = mailbox.stats();
            let audio_tel = audio_engine
                .as_ref()
                .map(AudioEngine::telemetry)
                .unwrap_or_default();
            let snap = HudSnapshot {
                console_name: active_session_cfg.console_name.clone(),
                ice_route: last_telemetry
                    .as_ref()
                    .map_or_else(|| "NEGOTIATING...".into(), |t| t.ice_route.clone()),
                is_direct_lan: last_telemetry.as_ref().is_some_and(|t| t.is_direct_lan),
                is_relay: last_telemetry.as_ref().is_some_and(|t| t.is_relay),
                rtt_ms: last_telemetry.as_ref().and_then(|t| t.rtt_ms),
                rtt_max_ms: max_rtt_ms,
                jitter_ms: last_telemetry.as_ref().map_or(0.0, |t| t.jitter_ms),
                gaps_total: last_telemetry.as_ref().map_or(0, |t| t.gaps_total),
                recent_gaps: last_gap_at.is_some_and(|t| t.elapsed() < Duration::from_secs(5)),
                pli_count: last_telemetry.as_ref().map_or(0, |t| t.pli_count),
                video_width: last_vid_dims.0,
                video_height: last_vid_dims.1,
                rx_fps: last_telemetry.as_ref().map_or(0.0, |t| t.rx_fps),
                presented_fps,
                bitrate_mbps: last_telemetry.as_ref().map_or(0.0, |t| t.bitrate_mbps),
                decode_backend: decode_backend.label().to_string(),
                is_hw_decode: decode_backend.is_hardware(),
                render_backend: presenter_label.clone(),
                reasm_ms: decode_telemetry.last_reasm_us.load(Ordering::Relaxed) as f64 / 1000.0,
                decode_ms: decode_telemetry.last_decode_us.load(Ordering::Relaxed) as f64 / 1000.0,
                present_ms: last_present_us as f64 / 1000.0,
                stale_dropped: startup_drop_baseline
                    .map_or(0, |base| mb.dropped_stale.saturating_sub(base)),
                audio_backend: audio_label.to_string(),
                audio_underruns: audio_tel.underruns,
                audio_plc: audio_tel.plc_frames,
                audio_trims: audio_tel.drift_trims,
                power_watts: last_power_watts,
                power_charging: last_power_charging,
                #[cfg(target_os = "android")]
                quest_status: Some(crate::render::quest_xr::format_quest_hud_line(
                    last_quest_power,
                )),
                #[cfg(not(target_os = "android"))]
                quest_status: None,
            };
            hud_canvas.render(&snap);
            hud_needs_redraw = false;
            hud_upload_dirty = true;
            // Only submit an out-of-band HUD-only present if video has actually stalled (>200 ms);
            // during normal 60 fps streaming the very next video frame uploads the updated HUD in
            // the same single vkQueuePresentKHR (keeps frametime dead-flat at 60 fps instead of 62!).
            if last_video_frame_at.elapsed() >= Duration::from_millis(200) {
                hud_needs_present = true;
            }
            last_hud_redraw = Instant::now();
        }
        let hud_ms = t_hud.elapsed().as_secs_f64() * 1000.0;

        // While waiting for the very first decoded H.264 frame, drain live WebRTC milestones and
        // animate the retro BIOS boot console (~10 Hz) so startup is never a blank black screen.
        if !first_frame_presented {
            while let Ok(sev) = status_rx.try_recv() {
                if let BootStatusEvent::Step { ref done, .. } = sev {
                    flight_handle.record(FlightEvent::SessionNote {
                        t_ms: flight_handle.elapsed_ms(),
                        tag: "BOOT",
                        msg: done.clone(),
                    });
                }
                boot_console.apply_event(sev);
            }
        }

        #[cfg(target_os = "android")]
        {
            let dgen = crate::render::quest_xr::depth_generation();
            if dgen != last_seen_depth_gen {
                last_seen_depth_gen = dgen;
                if first_frame_presented && last_video_frame_at.elapsed() >= Duration::from_millis(40) {
                    hud_needs_present = true;
                }
            }
        }

        // Present the newest decoded frame from the 1-slot Latest-Frame Mailbox (zero drift!).
        // Adaptive first-packet micro-pacing aligns early small enhancement-layer frames to Xbox's
        // big-frame pacing envelope (0.0 ms hold on big frames, uniform streams, IDRs & post-hitch).
        let mut had_frame = false;
        let mut pres_iter_ms = 0.0;
        if let Some(fresh) = mailbox.take_latest() {
            let taken_at = Instant::now();
            last_take_us.store(flight_handle.elapsed_us(), Ordering::Relaxed);
            let wake_us = taken_at
                .saturating_duration_since(fresh.decoded_at)
                .as_micros() as u64;
            let deadline = frame_pacer
                .plan_present_at(
                    fresh.first_packet_at,
                    fresh.assembled_at,
                    taken_at,
                    fresh.is_keyframe,
                )
                .unwrap_or(taken_at);
            pending_paced_frame = Some(PacedFrameSlot {
                frame: fresh,
                deadline,
                taken_at,
                wake_us,
            });
        }
        let ready_slot = match pending_paced_frame.as_ref() {
            Some(slot) if Instant::now() >= slot.deadline => pending_paced_frame.take(),
            _ => None,
        };
        if let Some(slot) = ready_slot {
            let present_start = Instant::now();
            let frame = slot.frame;
            let frame_wake_us = slot.wake_us;
            let frame_wake_ms = frame_wake_us as f64 / 1000.0;
            let frame_pace_us = present_start
                .saturating_duration_since(slot.taken_at)
                .as_micros() as u64;
            let frame_pace_ms = frame_pace_us as f64 / 1000.0;
            let frame_first_packet_at = frame.first_packet_at;
            let frame_assembled_at = frame.assembled_at;
            let frame_rtp_ts = frame.rtp_timestamp;
            let frame_is_idr = frame.is_keyframe;
            let frame_vcn_busy = frame.vcn_was_busy();
            let frame_au_bytes = frame.au_bytes.min(u32::MAX as usize) as u32;
            let frame_au_gap_us = if frame.au_gap_us > 0 {
                frame.au_gap_us
            } else {
                decode_telemetry.last_au_gap_us.load(Ordering::Relaxed)
            };
            let frame_dec_us = frame.decode_us;
            let frame_reasm_us = frame
                .assembled_at
                .saturating_duration_since(frame.first_packet_at)
                .as_micros() as u64;
            if !first_frame_presented {
                first_frame_presented = true;
                first_frame_at = Some(present_start);
                flight_handle.record(FlightEvent::SessionNote {
                    t_ms: flight_handle.elapsed_ms(),
                    tag: "STREAM",
                    msg: format!(
                        "first_frame_ready connect={:.2}s",
                        session_started_at.elapsed().as_secs_f64()
                    ),
                });
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    vk.release_ui_overlay();
                }
                if let Some(ref mut pres) = sdl_presenter {
                    pres.release_boot_texture(&mut sdl_tex_cache);
                }
            }
            if first_frame_at.is_some_and(|t| t.elapsed() >= Duration::from_secs(15)) {
                consecutive_auto_reconnects = 0;
            }
            stall_pli_sent = false;
            had_frame = true;
            last_video_frame_at = present_start;
            last_vid_dims = (frame.width, frame.height);
            diagnostics.video_dims = last_vid_dims;
            let frame_reasm_ms = frame
                .assembled_at
                .saturating_duration_since(frame.first_packet_at)
                .as_secs_f64()
                * 1000.0;
            let frame_dec_ms = frame.decode_us as f64 / 1000.0;
            let au_gap_us = decode_telemetry.last_au_gap_us.load(Ordering::Relaxed);
            if au_gap_us > 0 {
                SessionDiagnostics::push_sample(
                    &mut diagnostics.au_interval_ms,
                    au_gap_us as f64 / 1000.0,
                );
            }

            let overlay_visible = quick_menu_open || hud_visible;
            let hud_will_upload = overlay_visible && hud_upload_dirty;
            let hud_arg = if overlay_visible {
                Some((hud_canvas.rgba.as_slice(), hud_upload_dirty))
            } else {
                None
            };

            let pre_present_cpu_us = iter_start.elapsed().as_micros() as u64;
            let present_res: Result<bool> = {
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    let r = vk.present_frame_with_fresher(frame, hud_arg, || mailbox.take_latest());
                    if matches!(r, Ok(true)) {
                        let t: VulkanPresentTimings = vk.last_timings;
                        last_present_us = t.total_us;
                        last_fence_us = t.fence_us;
                        last_acquire_us = t.acquire_us;
                        last_submit_us = t.submit_us;
                        last_present_call_us = t.present_call_us;
                        last_img_idx = t.image_index;
                        last_vcn_gpu_sync_ok = t.vcn_gpu_sync_ok;
                        last_fresher_swap = t.swapped_fresher;
                        if vk.last_video_dims.0 > 0 {
                            last_vid_dims = vk.last_video_dims;
                            diagnostics.video_dims = last_vid_dims;
                        }
                    }
                    r
                } else if let Some(pres) = sdl_presenter.as_mut() {
                    match pres.present_frame(&mut sdl_tex_cache, frame, hud_arg) {
                        Ok((total_us, fence_us, acquire_us, submit_us)) => {
                            last_present_us = total_us;
                            last_fence_us = fence_us;
                            last_acquire_us = acquire_us;
                            last_submit_us = submit_us;
                            Ok(true)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(true)
                }

                #[cfg(target_os = "android")]
                if let Some(pres) = sdl_presenter.as_mut() {
                    match pres.present_frame_with_fresher(&mut sdl_tex_cache, frame, hud_arg, || {
                        mailbox.take_latest()
                    }) {
                        Ok((total_us, fence_us, acquire_us, submit_us)) => {
                            last_present_us = total_us;
                            last_fence_us = fence_us;
                            last_acquire_us = acquire_us;
                            last_submit_us = submit_us;
                            Ok(true)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(true)
                }

                #[cfg(not(any(target_os = "linux", target_os = "android")))]
                if let Some(pres) = sdl_presenter.as_mut() {
                    match pres.present_frame(&mut sdl_tex_cache, frame, hud_arg) {
                        Ok((total_us, fence_us, acquire_us, submit_us)) => {
                            last_present_us = total_us;
                            last_fence_us = fence_us;
                            last_acquire_us = acquire_us;
                            last_submit_us = submit_us;
                            Ok(true)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(true)
                }
            };
            pres_iter_ms = last_present_us as f64 / 1000.0;
            let frame_client_cpu_us = (frame_assembled_at.elapsed().as_micros() as u64)
                .saturating_sub(frame_pace_us);
            let frame_client_cpu_ms = frame_client_cpu_us as f64 / 1000.0;
            last_wake_us = frame_wake_us;
            last_pace_us = frame_pace_us;
            last_client_cpu_us = frame_client_cpu_us;

            match present_res {
                Ok(true) => {
                    let present_done_at = Instant::now();
                    frame_pacer.mark_presented(present_done_at);
                    let present_dt_us = last_present_done_at
                        .map(|prev| present_done_at.saturating_duration_since(prev).as_micros() as u64)
                        .unwrap_or(0);
                    last_present_done_at = Some(present_done_at);
                    let rtp_dt_ms = prev_presented_rtp_ts
                        .map(|prev| frame_rtp_ts.wrapping_sub(prev) as f32 / 90.0)
                        .unwrap_or(0.0);
                    prev_presented_rtp_ts = Some(frame_rtp_ts);
                    let frame_e2e_us = present_done_at
                        .saturating_duration_since(frame_first_packet_at)
                        .as_micros() as u64;

                    if overlay_visible && hud_upload_dirty {
                        hud_upload_dirty = false;
                    }
                    hud_needs_present = false;
                    // Report ONLY active non-blocking CPU work (excluding VSync fence/acquire sleep)
                    // so Android's ADPF Power HAL runs us on cool efficiency cores instead of turbo.
                    let active_cpu_us = pre_present_cpu_us.saturating_add(last_submit_us).max(200);
                    adpf_render.report_work(Duration::from_micros(active_cpu_us));
                    presented_in_window += 1;
                    total_presented_ok += 1;
                    // Snapshot startup drop baseline after the Gamescope launch animation settles
                    // (3rd presented frame) so HUD DROP reflects gameplay drops, not launch transition.
                    if total_presented_ok == 3 && startup_drop_baseline.is_none() {
                        startup_drop_baseline = Some(mailbox.stats().dropped_stale);
                    }
                    if present_dt_us > 0 {
                        SessionDiagnostics::push_sample(
                            &mut diagnostics.present_dt_ms,
                            present_dt_us as f64 / 1000.0,
                        );
                    }
                    SessionDiagnostics::push_sample(&mut diagnostics.reasm_ms, frame_reasm_ms);
                    SessionDiagnostics::push_sample(&mut diagnostics.decode_ms, frame_dec_ms);
                    SessionDiagnostics::push_sample(&mut diagnostics.wake_ms, frame_wake_ms);
                    SessionDiagnostics::push_sample(&mut diagnostics.pace_ms, frame_pace_ms);
                    SessionDiagnostics::push_sample(&mut diagnostics.present_ms, pres_iter_ms);
                    SessionDiagnostics::push_sample(
                        &mut diagnostics.client_cpu_ms,
                        frame_client_cpu_ms,
                    );
                    #[cfg(target_os = "linux")]
                    if vulkan_presenter.is_some() {
                        SessionDiagnostics::push_sample(
                            &mut diagnostics.fence_ms,
                            last_fence_us as f64 / 1000.0,
                        );
                        SessionDiagnostics::push_sample(
                            &mut diagnostics.acquire_ms,
                            last_acquire_us as f64 / 1000.0,
                        );
                        SessionDiagnostics::push_sample(
                            &mut diagnostics.submit_ms,
                            last_submit_us as f64 / 1000.0,
                        );
                        SessionDiagnostics::push_sample(
                            &mut diagnostics.present_call_ms,
                            last_present_call_us as f64 / 1000.0,
                        );
                    }
                    if flight_handle.is_enabled() {
                        flight_handle.record(FlightEvent::FrameTrace(FrameTraceSample {
                            frame_idx: total_presented_ok,
                            t_us: flight_handle.elapsed_us(),
                            rtp_ts: frame_rtp_ts,
                            rtp_dt_ms,
                            au_gap_us: frame_au_gap_us,
                            present_dt_us,
                            e2e_us: frame_e2e_us,
                            reasm_us: frame_reasm_us,
                            dec_us: frame_dec_us,
                            wake_us: frame_wake_us,
                            pace_us: frame_pace_us,
                            loop_ev_us: pre_present_cpu_us,
                            fence_us: last_fence_us,
                            acq_us: last_acquire_us,
                            submit_us: last_submit_us,
                            present_call_us: last_present_call_us,
                            present_total_us: last_present_us,
                            vcn_busy: frame_vcn_busy,
                            gpu_sync_ok: last_vcn_gpu_sync_ok,
                            fresher_swap: last_fresher_swap,
                            hud_upload: hud_will_upload,
                            is_idr: frame_is_idr,
                            img_idx: last_img_idx,
                            stale_drops: mailbox.stats().dropped_stale,
                            au_bytes: frame_au_bytes,
                        }));
                    }
                    if pres_iter_ms > 4.0 {
                        flight_handle.record_anomaly(FlightEvent::PresentSlow {
                            t_ms: flight_handle.elapsed_ms(),
                            total_ms: pres_iter_ms,
                            fence_ms: last_fence_us as f64 / 1000.0,
                            acq_ms: last_acquire_us as f64 / 1000.0,
                            sub_ms: last_submit_us as f64 / 1000.0,
                            hud_upload: hud_will_upload,
                        });
                    }
                }
                Ok(false) => {
                    // Transient acquire skip (TIMEOUT / OUT_OF_DATE): preserve hud_upload_dirty!
                }
                Err(e) => {
                    warn!("Frame present error: {e}");
                }
            }
        } else if !first_frame_presented {
            if boot_console.tick_and_render_if_needed(false) {
                present_boot_screen(
                    &boot_console,
                    #[cfg(target_os = "linux")]
                    &mut vulkan_presenter,
                    &mut sdl_presenter,
                    &mut sdl_tex_cache,
                );
            }
        } else if hud_needs_present {
            // Re-present the last cached video frame immediately when HUD or Quick Menu toggles
            let overlay_visible = quick_menu_open || hud_visible;
            let hud_arg = if overlay_visible {
                Some((hud_canvas.rgba.as_slice(), hud_upload_dirty))
            } else {
                None
            };
            let redraw_res: Result<bool> = {
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    vk.present_cached_hud(hud_arg)
                } else if let Some(pres) = sdl_presenter.as_mut() {
                    pres.present_cached_hud(&mut sdl_tex_cache, hud_arg).map(|()| true)
                } else {
                    Ok(true)
                }

                #[cfg(target_os = "android")]
                if let Some(pres) = sdl_presenter.as_mut() {
                    pres.present_cached_hud_with_fresher(&mut sdl_tex_cache, hud_arg, || {
                        mailbox.take_latest()
                    })
                    .map(|()| true)
                } else {
                    Ok(true)
                }

                #[cfg(not(any(target_os = "linux", target_os = "android")))]
                if let Some(pres) = sdl_presenter.as_mut() {
                    pres.present_cached_hud(&mut sdl_tex_cache, hud_arg).map(|()| true)
                } else {
                    Ok(true)
                }
            };
            match redraw_res {
                Ok(true) => {
                    if overlay_visible && hud_upload_dirty {
                        hud_upload_dirty = false;
                    }
                    hud_needs_present = false;
                }
                Ok(false) => {}
                Err(e) => {
                    debug!("Cached HUD redraw skipped: {e}");
                    hud_needs_present = false;
                }
            }
        }

        let iter_ms = iter_start.elapsed().as_secs_f64() * 1000.0;
        if iter_ms > 12.0 {
            flight_handle.record_anomaly(FlightEvent::MainLoopSlow {
                t_ms: flight_handle.elapsed_ms(),
                iter_ms,
                event_ms: ev_ms,
                present_ms: pres_iter_ms,
                hud_ms,
                had_frame,
                did_rumble,
                did_power,
            });
        }

        let fps_elapsed = fps_window_start.elapsed();
        if fps_elapsed >= Duration::from_secs(1) {
            presented_fps = presented_in_window as f64 / fps_elapsed.as_secs_f64();
            presented_in_window = 0;
            fps_window_start = Instant::now();
        }

        #[cfg(not(target_os = "android"))]
        if last_title_update.elapsed() >= Duration::from_secs(1) {
            last_title_update = Instant::now();
            let dec_ms = decode_telemetry.last_decode_us.load(Ordering::Relaxed) as f64 / 1000.0;
            let pres_ms = last_present_us as f64 / 1000.0;
            let title = if let Some(ref tel) = last_telemetry {
                let rtt = tel
                    .rtt_ms
                    .map(|ms| format!("{ms:.1}ms"))
                    .unwrap_or_else(|| "n/a".into());
                let dims = if last_vid_dims.0 > 0 {
                    format!("{}x{}", last_vid_dims.0, last_vid_dims.1)
                } else {
                    opts.session.resolution.label().to_string()
                };
                let ice_short = if tel.is_direct_lan {
                    "DIRECT-LAN"
                } else if tel.is_relay {
                    "RELAY(!)"
                } else {
                    tel.ice_route.as_str()
                };
                format!(
                    "XSTREAM | {} | {dims} {presented_fps:.1}fps {:.1}Mbps | RTT {rtt} | dec {dec_ms:.1}ms pres {pres_ms:.1}ms | {ice_short} | {}",
                    active_session_cfg.console_name,
                    tel.bitrate_mbps,
                    decode_backend.label()
                )
            } else {
                format!(
                    "XSTREAM | {} | Connecting... | {}",
                    active_session_cfg.console_name,
                    decode_backend.label()
                )
            };

            #[cfg(target_os = "linux")]
            if let Some(ref mut vk) = vulkan_presenter {
                vk.set_window_title(&title);
            }
            if let Some(ref mut pres) = sdl_presenter {
                pres.set_window_title(&title);
            }
        }
    } // end inner streaming loop — tear down workers cleanly for exit OR sleep/wake reconnect

        #[cfg(target_os = "linux")]
        drop(evdev_wake);
        input_mgr.stop_rumble();
        power_monitor.set_active_cmd_tx(None);

        let reason = exit_reason.unwrap_or(SessionLoopExit::UserQuit);
        let is_sleep_pause = matches!(reason, SessionLoopExit::GoingToSleep(_));
        if is_sleep_pause {
            // Do NOT touch Vulkan/Gamescope during GoingToSleep — Gamescope already hid our
            // surface for the sleep animation! PowerMonitor already fired PauseAndSleepDisconnect
            // directly (<0.1 ms), and sending it here too is an idempotent safeguard.
            let _ = cmd_tx.send(InputCommand::PauseAndSleepDisconnect);
        } else {
            let _ = cmd_tx.send(InputCommand::Quit);
            if matches!(
                reason,
                SessionLoopExit::WokeFromSleep | SessionLoopExit::StreamStalled
            ) {
                let (title_suffix, status_line) = if matches!(reason, SessionLoopExit::StreamStalled)
                {
                    (
                        "STREAM RECONNECT",
                        "Xbox video stream stalled — resetting session...",
                    )
                } else {
                    ("WAKE RECONNECT", "Steam Deck woke from sleep")
                };
                boot_console.reset(
                    format!(
                        "XSTREAM BIOS v{} // {title_suffix}",
                        env!("CARGO_PKG_VERSION")
                    ),
                    route_badge,
                );
                boot_console.push_line(BootLogLevel::Warn, status_line);
                boot_console.set_busy(Some("Cleaning up previous session...".into()));
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        &boot_console,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                        &mut sdl_tex_cache,
                    );
                }
            }
        }

        stop_decode.store(true, Ordering::Relaxed);
        let (returned_rt, net_res) = net_handle
            .join()
            .map_err(|_| anyhow!("WebRTC thread panicked"))?;
        current_rt = Some(returned_rt);
        let _ = decode_handle.join();
        // Release VA-API DMA-BUF VkImages & pinned AVFrames right away so ~150-250 MB of VRAM
        // and the old VADisplay aren't kept pinned across s2idle suspend or Wi-Fi reconnect!
        #[cfg(target_os = "linux")]
        if let Some(ref mut vk) = vulkan_presenter {
            vk.release_video_resources();
        }
        let webrtc_end_kind = SessionEndKind::from_u8(end_kind.load(Ordering::Acquire));

        let reason_label = match &reason {
            SessionLoopExit::UserQuit => "UserQuit",
            SessionLoopExit::ReturnToCloudUi => "ReturnToCloudUi",
            SessionLoopExit::SwitchToRemotePlay => "SwitchToRemotePlay",
            SessionLoopExit::SessionEnded => "SessionEnded",
            SessionLoopExit::StreamStalled => "StreamStalled",
            SessionLoopExit::GoingToSleep(_) => "GoingToSleep",
            SessionLoopExit::WokeFromSleep => "WokeFromSleep",
        };
        flight_handle.record(FlightEvent::SessionNote {
            t_ms: flight_handle.elapsed_ms(),
            tag: "EXIT",
            msg: format!(
                "loop={reason_label} webrtc={} first_frame={} net_err={}",
                webrtc_end_kind.label(),
                first_frame_presented,
                net_res.is_err()
            ),
        });

        // Accumulate session stats before closing audio/decoders
        let mb_stats = mailbox.stats();
        diagnostics.total_frames_decoded +=
            decode_telemetry.decoded_frames.load(Ordering::Relaxed);
        diagnostics.total_frames_presented += mb_stats.taken;
        diagnostics.total_stale_dropped += mb_stats.dropped_stale;
        diagnostics.total_decode_errors += decode_telemetry.decode_errors.load(Ordering::Relaxed);
        diagnostics.vcn_busy_handoffs +=
            decode_telemetry.vcn_busy_handoffs.load(Ordering::Relaxed);
        if let Some(ref audio) = audio_engine {
            let a = audio.telemetry();
            diagnostics.audio_packets += a.packets_decoded;
            diagnostics.audio_plc += a.plc_frames;
            diagnostics.audio_underruns += a.underruns;
            diagnostics.audio_drift_trims += a.drift_trims;
        }
        // Drop PipeWire / CoreAudio / SDL audio cleanly across sleep/quit so resume never glitches;
        // when returning to the Cloud UI or switching sessions, preserve the open engine so UI sounds
        // stay instant with zero device churn.
        if matches!(
            reason,
            SessionLoopExit::GoingToSleep(_)
                | SessionLoopExit::WokeFromSleep
                | SessionLoopExit::UserQuit
        ) {
            drop(audio_engine.take());
        } else if initial_audio_engine.is_none() {
            initial_audio_engine = audio_engine.take();
        } else {
            drop(audio_engine.take());
        }
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        if cursor_hidden {
            sdl.mouse().show_cursor(true);
        }
        #[cfg(any(target_os = "macos", target_os = "android"))]
        input_mgr.set_wake_callback(Some(wake_native_window));

        let mut reconnect_title = "WAKE RECONNECT";
        let mut reconnect_banner = "System resumed from sleep".to_string();
        let mut skip_dhcp_settle = false;

        match reason {
            SessionLoopExit::GoingToSleep(ack) => {
                focus_guards.set_focused(false);
                // Release systemd-logind sleep delay inhibitor IMMEDIATELY (no Vulkan calls while
                // Gamescope is hidden for sleep!) so Steam Deck enters s2idle cleanly right away.
                let _ = ack.send(());

                let should_reconnect = wait_for_wake(
                    &mut event_pump,
                    &power_monitor,
                    &mut input_mgr,
                    &mut suspend_clock,
                    #[cfg(target_os = "linux")]
                    &mut vulkan_presenter,
                    &mut sdl_presenter,
                );
                if !should_reconnect {
                    final_net_res = Ok(());
                    break 'session_outer;
                }
            }
            SessionLoopExit::WokeFromSleep => {}
            SessionLoopExit::StreamStalled => {
                if consecutive_auto_reconnects < 3 {
                    consecutive_auto_reconnects += 1;
                    reconnect_title = "STREAM RECONNECT";
                    reconnect_banner = format!(
                        "Xbox video stalled (attempt {consecutive_auto_reconnects}/3) — reconnecting..."
                    );
                    skip_dhcp_settle = true;
                } else {
                    boot_console.reset(
                        format!(
                            "XSTREAM BIOS v{} // STREAM LOST",
                            env!("CARGO_PKG_VERSION")
                        ),
                        route_badge,
                    );
                    boot_console.push_line(
                        BootLogLevel::Fail,
                        "Xbox stopped sending video repeatedly (3/3 retries).",
                    );
                    boot_console.set_busy(None);
                    boot_console.set_footer_left("[A / ENTER] RETRY  |  [B / ESC] EXIT");
                    if boot_console.tick_and_render_if_needed(true) {
                        present_boot_screen(
                            &boot_console,
                            #[cfg(target_os = "linux")]
                            &mut vulkan_presenter,
                            &mut sdl_presenter,
                            &mut sdl_tex_cache,
                        );
                    }
                    if !wait_retry_or_exit(
                        &mut event_pump,
                        &power_monitor,
                        &mut focus_guards,
                        &mut input_mgr,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                    ) {
                        final_net_res = Ok(());
                        break 'session_outer;
                    }
                    consecutive_auto_reconnects = 0;
                    reconnect_title = "STREAM RECONNECT";
                    reconnect_banner = "Manual retry requested...".into();
                    skip_dhcp_settle = true;
                }
            }
            SessionLoopExit::SessionEnded
                if first_frame_presented
                    && matches!(
                        webrtc_end_kind,
                        SessionEndKind::IceDisconnected | SessionEndKind::PeerClosed
                    ) =>
            {
                if consecutive_auto_reconnects < 3 {
                    consecutive_auto_reconnects += 1;
                    reconnect_title = "STREAM RECONNECT";
                    reconnect_banner = format!(
                        "Connection dropped ({}, attempt {consecutive_auto_reconnects}/3) — reconnecting...",
                        webrtc_end_kind.label()
                    );
                    skip_dhcp_settle = true;
                } else {
                    boot_console.reset(
                        format!(
                            "XSTREAM BIOS v{} // DISCONNECTED",
                            env!("CARGO_PKG_VERSION")
                        ),
                        route_badge,
                    );
                    boot_console.push_line(
                        BootLogLevel::Fail,
                        format!("Stream disconnected ({}).", webrtc_end_kind.label()),
                    );
                    boot_console.set_busy(None);
                    boot_console.set_footer_left("[A / ENTER] RETRY  |  [B / ESC] EXIT");
                    if boot_console.tick_and_render_if_needed(true) {
                        present_boot_screen(
                            &boot_console,
                            #[cfg(target_os = "linux")]
                            &mut vulkan_presenter,
                            &mut sdl_presenter,
                            &mut sdl_tex_cache,
                        );
                    }
                    if !wait_retry_or_exit(
                        &mut event_pump,
                        &power_monitor,
                        &mut focus_guards,
                        &mut input_mgr,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                    ) {
                        final_net_res = Ok(());
                        break 'session_outer;
                    }
                    consecutive_auto_reconnects = 0;
                    reconnect_title = "STREAM RECONNECT";
                    reconnect_banner = "Manual retry requested...".into();
                    skip_dhcp_settle = true;
                }
            }
            SessionLoopExit::SessionEnded
                if !is_cloud_session
                    && first_frame_presented
                    && webrtc_end_kind == SessionEndKind::ServerDisconnect =>
            {
                boot_console.reset(
                    format!(
                        "XSTREAM BIOS v{} // XBOX DISCONNECTED",
                        env!("CARGO_PKG_VERSION")
                    ),
                    route_badge,
                );
                boot_console.push_line(
                    BootLogLevel::Warn,
                    "Xbox ended the Remote Play session.",
                );
                boot_console.set_busy(None);
                boot_console.set_footer_left("[A / ENTER] RECONNECT  |  [B / ESC] EXIT");
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        &boot_console,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                        &mut sdl_tex_cache,
                    );
                }
                if !wait_retry_or_exit(
                    &mut event_pump,
                    &power_monitor,
                    &mut focus_guards,
                    &mut input_mgr,
                    #[cfg(target_os = "linux")]
                    &mut vulkan_presenter,
                    &mut sdl_presenter,
                ) {
                    final_net_res = Ok(());
                    break 'session_outer;
                }
                consecutive_auto_reconnects = 0;
                reconnect_title = "STREAM RECONNECT";
                reconnect_banner = "Reconnecting to Xbox...".into();
                skip_dhcp_settle = true;
            }
            SessionLoopExit::SessionEnded if !first_frame_presented && net_res.is_err() => {
                let err_msg = format!("{:#}", net_res.unwrap_err());
                boot_console.push_line(BootLogLevel::Fail, format!("Connect error: {err_msg}"));
                boot_console.set_busy(None);
                boot_console.set_footer_left(if is_cloud_session && boot_ctx.has_xcloud() {
                    "[A / ENTER] RETRY  |  [B / ESC] BACK TO CLOUD LIBRARY"
                } else {
                    "[A / ENTER] RETRY  |  [B / ESC] EXIT"
                });
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        &boot_console,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                        &mut sdl_tex_cache,
                    );
                }
                if wait_retry_or_exit(
                    &mut event_pump,
                    &power_monitor,
                    &mut focus_guards,
                    &mut input_mgr,
                    #[cfg(target_os = "linux")]
                    &mut vulkan_presenter,
                    &mut sdl_presenter,
                ) {
                    #[cfg(target_os = "linux")]
                    if let Some(ref mut vk) = vulkan_presenter {
                        vk.reset_for_new_stream();
                    }
                    boot_console.reset(
                        format!(
                            "XSTREAM BIOS v{} // RETRYING",
                            env!("CARGO_PKG_VERSION")
                        ),
                        route_badge,
                    );
                    boot_console.push_line(
                        BootLogLevel::Info,
                        format!("Retrying {}...", active_session_cfg.console_name),
                    );
                    continue 'session_outer;
                }
                if is_cloud_session && boot_ctx.has_xcloud() {
                    let rt_for_ui = current_rt
                        .take()
                        .ok_or_else(|| anyhow!("Missing Tokio runtime for Cloud UI"))?;
                    #[cfg(target_os = "linux")]
                    if let Some(ref mut vk) = vulkan_presenter {
                        vk.reset_for_new_stream();
                    }
                    match run_cloud_and_select_next_session(
                        rt_for_ui,
                        &opts,
                        &mut boot_ctx,
                        &mut event_pump,
                        &power_monitor,
                        &mut focus_guards,
                        &mut input_mgr,
                        initial_audio_engine.as_ref(),
                        &mut boot_console,
                        route_badge,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                        &mut sdl_tex_cache,
                    ) {
                        BootFlowOutcome::StartSession {
                            rt,
                            xhome,
                            session_cfg,
                        } => {
                            current_rt = Some(rt);
                            current_xhome = xhome;
                            active_session_cfg = session_cfg;
                            consecutive_auto_reconnects = 0;
                            continue 'session_outer;
                        }
                        BootFlowOutcome::QuitApp => {
                            final_net_res = Ok(());
                            break 'session_outer;
                        }
                    }
                }
                final_net_res = Ok(());
                break 'session_outer;
            }
            SessionLoopExit::ReturnToCloudUi
            | SessionLoopExit::SessionEnded
                if (matches!(reason, SessionLoopExit::ReturnToCloudUi)
                    || (is_cloud_session
                        && first_frame_presented
                        && webrtc_end_kind == SessionEndKind::ServerDisconnect))
                    && boot_ctx.has_xcloud() =>
            {
                let rt_for_ui = current_rt
                    .take()
                    .ok_or_else(|| anyhow!("Missing Tokio runtime for Cloud UI"))?;
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    vk.reset_for_new_stream();
                }
                match run_cloud_and_select_next_session(
                    rt_for_ui,
                    &opts,
                    &mut boot_ctx,
                    &mut event_pump,
                    &power_monitor,
                    &mut focus_guards,
                    &mut input_mgr,
                    initial_audio_engine.as_ref(),
                    &mut boot_console,
                    route_badge,
                    #[cfg(target_os = "linux")]
                    &mut vulkan_presenter,
                    &mut sdl_presenter,
                    &mut sdl_tex_cache,
                ) {
                    BootFlowOutcome::StartSession {
                        rt,
                        xhome,
                        session_cfg,
                    } => {
                        current_rt = Some(rt);
                        current_xhome = xhome;
                        active_session_cfg = session_cfg;
                        consecutive_auto_reconnects = 0;
                        continue 'session_outer;
                    }
                    BootFlowOutcome::QuitApp => {
                        final_net_res = Ok(());
                        break 'session_outer;
                    }
                }
            }
            SessionLoopExit::SwitchToRemotePlay if boot_ctx.has_xbox() => {
                let rt_for_rp = current_rt
                    .take()
                    .ok_or_else(|| anyhow!("Missing Tokio runtime for Remote Play switch"))?;
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    vk.reset_for_new_stream();
                }
                boot_console.reset(
                    format!(
                        "XSTREAM BIOS v{} // REMOTE PLAY",
                        env!("CARGO_PKG_VERSION")
                    ),
                    route_badge,
                );
                match prepare_home_console_with_bios(
                    rt_for_rp,
                    &opts,
                    &boot_ctx,
                    &mut event_pump,
                    &power_monitor,
                    &mut focus_guards,
                    &mut input_mgr,
                    &mut boot_console,
                    route_badge,
                    #[cfg(target_os = "linux")]
                    &mut vulkan_presenter,
                    &mut sdl_presenter,
                    &mut sdl_tex_cache,
                ) {
                    BootFlowOutcome::StartSession {
                        rt,
                        xhome,
                        session_cfg,
                    } => {
                        current_rt = Some(rt);
                        current_xhome = xhome;
                        active_session_cfg = session_cfg;
                        consecutive_auto_reconnects = 0;
                        continue 'session_outer;
                    }
                    BootFlowOutcome::QuitApp => {
                        final_net_res = Ok(());
                        break 'session_outer;
                    }
                }
            }
            SessionLoopExit::UserQuit
            | SessionLoopExit::ReturnToCloudUi
            | SessionLoopExit::SwitchToRemotePlay
            | SessionLoopExit::SessionEnded => {
                final_net_res = net_res;
                break 'session_outer;
            }
        }

        // Reconnect cleanly (after sleep/wake OR unexpected mid-stream stall/disconnect):
        // flush the Vulkan VA-API surface cache BEFORE spawning the new VideoDecoder so the
        // new decoder's VASurfaceIDs (0, 1, 2...) never collide with stale VkImages!
        #[cfg(target_os = "linux")]
        if let Some(ref mut vk) = vulkan_presenter {
            vk.on_resize();
        }
        let rt_for_reconnect = current_rt
            .take()
            .ok_or_else(|| anyhow!("Missing Tokio runtime for reconnect"))?;
        match wait_for_wifi_and_reconnect(
            rt_for_reconnect,
            &opts,
            &active_session_cfg,
            last_xbox_ip,
            &mut event_pump,
            &power_monitor,
            &mut focus_guards,
            &mut input_mgr,
            &mut boot_console,
            route_badge,
            reconnect_title,
            &reconnect_banner,
            skip_dhcp_settle,
            #[cfg(target_os = "linux")]
            &mut vulkan_presenter,
            &mut sdl_presenter,
            &mut sdl_tex_cache,
        ) {
            ReconnectOutcome::Reconnected {
                rt,
                xhome,
                server_id,
                console_name,
            } => {
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    vk.reset_for_new_stream();
                }
                current_rt = Some(rt);
                current_xhome = xhome;
                active_session_cfg.server_id = server_id;
                active_session_cfg.console_name = console_name;
                flight_handle.record(FlightEvent::SessionNote {
                    t_ms: flight_handle.elapsed_ms(),
                    tag: "RECONNECT",
                    msg: format!("{reconnect_title} -> starting fresh session"),
                });
                continue 'session_outer;
            }
            ReconnectOutcome::UserCancelled => {
                final_net_res = Ok(());
                break 'session_outer;
            }
        }
    }

    #[cfg(target_os = "linux")]
    if let Some(ref vk) = vulkan_presenter {
        let (exports, fallbacks, enabled, range_full, bt709) = vk.sync_stats();
        diagnostics.gpu_sync_mode = if enabled {
            "GPU-FENCE(DMA_BUF_SYNC_FILE)".into()
        } else {
            "CPU-VASYNC".into()
        };
        diagnostics.gpu_sync_exports = exports;
        diagnostics.gpu_sync_fallbacks = fallbacks;
        let space = match bt709 {
            Some(true) => "BT.709",
            Some(false) => "OTHER",
            None => "unknown",
        };
        let range = match range_full {
            Some(true) => "FULL",
            Some(false) => "NARROW",
            None => "unknown",
        };
        diagnostics.color_range_label = format!("{space}/{range}");
    }

    let report_text = diagnostics.format_report();
    println!();
    println!("{report_text}");
    match diagnostics.save_to_default_path() {
        Ok(path) => {
            println!("[REPORT] Saved diagnostic report to {}", path.display());
        }
        Err(e) => {
            debug!("Could not write session diagnostic report: {e}");
        }
    }
    let flight_log_path = flight_recorder.path().cloned();
    flight_recorder.finish(report_text);
    if let Some(p) = flight_log_path {
        println!("[LOG]    Saved session flight log to {}", p.display());
    }

    if focus_guards.awdl.is_active() {
        info!(
            "[AWDL] Restoring awdl0 on exit (suppressed {} wakeups during session)",
            focus_guards.awdl.suppression_count()
        );
    }
    drop(focus_guards);
    drop(power_monitor);
    drop(sdl_tex_cache);
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    drop(sdl_tex_creator);
    drop(sdl_presenter);
    #[cfg(target_os = "linux")]
    drop(vulkan_presenter);

    final_net_res
}

fn present_boot_screen(
    boot_console: &BootConsole,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) {
    #[cfg(target_os = "linux")]
    if let Some(vk) = vulkan_presenter.as_mut() {
        let _ = vk.present_boot_screen(&boot_console.rgba);
        return;
    }
    if let Some(pres) = sdl_presenter.as_mut() {
        let _ = pres.present_boot_screen(sdl_tex_cache, &boot_console.rgba);
    }
}

fn current_presenter_drawable_size(
    #[cfg(target_os = "linux")] vulkan_presenter: Option<&VulkanLinuxPresenter>,
    sdl_presenter: Option<&DesktopPresenter>,
) -> (u32, u32) {
    #[cfg(target_os = "linux")]
    if let Some(vk) = vulkan_presenter {
        return vk.drawable_size();
    }
    sdl_presenter
        .map(DesktopPresenter::drawable_size)
        .unwrap_or((CLOUD_UI_W, CLOUD_UI_H))
}

#[cfg(any(target_os = "macos", target_os = "android"))]
fn macos_norm_to_cloud_px(
    raw_nx: u32,
    raw_ny: u32,
    ui_w: u32,
    ui_h: u32,
    sdl_presenter: Option<&DesktopPresenter>,
) -> (u32, u32) {
    let (win_w, win_h) = current_presenter_drawable_size(sdl_presenter);
    let px = ((u64::from(raw_nx) * u64::from(win_w)) / 10000) as i32;
    let py = ((u64::from(raw_ny) * u64::from(win_h)) / 10000) as i32;
    map_window_px_to_cloud_px(px, py, win_w, win_h, ui_w, ui_h)
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn window_px_to_cloud_px(
    px: i32,
    py: i32,
    ui_w: u32,
    ui_h: u32,
    #[cfg(target_os = "linux")] vulkan_presenter: Option<&VulkanLinuxPresenter>,
    sdl_presenter: Option<&DesktopPresenter>,
) -> (u32, u32) {
    let (win_w, win_h) = current_presenter_drawable_size(
        #[cfg(target_os = "linux")]
        vulkan_presenter,
        sdl_presenter,
    );
    map_window_px_to_cloud_px(px, py, win_w, win_h, ui_w, ui_h)
}

fn map_window_px_to_cloud_px(
    px: i32,
    py: i32,
    win_w: u32,
    win_h: u32,
    ui_w: u32,
    ui_h: u32,
) -> (u32, u32) {
    let (dx, dy, dw, dh) = compute_aspect_rect(win_w, win_h, ui_w, ui_h);
    let ux = (((px - dx).clamp(0, dw as i32) as u64 * u64::from(ui_w)) / u64::from(dw.max(1)))
        .min(u64::from(ui_w)) as u32;
    let uy = (((py - dy).clamp(0, dh as i32) as u64 * u64::from(ui_h)) / u64::from(dh.max(1)))
        .min(u64::from(ui_h)) as u32;
    (ux, uy)
}

fn present_ui_rgba(
    rgba: &[u8],
    w: u32,
    h: u32,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) {
    #[cfg(target_os = "linux")]
    if let Some(vk) = vulkan_presenter.as_mut() {
        let _ = vk.present_rgba(rgba, w, h);
        return;
    }
    if let Some(pres) = sdl_presenter.as_mut() {
        let _ = pres.present_rgba(sdl_tex_cache, rgba, w, h);
    }
}

fn short_render_label(label: &str) -> &str {
    if label.contains("VK DMA-BUF") {
        "VK DMA-BUF"
    } else if label.contains("Vulkan 0-COPY") {
        "VK 0-COPY"
    } else if label.contains("Metal ZERO-COPY") {
        "Metal 0-COPY"
    } else if label.contains("Metal") {
        "SDL Metal"
    } else if label.contains("OpenGL") {
        "SDL OpenGL"
    } else {
        label
    }
}

struct FocusGuards {
    awdl: AwdlSuppressor,
    activity: StreamingActivityGuard,
}

impl FocusGuards {
    fn set_focused(&mut self, focused: bool) {
        self.awdl.set_focused(focused);
        self.activity.set_active(focused);
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn update_window_focus_from_event(ev: &Event, focus_guards: &mut FocusGuards) {
    if let Event::Window { win_event, .. } = ev {
        match win_event {
            sdl2::event::WindowEvent::FocusGained => focus_guards.set_focused(true),
            sdl2::event::WindowEvent::FocusLost
            | sdl2::event::WindowEvent::Minimized
            | sdl2::event::WindowEvent::Hidden => focus_guards.set_focused(false),
            _ => {}
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "android"))]
fn update_macos_focus_from_event(ev: &RawNativeWinEvent, focus_guards: &mut FocusGuards) {
    match ev.kind {
        WIN_EVENT_FOCUS_GAINED => focus_guards.set_focused(true),
        WIN_EVENT_FOCUS_LOST | WIN_EVENT_MINIMIZED => focus_guards.set_focused(false),
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_quick_menu_nav(
    nav: MenuNav,
    is_cloud_session: bool,
    has_xbox: bool,
    has_xcloud: bool,
    quick_menu_open: &mut bool,
    quick_menu_sel: &mut usize,
    quick_menu_dirty: &mut bool,
    hud_visible: &mut bool,
    smooth_pacing_enabled: &mut bool,
    hud_needs_redraw: &mut bool,
    hud_needs_present: &mut bool,
    exit_reason: &mut Option<SessionLoopExit>,
) {
    if !nav.any() {
        return;
    }
    let items = build_quick_menu_items(
        is_cloud_session,
        *hud_visible,
        *smooth_pacing_enabled,
        has_xbox,
        has_xcloud,
    );
    if items.is_empty() {
        *quick_menu_open = false;
        return;
    }
    if *quick_menu_sel >= items.len() {
        *quick_menu_sel = items.len() - 1;
    }
    if nav.back {
        *quick_menu_open = false;
        *hud_needs_redraw = *hud_visible;
        *hud_needs_present = true;
        return;
    }
    if nav.up {
        *quick_menu_sel = if *quick_menu_sel == 0 {
            items.len() - 1
        } else {
            *quick_menu_sel - 1
        };
        *quick_menu_dirty = true;
    } else if nav.down {
        *quick_menu_sel = (*quick_menu_sel + 1) % items.len();
        *quick_menu_dirty = true;
    } else if nav.confirm {
        match items[*quick_menu_sel].1 {
            QuickMenuChoice::Resume => {
                *quick_menu_open = false;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            QuickMenuChoice::ToggleHud => {
                *hud_visible = !*hud_visible;
                *quick_menu_open = false;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            QuickMenuChoice::TogglePacing => {
                *smooth_pacing_enabled = !*smooth_pacing_enabled;
                *quick_menu_dirty = true;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            #[cfg(target_os = "android")]
            QuickMenuChoice::QuestCycleAi3d => {
                let updated = crate::render::quest_xr::update_settings(|s| {
                    s.ai_3d = s.ai_3d.next();
                    if s.ai_3d.is_enabled() {
                        s.native_sbs = false;
                    }
                });
                if updated.ai_3d.is_enabled() && !crate::render::quest_xr::is_in_xr_mode() {
                    crate::render::quest_xr::request_xr_mode(true);
                }
                *quick_menu_dirty = true;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            #[cfg(target_os = "android")]
            QuickMenuChoice::QuestCycleAiDetail => {
                let _ = crate::render::quest_xr::update_settings(|s| {
                    s.ai_detail = s.ai_detail.next();
                });
                *quick_menu_dirty = true;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            #[cfg(target_os = "android")]
            QuickMenuChoice::QuestToggleDisplayMode => {
                let want_xr = !crate::render::quest_xr::is_in_xr_mode();
                crate::render::quest_xr::request_xr_mode(want_xr);
                *quick_menu_open = false;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            #[cfg(target_os = "android")]
            QuickMenuChoice::QuestToggleEnvironment => {
                let _ = crate::render::quest_xr::update_settings(|s| {
                    s.environment = s.environment.toggle();
                });
                *quick_menu_dirty = true;
                *hud_needs_present = true;
            }
            #[cfg(target_os = "android")]
            QuickMenuChoice::QuestToggleScreenShape => {
                let _ = crate::render::quest_xr::update_settings(|s| {
                    s.screen_shape = s.screen_shape.toggle();
                });
                *quick_menu_dirty = true;
                *hud_needs_present = true;
            }
            #[cfg(target_os = "android")]
            QuickMenuChoice::QuestToggleNativeSbs => {
                let updated = crate::render::quest_xr::update_settings(|s| {
                    s.native_sbs = !s.native_sbs;
                    if s.native_sbs {
                        s.ai_3d = crate::render::quest_xr::Ai3dStrength::Off;
                    }
                });
                if updated.native_sbs && !crate::render::quest_xr::is_in_xr_mode() {
                    crate::render::quest_xr::request_xr_mode(true);
                }
                *quick_menu_dirty = true;
                *hud_needs_redraw = *hud_visible;
                *hud_needs_present = true;
            }
            QuickMenuChoice::ReturnToCloudUi => {
                #[cfg(target_os = "android")]
                if crate::render::quest_xr::is_in_xr_mode() {
                    crate::render::quest_xr::request_xr_mode(false);
                }
                *quick_menu_open = false;
                *exit_reason = Some(SessionLoopExit::ReturnToCloudUi);
            }
            QuickMenuChoice::SwitchToRemotePlay => {
                *quick_menu_open = false;
                *exit_reason = Some(SessionLoopExit::SwitchToRemotePlay);
            }
            QuickMenuChoice::QuitApp => {
                *quick_menu_open = false;
                *exit_reason = Some(SessionLoopExit::UserQuit);
            }
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "android"))]
#[allow(clippy::too_many_arguments)]
fn apply_app_action(
    action: AppAction,
    exit_reason: &mut Option<SessionLoopExit>,
    hud_visible: &mut bool,
    hud_needs_redraw: &mut bool,
    hud_needs_present: &mut bool,
    quick_menu_open: &mut bool,
    quick_menu_sel: &mut usize,
    quick_menu_dirty: &mut bool,
    cmd_tx: &tokio_mpsc::UnboundedSender<InputCommand>,
    sdl_presenter: &mut Option<DesktopPresenter>,
) {
    match action {
        AppAction::None | AppAction::WindowResized(_, _) => {}
        AppAction::Quit => {
            *exit_reason = Some(SessionLoopExit::UserQuit);
        }
        AppAction::ToggleHud => {
            *hud_visible = !*hud_visible;
            if *hud_visible {
                *hud_needs_redraw = true;
            }
            *hud_needs_present = true;
            println!(
                "[HUD] Telemetry overlay {}",
                if *hud_visible { "ON" } else { "OFF" }
            );
        }
        AppAction::OpenQuickMenu => {
            *quick_menu_open = true;
            *quick_menu_sel = 0;
            *quick_menu_dirty = true;
        }
        AppAction::ToggleFullscreen => {
            if let Some(pres) = sdl_presenter.as_mut() {
                let _ = pres.toggle_fullscreen();
            }
        }
        AppAction::RequestKeyframe => {
            let _ = cmd_tx.send(InputCommand::RequestKeyframe);
        }
    }
}

/// Waits for `A / Enter / Space` (returns `true` = retry) or `B / Esc / Quit` (returns `false` = exit).
fn wait_retry_or_exit(
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
) -> bool {
    loop {
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        {
            let _ = sdl_presenter;
            if let Some(ev) = event_pump.wait_event_timeout(120) {
                for e in std::iter::once(ev).chain(event_pump.poll_iter()) {
                    update_window_focus_from_event(&e, focus_guards);
                    input_mgr.handle_hotplug_event(&e);
                    match e {
                        Event::Quit { .. }
                        | Event::Window {
                            win_event: sdl2::event::WindowEvent::Close,
                            ..
                        }
                        | Event::KeyDown {
                            keycode: Some(Keycode::Escape),
                            ..
                        }
                        | Event::ControllerButtonDown {
                            button: SdlButton::B,
                            ..
                        } => return false,
                        Event::KeyDown {
                            keycode: Some(Keycode::Return | Keycode::Space),
                            ..
                        }
                        | Event::ControllerButtonDown {
                            button: SdlButton::A,
                            ..
                        } => return true,
                        Event::Window {
                            win_event:
                                sdl2::event::WindowEvent::Resized(_, _)
                                | sdl2::event::WindowEvent::SizeChanged(_, _),
                            ..
                        } => {
                            #[cfg(target_os = "linux")]
                            if let Some(vk) = vulkan_presenter.as_mut() {
                                vk.on_resize();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        #[cfg(any(target_os = "macos", target_os = "android"))]
        {
            if let Some(DesktopPresenter::Native(native)) = sdl_presenter {
                native.wait_events(120, &mut event_pump.scratch);
            } else {
                thread::sleep(Duration::from_millis(50));
                event_pump.scratch.clear();
            }
            for ev in event_pump.scratch.iter() {
                update_macos_focus_from_event(ev, focus_guards);
                if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                    || (ev.kind == WIN_EVENT_KEY_DOWN && ev.key == KEY_ESCAPE)
                {
                    return false;
                }
                if ev.kind == WIN_EVENT_KEY_DOWN && matches!(ev.key, KEY_RETURN | KEY_SPACE) {
                    return true;
                }
            }
            let (a_edge, b_edge) = input_mgr.poll_modal_pad_edges();
            if b_edge {
                return false;
            }
            if a_edge {
                return true;
            }
        }
        while let Some(pev) = power_monitor.try_recv() {
            if let PowerEvent::GoingToSleep(ack) = pev {
                let _ = ack.send(());
            }
        }
    }
}

#[derive(Default)]
struct BootSessionContext {
    xhome_creds: Option<XHomeCredentials>,
    consoles: Vec<RemoteConsole>,
    xcloud_creds: Option<XCloudCredentials>,
    cached_cloud_catalog: Option<CloudCatalog>,
}

impl BootSessionContext {
    fn has_xbox(&self) -> bool {
        self.xhome_creds.is_some() && !self.consoles.is_empty()
    }

    fn has_xcloud(&self) -> bool {
        self.xcloud_creds.is_some()
    }

    fn preferred_console(&self, query: Option<&str>) -> Option<&RemoteConsole> {
        if let Some(q) = query {
            self.consoles
                .iter()
                .find(|c| c.server_id.eq_ignore_ascii_case(q) || c.device_name.eq_ignore_ascii_case(q))
        } else {
            self.consoles.first()
        }
    }
}

enum BootFlowOutcome {
    StartSession {
        rt: tokio::runtime::Runtime,
        xhome: XHomeClient,
        session_cfg: SessionRunConfig,
    },
    QuitApp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BiosSelectorChoice {
    RemotePlay,
    CloudGames,
    AlwaysRemotePlay,
    Quit,
}

enum CloudScreenOutcome {
    LaunchCloudGame(CloudGame),
    LaunchRemotePlay,
    BackToBootMenu,
    QuitApp,
}

fn emit_ui_feedback(
    fb: UiFeedback,
    audio_engine: Option<&AudioEngine>,
    input_mgr: &mut InputManager,
) {
    let (sound, haptic) = match fb {
        UiFeedback::Move => (UiSound::Move, UiHaptic::Move),
        UiFeedback::Tab => (UiSound::Move, UiHaptic::Tab),
        UiFeedback::Confirm => (UiSound::Confirm, UiHaptic::Confirm),
        UiFeedback::Back => (UiSound::Back, UiHaptic::Back),
        UiFeedback::Blocked => (UiSound::Blocked, UiHaptic::Blocked),
    };
    if let Some(audio) = audio_engine {
        audio.play_ui_sound(sound);
    }
    input_mgr.pulse_ui_haptic(haptic);
}

#[allow(clippy::too_many_arguments)]
fn run_boot_and_select_session(
    mut rt: tokio::runtime::Runtime,
    opts: &PlayOptions,
    boot_ctx: &mut BootSessionContext,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    audio_engine: Option<&AudioEngine>,
    boot_console: &mut BootConsole,
    route_badge: &str,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> BootFlowOutcome {
    // Step 1: Probe both xHome (paired Xbox consoles) and xCloud entitlement on every boot.
    loop {
        let (status_tx, status_rx) = std_mpsc::channel::<BootStatusEvent>();
        let (done_tx, done_rx) = std_mpsc::channel::<(
            tokio::runtime::Runtime,
            Result<(BootCapabilities, Vec<RemoteConsole>)>,
        )>();
        let ctx = opts.reconnect.clone();
        let res_profile = opts.session.resolution;

        let join_handle = thread::Builder::new()
            .name("xstream-boot-probe".into())
            .spawn(move || {
                let res = rt.block_on(try_probe_boot_capabilities(&ctx, res_profile, &status_tx));
                let _ = done_tx.send((rt, res));
            });
        if join_handle.is_err() {
            return BootFlowOutcome::QuitApp;
        }

        let (returned_rt, probe_res) = loop {
            while let Ok(sev) = status_rx.try_recv() {
                boot_console.apply_event(sev);
            }
            if boot_console.tick_and_render_if_needed(false) {
                present_boot_screen(
                    boot_console,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
            if let Ok(res) = done_rx.try_recv() {
                while let Ok(sev) = status_rx.try_recv() {
                    boot_console.apply_event(sev);
                }
                break res;
            }
            if !pump_banner_events(
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                50,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
            ) {
                return BootFlowOutcome::QuitApp;
            }
        };
        if let Ok(h) = join_handle {
            let _ = h.join();
        }
        rt = returned_rt;

        match probe_res {
            Ok((caps, consoles)) => {
                boot_ctx.xhome_creds = caps.xhome;
                boot_ctx.consoles = consoles;
                boot_ctx.xcloud_creds = caps.xcloud;
                break;
            }
            Err(err) => {
                let err_line = format!("{err:#}");
                eprintln!("[ERROR] {err_line}");
                boot_console.push_line(BootLogLevel::Fail, err_line);
                boot_console.set_busy(None);
                boot_console.set_footer_left("[A / ENTER] RETRY  |  [B / ESC] EXIT");
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    );
                }
                if !wait_retry_or_exit(
                    event_pump,
                    power_monitor,
                    focus_guards,
                    input_mgr,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                ) {
                    return BootFlowOutcome::QuitApp;
                }
                boot_console.reset(
                    format!("XSTREAM BIOS v{} // RETRYING", env!("CARGO_PKG_VERSION")),
                    route_badge,
                );
                boot_console.set_busy(Some("Retrying Xbox Live authentication...".into()));
            }
        }
    }

    // Step 2: Decide initial target (adaptive BIOS boot selector vs direct launch).
    let has_xbox = boot_ctx.has_xbox();
    let has_xcloud = boot_ctx.has_xcloud();

    let mut enter_cloud_ui = match opts.boot_mode {
        BootModePreference::ForceXbox => false,
        BootModePreference::ForceCloud => true,
        BootModePreference::ForceBootMenu => false, // handled below
        BootModePreference::Auto => {
            if has_xbox && !has_xcloud {
                false
            } else if !has_xbox && has_xcloud {
                true
            } else {
                false
            }
        }
    };

    let mut show_bios_selector = match opts.boot_mode {
        BootModePreference::ForceXbox | BootModePreference::ForceCloud => false,
        BootModePreference::ForceBootMenu => has_xbox && has_xcloud,
        BootModePreference::Auto => {
            if has_xbox && has_xcloud {
                if is_always_remote_stamped() {
                    boot_console.push_line(
                        BootLogLevel::Ok,
                        "Always Remote Play active for this install (skipping boot selector)",
                    );
                    false
                } else {
                    true
                }
            } else {
                false
            }
        }
    };

    loop {
        if show_bios_selector {
            let console_desc = boot_ctx
                .preferred_console(opts.reconnect.console_query.as_deref())
                .map(|c| format!("{} ({})", c.device_name, c.power_state))
                .unwrap_or_else(|| "Paired Xbox Console".into());
            let cloud_desc = boot_ctx
                .xcloud_creds
                .as_ref()
                .map(|c| format!("{} ({})", c.tier.label(), c.region_name))
                .unwrap_or_else(|| "Xbox Cloud Gaming".into());

            match run_bios_boot_selector(
                &console_desc,
                &cloud_desc,
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                audio_engine,
                boot_console,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
                sdl_tex_cache,
            ) {
                BiosSelectorChoice::RemotePlay => {
                    boot_console.clear_menu();
                    enter_cloud_ui = false;
                }
                BiosSelectorChoice::AlwaysRemotePlay => {
                    if let Err(e) = save_always_remote_stamp() {
                        warn!("Could not save install boot stamp: {e:#}");
                    } else {
                        boot_console.push_line(
                            BootLogLevel::Ok,
                            "Stamped Always Remote Play for this app install",
                        );
                    }
                    boot_console.clear_menu();
                    enter_cloud_ui = false;
                }
                BiosSelectorChoice::CloudGames => {
                    boot_console.clear_menu();
                    enter_cloud_ui = true;
                }
                BiosSelectorChoice::Quit => return BootFlowOutcome::QuitApp,
            }
            show_bios_selector = false;
        }

        if enter_cloud_ui && boot_ctx.has_xcloud() {
            match run_cloud_ui_screen(
                rt,
                opts,
                boot_ctx,
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                audio_engine,
                boot_console,
                route_badge,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
                sdl_tex_cache,
            ) {
                (returned_rt, CloudScreenOutcome::LaunchCloudGame(game)) => {
                    rt = returned_rt;
                    match prepare_cloud_game_session(opts, boot_ctx, &game, boot_console) {
                        Ok((xhome, session_cfg)) => {
                            if boot_console.tick_and_render_if_needed(true) {
                                present_boot_screen(
                                    boot_console,
                                    #[cfg(target_os = "linux")]
                                    vulkan_presenter,
                                    sdl_presenter,
                                    sdl_tex_cache,
                                );
                            }
                            return BootFlowOutcome::StartSession {
                                rt,
                                xhome,
                                session_cfg,
                            };
                        }
                        Err(e) => {
                            warn!("Could not prepare xCloud session: {e:#}");
                            continue;
                        }
                    }
                }
                (returned_rt, CloudScreenOutcome::LaunchRemotePlay) => {
                    rt = returned_rt;
                    enter_cloud_ui = false;
                    boot_console.reset(
                        format!(
                            "XSTREAM BIOS v{} // REMOTE PLAY",
                            env!("CARGO_PKG_VERSION")
                        ),
                        route_badge,
                    );
                    continue;
                }
                (returned_rt, CloudScreenOutcome::BackToBootMenu) => {
                    rt = returned_rt;
                    if boot_ctx.has_xbox() && boot_ctx.has_xcloud() {
                        boot_console.reset(
                            format!(
                                "XSTREAM BIOS v{} // BOOT SELECTOR",
                                env!("CARGO_PKG_VERSION")
                            ),
                            route_badge,
                        );
                        show_bios_selector = true;
                        continue;
                    }
                    return BootFlowOutcome::QuitApp;
                }
                (_returned_rt, CloudScreenOutcome::QuitApp) => return BootFlowOutcome::QuitApp,
            }
        }

        // Launch Remote Play on the user's Xbox console!
        return prepare_home_console_with_bios(
            rt,
            opts,
            boot_ctx,
            event_pump,
            power_monitor,
            focus_guards,
            input_mgr,
            boot_console,
            route_badge,
            #[cfg(target_os = "linux")]
            vulkan_presenter,
            sdl_presenter,
            sdl_tex_cache,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cloud_and_select_next_session(
    mut rt: tokio::runtime::Runtime,
    opts: &PlayOptions,
    boot_ctx: &mut BootSessionContext,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    audio_engine: Option<&AudioEngine>,
    boot_console: &mut BootConsole,
    route_badge: &str,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> BootFlowOutcome {
    loop {
        match run_cloud_ui_screen(
            rt,
            opts,
            boot_ctx,
            event_pump,
            power_monitor,
            focus_guards,
            input_mgr,
            audio_engine,
            boot_console,
            route_badge,
            #[cfg(target_os = "linux")]
            vulkan_presenter,
            sdl_presenter,
            sdl_tex_cache,
        ) {
            (returned_rt, CloudScreenOutcome::LaunchCloudGame(game)) => {
                rt = returned_rt;
                if let Ok((xhome, session_cfg)) =
                    prepare_cloud_game_session(opts, boot_ctx, &game, boot_console)
                {
                    if boot_console.tick_and_render_if_needed(true) {
                        present_boot_screen(
                            boot_console,
                            #[cfg(target_os = "linux")]
                            vulkan_presenter,
                            sdl_presenter,
                            sdl_tex_cache,
                        );
                    }
                    return BootFlowOutcome::StartSession {
                        rt,
                        xhome,
                        session_cfg,
                    };
                }
            }
            (returned_rt, CloudScreenOutcome::LaunchRemotePlay) => {
                boot_console.reset(
                    format!(
                        "XSTREAM BIOS v{} // REMOTE PLAY",
                        env!("CARGO_PKG_VERSION")
                    ),
                    route_badge,
                );
                return prepare_home_console_with_bios(
                    returned_rt,
                    opts,
                    boot_ctx,
                    event_pump,
                    power_monitor,
                    focus_guards,
                    input_mgr,
                    boot_console,
                    route_badge,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
            (returned_rt, CloudScreenOutcome::BackToBootMenu) => {
                rt = returned_rt;
                if boot_ctx.has_xbox() && boot_ctx.has_xcloud() {
                    let console_desc = boot_ctx
                        .preferred_console(opts.reconnect.console_query.as_deref())
                        .map(|c| format!("{} ({})", c.device_name, c.power_state))
                        .unwrap_or_else(|| "Paired Xbox Console".into());
                    let cloud_desc = boot_ctx
                        .xcloud_creds
                        .as_ref()
                        .map(|c| format!("{} ({})", c.tier.label(), c.region_name))
                        .unwrap_or_else(|| "Xbox Cloud Gaming".into());
                    boot_console.reset(
                        format!(
                            "XSTREAM BIOS v{} // BOOT SELECTOR",
                            env!("CARGO_PKG_VERSION")
                        ),
                        route_badge,
                    );
                    match run_bios_boot_selector(
                        &console_desc,
                        &cloud_desc,
                        event_pump,
                        power_monitor,
                        focus_guards,
                        input_mgr,
                        audio_engine,
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    ) {
                        BiosSelectorChoice::RemotePlay => {
                            boot_console.clear_menu();
                            return prepare_home_console_with_bios(
                                rt,
                                opts,
                                boot_ctx,
                                event_pump,
                                power_monitor,
                                focus_guards,
                                input_mgr,
                                boot_console,
                                route_badge,
                                #[cfg(target_os = "linux")]
                                vulkan_presenter,
                                sdl_presenter,
                                sdl_tex_cache,
                            );
                        }
                        BiosSelectorChoice::AlwaysRemotePlay => {
                            let _ = save_always_remote_stamp();
                            boot_console.clear_menu();
                            return prepare_home_console_with_bios(
                                rt,
                                opts,
                                boot_ctx,
                                event_pump,
                                power_monitor,
                                focus_guards,
                                input_mgr,
                                boot_console,
                                route_badge,
                                #[cfg(target_os = "linux")]
                                vulkan_presenter,
                                sdl_presenter,
                                sdl_tex_cache,
                            );
                        }
                        BiosSelectorChoice::CloudGames => {
                            boot_console.clear_menu();
                            continue;
                        }
                        BiosSelectorChoice::Quit => return BootFlowOutcome::QuitApp,
                    }
                }
                return BootFlowOutcome::QuitApp;
            }
            (_returned_rt, CloudScreenOutcome::QuitApp) => return BootFlowOutcome::QuitApp,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bios_boot_selector(
    console_desc: &str,
    cloud_desc: &str,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    audio_engine: Option<&AudioEngine>,
    boot_console: &mut BootConsole,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> BiosSelectorChoice {
    let options = vec![
        BootMenuOption {
            label: "REMOTE PLAY ON MY XBOX".into(),
            detail: format!("{console_desc} - Direct Local LAN"),
        },
        BootMenuOption {
            label: "STREAM XCLOUD GAMES".into(),
            detail: format!("{cloud_desc} - Cloud Library UI"),
        },
        BootMenuOption {
            label: "ALWAYS REMOTE PLAY (DO NOT ASK AGAIN)".into(),
            detail: "Skips this menu on this install (reinstall resets)".into(),
        },
    ];
    let mut selected = 0usize;
    boot_console.set_menu("SELECT BOOT TARGET", options, selected);
    input_mgr.reset_menu_nav();

    loop {
        if boot_console.tick_and_render_if_needed(false) {
            present_boot_screen(
                boot_console,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
                sdl_tex_cache,
            );
        }

        let mut nav = MenuNav::default();
        let mut quick_pick: Option<usize> = None;

        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        {
            if let Some(ev) = event_pump.wait_event_timeout(40) {
                for e in std::iter::once(ev).chain(event_pump.poll_iter()) {
                    update_window_focus_from_event(&e, focus_guards);
                    input_mgr.handle_hotplug_event(&e);
                    match e {
                        Event::Quit { .. }
                        | Event::Window {
                            win_event: sdl2::event::WindowEvent::Close,
                            ..
                        } => return BiosSelectorChoice::Quit,
                        Event::KeyDown {
                            keycode: Some(Keycode::Escape),
                            ..
                        } => return BiosSelectorChoice::Quit,
                        Event::KeyDown {
                            keycode: Some(Keycode::Q),
                            keymod,
                            ..
                        } if keymod.intersects(
                            sdl2::keyboard::Mod::LCTRLMOD
                                | sdl2::keyboard::Mod::RCTRLMOD
                                | sdl2::keyboard::Mod::LGUIMOD
                                | sdl2::keyboard::Mod::RGUIMOD,
                        ) =>
                        {
                            return BiosSelectorChoice::Quit;
                        }
                        Event::KeyDown {
                            keycode: Some(Keycode::Up | Keycode::W),
                            ..
                        } => nav.up = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Down | Keycode::S),
                            ..
                        } => nav.down = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Return | Keycode::Space),
                            repeat: false,
                            ..
                        } => nav.confirm = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Num1),
                            repeat: false,
                            ..
                        } => quick_pick = Some(0),
                        Event::KeyDown {
                            keycode: Some(Keycode::Num2),
                            repeat: false,
                            ..
                        } => quick_pick = Some(1),
                        Event::KeyDown {
                            keycode: Some(Keycode::Num3),
                            repeat: false,
                            ..
                        } => quick_pick = Some(2),
                        Event::ControllerButtonDown { .. }
                        | Event::ControllerButtonUp { .. }
                        | Event::ControllerAxisMotion { .. } => {
                            let _ = input_mgr.handle_sdl_event(&e);
                        }
                        Event::Window {
                            win_event:
                                sdl2::event::WindowEvent::Resized(_, _)
                                | sdl2::event::WindowEvent::SizeChanged(_, _),
                            ..
                        } => {
                            #[cfg(target_os = "linux")]
                            if let Some(vk) = vulkan_presenter.as_mut() {
                                vk.on_resize();
                            }
                            let _ = boot_console.tick_and_render_if_needed(true);
                        }
                        _ => {}
                    }
                }
            }
            let pad_nav = input_mgr.poll_menu_nav_edges();
            nav.up |= pad_nav.up;
            nav.down |= pad_nav.down;
            nav.confirm |= pad_nav.confirm;
            nav.back |= pad_nav.back;
        }
        #[cfg(any(target_os = "macos", target_os = "android"))]
        {
            if let Some(DesktopPresenter::Native(native)) = sdl_presenter {
                native.wait_events(40, &mut event_pump.scratch);
            } else {
                thread::sleep(Duration::from_millis(20));
                event_pump.scratch.clear();
            }
            for ev in event_pump.scratch.iter() {
                update_macos_focus_from_event(ev, focus_guards);
                let cmd_or_ctrl = (ev.mods & (KEYMOD_CTRL | KEYMOD_CMD)) != 0;
                if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                    || (ev.kind == WIN_EVENT_KEY_DOWN
                        && cmd_or_ctrl
                        && ev.key == native_keys::KEY_Q)
                {
                    return BiosSelectorChoice::Quit;
                }
                if ev.kind == WIN_EVENT_RESIZED {
                    let _ = boot_console.tick_and_render_if_needed(true);
                }
                if ev.kind == WIN_EVENT_KEY_DOWN {
                    match ev.key {
                        KEY_ESCAPE => return BiosSelectorChoice::Quit,
                        KEY_UP | KEY_W => nav.up = true,
                        KEY_DOWN | KEY_S => nav.down = true,
                        KEY_RETURN | KEY_SPACE if ev.repeat == 0 => nav.confirm = true,
                        KEY_1 if ev.repeat == 0 => quick_pick = Some(0),
                        KEY_2 if ev.repeat == 0 => quick_pick = Some(1),
                        KEY_3 if ev.repeat == 0 => quick_pick = Some(2),
                        _ => {}
                    }
                }
            }
            let pad_nav = input_mgr.poll_menu_nav_edges();
            nav.up |= pad_nav.up;
            nav.down |= pad_nav.down;
            nav.confirm |= pad_nav.confirm;
            nav.back |= pad_nav.back;
        }

        if let Some(idx) = quick_pick {
            selected = idx;
            nav.confirm = true;
        }
        if nav.back {
            emit_ui_feedback(UiFeedback::Back, audio_engine, input_mgr);
            return BiosSelectorChoice::Quit;
        }
        if nav.up {
            selected = if selected == 0 { 2 } else { selected - 1 };
            boot_console.set_menu_selected(selected);
            emit_ui_feedback(UiFeedback::Move, audio_engine, input_mgr);
        } else if nav.down {
            selected = (selected + 1) % 3;
            boot_console.set_menu_selected(selected);
            emit_ui_feedback(UiFeedback::Move, audio_engine, input_mgr);
        }
        if nav.confirm {
            emit_ui_feedback(UiFeedback::Confirm, audio_engine, input_mgr);
            return match selected {
                0 => BiosSelectorChoice::RemotePlay,
                1 => BiosSelectorChoice::CloudGames,
                _ => BiosSelectorChoice::AlwaysRemotePlay,
            };
        }

        while let Some(pev) = power_monitor.try_recv() {
            if let PowerEvent::GoingToSleep(ack) = pev {
                let _ = ack.send(());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_cloud_ui_screen(
    mut rt: tokio::runtime::Runtime,
    opts: &PlayOptions,
    boot_ctx: &mut BootSessionContext,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    audio_engine: Option<&AudioEngine>,
    boot_console: &mut BootConsole,
    route_badge: &str,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> (tokio::runtime::Runtime, CloudScreenOutcome) {
    let Some(xcloud_creds) = boot_ctx.xcloud_creds.clone() else {
        return (rt, CloudScreenOutcome::QuitApp);
    };

    // Fetch catalog once and cache it in memory so returning from a game is instant!
    if boot_ctx.cached_cloud_catalog.is_none() {
        boot_console.reset(
            format!("XSTREAM BIOS v{} // XCLOUD CATALOG", env!("CARGO_PKG_VERSION")),
            &xcloud_creds.region_name,
        );
        boot_console.push_line(
            BootLogLevel::Ok,
            format!(
                "xCloud active: {} ({})",
                xcloud_creds.tier.label(),
                xcloud_creds.region_name
            ),
        );
        boot_console.set_busy(Some(
            "Loading Xbox Cloud game library & cover art metadata...".into(),
        ));
        if boot_console.tick_and_render_if_needed(true) {
            present_boot_screen(
                boot_console,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
                sdl_tex_cache,
            );
        }

        let (done_tx, done_rx) =
            std_mpsc::channel::<(tokio::runtime::Runtime, Result<CloudCatalog>)>();
        let creds_bg = xcloud_creds.clone();
        let locale_bg = opts.session.locale.clone();
        let jh = thread::Builder::new()
            .name("xstream-cloud-cat".into())
            .spawn(move || {
                let res = rt.block_on(async {
                    let client = XCloudCatalogClient::new()?;
                    client.fetch_catalog(&creds_bg, &locale_bg).await
                });
                let _ = done_tx.send((rt, res));
                #[cfg(any(target_os = "macos", target_os = "android"))]
                wake_native_window();
            });
        let Ok(jh) = jh else {
            let fallback_rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio fallback rt");
            return (fallback_rt, CloudScreenOutcome::QuitApp);
        };

        let (returned_rt, cat_res) = loop {
            if boot_console.tick_and_render_if_needed(false) {
                present_boot_screen(
                    boot_console,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
            if let Ok(r) = done_rx.try_recv() {
                break r;
            }
            if !pump_banner_events(
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                40,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
            ) {
                let (returned_rt, _) = jh
                    .join()
                    .ok()
                    .and_then(|_| done_rx.try_recv().ok())
                    .unwrap_or_else(|| {
                        let fallback_rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .expect("tokio fallback rt");
                        (fallback_rt, Err(anyhow!("cancelled")))
                    });
                return (returned_rt, CloudScreenOutcome::BackToBootMenu);
            }
        };
        let _ = jh.join();
        rt = returned_rt;

        match cat_res {
            Ok(cat) => {
                boot_ctx.cached_cloud_catalog = Some(cat);
            }
            Err(err) => {
                boot_console.push_line(
                    BootLogLevel::Fail,
                    format!("Failed to load xCloud catalog: {err:#}"),
                );
                boot_console.set_busy(None);
                boot_console.set_footer_left("[A / ENTER] RETRY  |  [B / ESC] BACK");
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    );
                }
                if !wait_retry_or_exit(
                    event_pump,
                    power_monitor,
                    focus_guards,
                    input_mgr,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                ) {
                    return (rt, CloudScreenOutcome::BackToBootMenu);
                }
                return run_cloud_ui_screen(
                    rt,
                    opts,
                    boot_ctx,
                    event_pump,
                    power_monitor,
                    focus_guards,
                    input_mgr,
                    audio_engine,
                    boot_console,
                    route_badge,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
        }
    }

    let catalog = boot_ctx
        .cached_cloud_catalog
        .clone()
        .expect("catalog cached");
    let has_xbox = boot_ctx.has_xbox();
    let xbox_label = boot_ctx
        .preferred_console(opts.reconnect.console_query.as_deref())
        .map(|c| c.device_name.clone());

    let ui_title = format!("xStream — Xbox Cloud Gaming ({})", xcloud_creds.region_name);
    #[cfg(target_os = "linux")]
    if let Some(vk) = vulkan_presenter.as_mut() {
        vk.set_window_title(&ui_title);
    }
    if let Some(pres) = sdl_presenter.as_mut() {
        pres.set_window_title(&ui_title);
        pres.set_cursor_auto_hide(false);
    }

    #[cfg(any(target_os = "macos", target_os = "android"))]
    let wake_fn: Option<Arc<dyn Fn() + Send + Sync>> = Some(Arc::new(wake_native_window));
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    let wake_fn: Option<Arc<dyn Fn() + Send + Sync>> = Some(Arc::new(wake_sdl_cloud_art));

    let controller_family = ControllerFamily::from_name(
        &input_mgr.controller_name().unwrap_or_default(),
    );
    let init_drawable = current_presenter_drawable_size(
        #[cfg(target_os = "linux")]
        vulkan_presenter.as_ref(),
        sdl_presenter.as_ref(),
    );
    let mut ui = CloudUi::new(
        catalog,
        has_xbox,
        xbox_label,
        has_xbox,
        controller_family,
        init_drawable,
        wake_fn,
    );
    input_mgr.reset_menu_nav();

    let mut force_redraw = true;
    loop {
        let (cur_dw, cur_dh) = current_presenter_drawable_size(
            #[cfg(target_os = "linux")]
            vulkan_presenter.as_ref(),
            sdl_presenter.as_ref(),
        );
        if ui.resize(cur_dw, cur_dh) {
            force_redraw = true;
        }
        #[cfg(any(target_os = "macos", target_os = "android"))]
        if let Some(ctrl_name) = input_mgr.controller_name() {
            ui.set_controller_family(ControllerFamily::from_name(&ctrl_name));
        }
        if ui.tick() || force_redraw {
            ui.render();
            present_ui_rgba(
                &ui.rgba,
                ui.width(),
                ui.height(),
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
                sdl_tex_cache,
            );
            force_redraw = false;
        }

        let wait_ms: u32 = if ui.is_animating() { 14 } else { 120 };
        let mut nav = MenuNav::default();
        let mut action = CloudUiAction::None;

        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        {
            if let Some(ev) = event_pump.wait_event_timeout(wait_ms) {
                for e in std::iter::once(ev).chain(event_pump.poll_iter()) {
                    update_window_focus_from_event(&e, focus_guards);
                    let is_pad_hotplug = matches!(
                        e,
                        Event::ControllerDeviceAdded { .. } | Event::ControllerDeviceRemoved { .. }
                    );
                    input_mgr.handle_hotplug_event(&e);
                    if is_pad_hotplug
                        && let Some(ctrl_name) = input_mgr.controller_name()
                    {
                        ui.set_controller_family(ControllerFamily::from_name(&ctrl_name));
                    }
                    match e {
                        Event::Quit { .. }
                        | Event::Window {
                            win_event: sdl2::event::WindowEvent::Close,
                            ..
                        } => return (rt, CloudScreenOutcome::QuitApp),
                        Event::KeyDown {
                            keycode: Some(Keycode::Q),
                            keymod,
                            ..
                        } if keymod.intersects(
                            sdl2::keyboard::Mod::LCTRLMOD
                                | sdl2::keyboard::Mod::RCTRLMOD
                                | sdl2::keyboard::Mod::LGUIMOD
                                | sdl2::keyboard::Mod::RGUIMOD,
                        ) =>
                        {
                            return (rt, CloudScreenOutcome::QuitApp);
                        }
                        Event::KeyDown {
                            keycode: Some(Keycode::F11),
                            repeat: false,
                            ..
                        } => {
                            #[cfg(target_os = "linux")]
                            if let Some(vk) = vulkan_presenter.as_mut() {
                                let _ = vk.toggle_fullscreen();
                            }
                            if let Some(pres) = sdl_presenter.as_mut() {
                                let _ = pres.toggle_fullscreen();
                            }
                            force_redraw = true;
                        }
                        Event::KeyDown {
                            keycode: Some(Keycode::Up),
                            ..
                        } => nav.up = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Down),
                            ..
                        } => nav.down = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Left),
                            ..
                        } => nav.left = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Right),
                            ..
                        } => nav.right = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Return),
                            repeat: false,
                            ..
                        } => nav.confirm = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Escape),
                            repeat: false,
                            ..
                        } => nav.back = true,
                        Event::KeyDown {
                            keycode: Some(Keycode::Backspace),
                            ..
                        } => {
                            ui.handle_backspace();
                        }
                        Event::KeyDown {
                            keycode: Some(Keycode::Tab),
                            repeat: false,
                            ..
                        } => nav.rb = true,
                        Event::TextInput { text, .. } => {
                            for ch in text.chars() {
                                ui.handle_text_char(ch);
                            }
                        }
                        Event::MouseMotion { x, y, .. } => {
                            let (ux, uy) = window_px_to_cloud_px(
                                x,
                                y,
                                ui.width(),
                                ui.height(),
                                #[cfg(target_os = "linux")]
                                vulkan_presenter.as_ref(),
                                sdl_presenter.as_ref(),
                            );
                            ui.handle_mouse_move(ux, uy);
                        }
                        Event::MouseButtonDown { x, y, .. } => {
                            let (ux, uy) = window_px_to_cloud_px(
                                x,
                                y,
                                ui.width(),
                                ui.height(),
                                #[cfg(target_os = "linux")]
                                vulkan_presenter.as_ref(),
                                sdl_presenter.as_ref(),
                            );
                            action = ui.handle_mouse_click(ux, uy);
                        }
                        Event::MouseWheel { y, .. } => {
                            ui.handle_scroll(y);
                        }
                        Event::ControllerButtonDown { .. }
                        | Event::ControllerButtonUp { .. }
                        | Event::ControllerAxisMotion { .. } => {
                            let _ = input_mgr.handle_sdl_event(&e);
                        }
                        Event::Window {
                            win_event:
                                sdl2::event::WindowEvent::Resized(_, _)
                                | sdl2::event::WindowEvent::SizeChanged(_, _),
                            ..
                        } => {
                            #[cfg(target_os = "linux")]
                            if let Some(vk) = vulkan_presenter.as_mut() {
                                vk.on_resize();
                            }
                            force_redraw = true;
                        }
                        _ => {}
                    }
                }
            }
            let pad_nav = input_mgr.poll_menu_nav_edges();
            nav.up |= pad_nav.up;
            nav.down |= pad_nav.down;
            nav.left |= pad_nav.left;
            nav.right |= pad_nav.right;
            nav.confirm |= pad_nav.confirm;
            nav.back |= pad_nav.back;
            nav.x |= pad_nav.x;
            nav.y |= pad_nav.y;
            nav.lb |= pad_nav.lb;
            nav.rb |= pad_nav.rb;
        }
        #[cfg(any(target_os = "macos", target_os = "android"))]
        {
            if let Some(DesktopPresenter::Native(native)) = sdl_presenter {
                native.wait_events_with_live_resize(wait_ms, &mut event_pump.scratch, |dw, dh, present| {
                    if ui.resize(dw, dh) {
                        ui.render();
                        present(&ui.rgba, ui.width(), ui.height());
                    }
                });
            } else {
                thread::sleep(Duration::from_millis(wait_ms as u64));
                event_pump.scratch.clear();
            }
            for ev in event_pump.scratch.iter() {
                update_macos_focus_from_event(ev, focus_guards);
                let cmd_or_ctrl = (ev.mods & (KEYMOD_CTRL | KEYMOD_CMD)) != 0;
                match ev.kind {
                    WIN_EVENT_QUIT | WIN_EVENT_CLOSE => {
                        return (rt, CloudScreenOutcome::QuitApp);
                    }
                    WIN_EVENT_RESIZED => {
                        if ev.width > 0 && ev.height > 0 {
                            ui.resize(ev.width, ev.height);
                        }
                        force_redraw = true;
                    }
                    WIN_EVENT_MOUSE_MOVE => {
                        let (ux, uy) = macos_norm_to_cloud_px(
                            ev.width,
                            ev.height,
                            ui.width(),
                            ui.height(),
                            sdl_presenter.as_ref(),
                        );
                        ui.handle_mouse_move(ux, uy);
                    }
                    WIN_EVENT_MOUSE_DOWN => {
                        let (ux, uy) = macos_norm_to_cloud_px(
                            ev.width,
                            ev.height,
                            ui.width(),
                            ui.height(),
                            sdl_presenter.as_ref(),
                        );
                        action = ui.handle_mouse_click(ux, uy);
                    }
                    WIN_EVENT_SCROLL => {
                        ui.handle_scroll(ev.key);
                    }
                    WIN_EVENT_KEY_DOWN => {
                        if cmd_or_ctrl && ev.key == native_keys::KEY_Q {
                            return (rt, CloudScreenOutcome::QuitApp);
                        }
                        if (cmd_or_ctrl && ev.key == native_keys::KEY_F)
                            || ev.key == native_keys::KEY_F11
                        {
                            if let Some(pres) = sdl_presenter.as_mut() {
                                let _ = pres.toggle_fullscreen();
                            }
                            force_redraw = true;
                            continue;
                        }
                        let typing = ui.is_typing_search();
                        match ev.key {
                            KEY_UP => nav.up = true,
                            KEY_DOWN => nav.down = true,
                            KEY_LEFT => nav.left = true,
                            KEY_RIGHT => nav.right = true,
                            KEY_RETURN if ev.repeat == 0 => nav.confirm = true,
                            KEY_ESCAPE if ev.repeat == 0 => nav.back = true,
                            KEY_BACKSPACE => {
                                if !ui.handle_backspace() && !typing && ev.repeat == 0 {
                                    nav.back = true;
                                }
                            }
                            native_keys::KEY_TAB if ev.repeat == 0 => nav.rb = true,
                            _ if typing && ev.char_code >= 32 && ev.char_code <= 126 => {
                                if let Some(ch) = char::from_u32(ev.char_code) {
                                    ui.handle_text_char(ch);
                                }
                            }
                            KEY_W if !typing => nav.up = true,
                            KEY_S if !typing => nav.down = true,
                            native_keys::KEY_A if !typing => nav.left = true,
                            native_keys::KEY_D if !typing => nav.right = true,
                            KEY_SPACE if !typing && ev.repeat == 0 => nav.confirm = true,
                            native_keys::KEY_X if !typing && ev.repeat == 0 => nav.x = true,
                            native_keys::KEY_Y if !typing && ev.repeat == 0 => nav.y = true,
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            let pad_nav = input_mgr.poll_menu_nav_edges();
            nav.up |= pad_nav.up;
            nav.down |= pad_nav.down;
            nav.left |= pad_nav.left;
            nav.right |= pad_nav.right;
            nav.confirm |= pad_nav.confirm;
            nav.back |= pad_nav.back;
            nav.x |= pad_nav.x;
            nav.y |= pad_nav.y;
            nav.lb |= pad_nav.lb;
            nav.rb |= pad_nav.rb;
        }

        if matches!(action, CloudUiAction::None) && nav.any() {
            action = ui.handle_nav(nav);
        }
        for fb in ui.drain_feedback() {
            emit_ui_feedback(fb, audio_engine, input_mgr);
        }

        if let Some(open_osk) = ui.take_keyboard_request() {
            #[cfg(target_os = "linux")]
            {
                unsafe {
                    if open_osk {
                        sdl2::sys::SDL_StartTextInput();
                    } else {
                        sdl2::sys::SDL_StopTextInput();
                    }
                }
                if open_osk
                    && (std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some()
                        || std::env::var_os("SteamDeck").is_some()
                        || std::env::var_os("STEAM_DECK").is_some())
                    && let Ok(mut child) = std::process::Command::new("xdg-open")
                        .arg("steam://open/keyboard")
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn()
                {
                    let _ = thread::Builder::new()
                        .name("xstream-osk-reap".into())
                        .spawn(move || {
                            let _ = child.wait();
                        });
                }
            }
            #[cfg(target_os = "android")]
            {
                crate::input::android_input::set_virtual_keyboard_visible(open_osk);
            }
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            {
                let _ = open_osk;
            }
        }

        match action {
            CloudUiAction::None => {}
            CloudUiAction::LaunchCloudGame(game) => {
                return (rt, CloudScreenOutcome::LaunchCloudGame(game));
            }
            CloudUiAction::LaunchRemotePlay => {
                return (rt, CloudScreenOutcome::LaunchRemotePlay);
            }
            CloudUiAction::BackToBootMenu => {
                return (rt, CloudScreenOutcome::BackToBootMenu);
            }
            CloudUiAction::QuitApp => {
                return (rt, CloudScreenOutcome::QuitApp);
            }
        }

        while let Some(pev) = power_monitor.try_recv() {
            if let PowerEvent::GoingToSleep(ack) = pev {
                let _ = ack.send(());
            }
        }
    }
}

fn prepare_cloud_game_session(
    opts: &PlayOptions,
    boot_ctx: &BootSessionContext,
    game: &CloudGame,
    boot_console: &mut BootConsole,
) -> Result<(XHomeClient, SessionRunConfig)> {
    let creds = boot_ctx
        .xcloud_creds
        .as_ref()
        .ok_or_else(|| anyhow!("Missing xCloud credentials"))?;
    let (base_uri, gs_token, tier_label) = if game.use_f2p_offering
        && let (Some(u), Some(t)) = (&creds.f2p_base_uri, &creds.f2p_gs_token)
    {
        (u.clone(), t.clone(), "Free-to-Play Cloud")
    } else if boot_ctx
        .cached_cloud_catalog
        .as_ref()
        .is_some_and(|c| c.has_gamepass_sub)
    {
        (creds.base_uri.clone(), creds.gs_token.clone(), creds.tier.label())
    } else {
        (creds.base_uri.clone(), creds.gs_token.clone(), "Xbox Cloud")
    };
    let client = XHomeClient::new(base_uri, gs_token, opts.session.resolution)?;

    let mut cfg = opts.session.clone();
    cfg.server_id.clear();
    cfg.cloud_title_id = Some(game.title_id.clone());
    cfg.fallback_regions = creds.fallback_regions.clone();
    cfg.msa_refresh_token = creds.msa_refresh_token.clone();
    cfg.console_name = game.title.clone();
    cfg.strict_lan = false;
    cfg.quiet_live_stdout = true;

    boot_console.reset(
        format!("XSTREAM BIOS v{} // XCLOUD STREAM", env!("CARGO_PKG_VERSION")),
        &creds.region_name,
    );
    boot_console.push_line(
        BootLogLevel::Ok,
        format!("Launching {} ({tier_label})", game.title),
    );
    boot_console.set_busy(Some("Requesting Xbox Cloud Gaming blade...".into()));
    boot_console.set_footer_left("[B / ESC] CANCEL -> CLOUD UI");

    Ok((client, cfg))
}

#[allow(clippy::too_many_arguments)]
fn prepare_home_console_with_bios(
    mut rt: tokio::runtime::Runtime,
    opts: &PlayOptions,
    boot_ctx: &BootSessionContext,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    boot_console: &mut BootConsole,
    route_badge: &str,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> BootFlowOutcome {
    loop {
        let (status_tx, status_rx) = std_mpsc::channel::<BootStatusEvent>();
        let (done_tx, done_rx) =
            std_mpsc::channel::<(tokio::runtime::Runtime, Result<(XHomeClient, String, String)>)>();
        let ctx = opts.reconnect.clone();
        let res_profile = opts.session.resolution;
        let cached_creds = boot_ctx.xhome_creds.clone();
        let cached_consoles = boot_ctx.consoles.clone();

        let join_handle = thread::Builder::new()
            .name("xstream-home-prep".into())
            .spawn(move || {
                let outcome = rt.block_on(try_prepare_home_console(
                    &ctx,
                    res_profile,
                    cached_creds,
                    cached_consoles,
                    &status_tx,
                ));
                let _ = done_tx.send((rt, outcome));
            });
        if join_handle.is_err() {
            return BootFlowOutcome::QuitApp;
        }

        let (returned_rt, outcome) = loop {
            while let Ok(sev) = status_rx.try_recv() {
                boot_console.apply_event(sev);
            }
            if boot_console.tick_and_render_if_needed(false) {
                present_boot_screen(
                    boot_console,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
            if let Ok(res) = done_rx.try_recv() {
                while let Ok(sev) = status_rx.try_recv() {
                    boot_console.apply_event(sev);
                }
                break res;
            }
            if !pump_banner_events(
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                50,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
            ) {
                return BootFlowOutcome::QuitApp;
            }
        };
        if let Ok(h) = join_handle {
            let _ = h.join();
        }
        rt = returned_rt;

        match outcome {
            Ok((xhome, server_id, console_name)) => {
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    );
                }
                let is_home_lan_hint = boot_ctx
                    .consoles
                    .iter()
                    .find(|c| c.server_id.eq_ignore_ascii_case(&server_id))
                    .map(|c| !c.out_of_home_warning)
                    .unwrap_or(opts.session.strict_lan);
                let mut session_cfg = opts.session.clone();
                session_cfg.server_id = server_id;
                session_cfg.cloud_title_id = None;
                session_cfg.fallback_regions.clear();
                session_cfg.msa_refresh_token = None;
                session_cfg.console_name = console_name;
                session_cfg.is_home_lan_hint = is_home_lan_hint;
                session_cfg.quiet_live_stdout = true;
                return BootFlowOutcome::StartSession {
                    rt,
                    xhome,
                    session_cfg,
                };
            }
            Err(err) => {
                let err_line = format!("{err:#}");
                eprintln!("[ERROR] {err_line}");
                boot_console.push_line(BootLogLevel::Fail, err_line);
                boot_console.set_busy(None);
                boot_console.set_footer_left("[A / ENTER] RETRY  |  [B / ESC] EXIT");
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    );
                }
                if !wait_retry_or_exit(
                    event_pump,
                    power_monitor,
                    focus_guards,
                    input_mgr,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                ) {
                    return BootFlowOutcome::QuitApp;
                }
                boot_console.reset(
                    format!("XSTREAM BIOS v{} // RETRYING", env!("CARGO_PKG_VERSION")),
                    route_badge,
                );
                boot_console.set_busy(Some("Retrying Xbox console connection...".into()));
            }
        }
    }
}

async fn try_probe_boot_capabilities(
    ctx: &ReconnectContext,
    res_profile: crate::xhome::ResolutionProfile,
    status_tx: &std_mpsc::Sender<BootStatusEvent>,
) -> Result<(BootCapabilities, Vec<RemoteConsole>)> {
    let _ = status_tx.send(BootStatusEvent::Busy(
        "Authenticating Xbox Live & checking Remote Play / xCloud...".into(),
    ));
    let auth = AuthClient::new()?;
    let caps = auth
        .probe_boot_capabilities(&ctx.token_path, ctx.region.as_deref(), true)
        .await?;

    let mut consoles = Vec::new();
    if let Some(ref xhome_creds) = caps.xhome {
        let _ = status_tx.send(BootStatusEvent::Busy(
            "Discovering paired Xbox consoles...".into(),
        ));
        if let Ok(xhome) = XHomeClient::new(
            xhome_creds.base_uri.clone(),
            xhome_creds.gs_token.clone(),
            res_profile,
        ) {
            match xhome.list_consoles().await {
                Ok(list) => consoles = list,
                Err(e) => {
                    debug!("Could not list xHome consoles during boot probe: {e:#}");
                }
            }
        }
    }

    if let Some(first) = consoles.first() {
        let _ = status_tx.send(BootStatusEvent::Line {
            level: BootLogLevel::Ok,
            text: format!(
                "Remote Play: {} (Power: {}, {} console(s))",
                first.device_name,
                first.power_state,
                consoles.len()
            ),
        });
    } else {
        let _ = status_tx.send(BootStatusEvent::Line {
            level: BootLogLevel::Info,
            text: "Remote Play: No paired Xbox consoles found".into(),
        });
    }

    if let Some(ref xc) = caps.xcloud {
        let _ = status_tx.send(BootStatusEvent::Line {
            level: BootLogLevel::Ok,
            text: format!("xCloud: {} (Region: {})", xc.tier.label(), xc.region_name),
        });
    } else {
        let _ = status_tx.send(BootStatusEvent::Line {
            level: BootLogLevel::Info,
            text: "xCloud: Unavailable on this account/region".into(),
        });
    }

    if consoles.is_empty() && caps.xcloud.is_none() {
        anyhow::bail!(
            "No paired Xbox consoles and no Xbox Cloud Gaming access found on this Microsoft account."
        );
    }

    Ok((caps, consoles))
}

async fn try_prepare_home_console(
    ctx: &ReconnectContext,
    res_profile: crate::xhome::ResolutionProfile,
    cached_creds: Option<XHomeCredentials>,
    cached_consoles: Vec<RemoteConsole>,
    status_tx: &std_mpsc::Sender<BootStatusEvent>,
) -> Result<(XHomeClient, String, String)> {
    let creds = match cached_creds {
        Some(c) => c,
        None => {
            let auth = AuthClient::new()?;
            auth.ensure_xhome_credentials(&ctx.token_path, ctx.region.as_deref())
                .await?
        }
    };
    let xhome = XHomeClient::new(creds.base_uri, creds.gs_token, res_profile)?;
    let consoles = if !cached_consoles.is_empty() {
        cached_consoles
    } else {
        xhome.list_consoles().await?
    };

    let chosen = if let Some(query) = ctx.console_query.as_deref() {
        consoles
            .iter()
            .find(|c| {
                c.server_id.eq_ignore_ascii_case(query)
                    || c.device_name.eq_ignore_ascii_case(query)
            })
            .ok_or_else(|| {
                anyhow!(
                    "Console `{query}` not found. Run `xstream consoles` to list paired consoles."
                )
            })?
            .clone()
    } else {
        consoles
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("No paired Xbox consoles found on your account."))?
    };

    if let Some(ip) = ctx.wake_ip {
        let _ = status_tx.send(BootStatusEvent::Busy(format!(
            "Sending Wake-on-Xbox UDP 5050 -> {ip}..."
        )));
        let awake = wake_console(ip, &chosen.server_id, 5, Duration::from_millis(400))
            .await
            .map_err(|e| anyhow!("Wake-on-Xbox failed: {e}"))?;
        let _ = status_tx.send(BootStatusEvent::Step {
            level: if awake {
                BootLogLevel::Ok
            } else {
                BootLogLevel::Info
            },
            done: if awake {
                format!("Xbox at {ip} responded to LAN ping")
            } else {
                format!("Wake packets sent to {ip} (proceeding...)")
            },
            next_busy: Some("Initializing WebRTC engine...".into()),
        });
    } else if chosen.power_state.eq_ignore_ascii_case("Off") {
        anyhow::bail!(
            "Console `{}` reports powerState=Off. Power it on or save --wake-ip <XBOX_LAN_IP>.",
            chosen.device_name
        );
    } else {
        let _ = status_tx.send(BootStatusEvent::Busy(
            "Initializing WebRTC engine...".into(),
        ));
    }

    Ok((xhome, chosen.server_id, chosen.device_name))
}

/// Idles with ~0% CPU while the Steam Deck is asleep. Returns `true` when woken (via
/// `systemd-logind` `PrepareForSleep(false)`, `CLOCK_BOOTTIME` jump, or manual A/Enter),
/// or `false` if the user quits.
fn wait_for_wake(
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    input_mgr: &mut InputManager,
    suspend_clock: &mut SuspendClockDetector,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
) -> bool {
    suspend_clock.reset();
    loop {
        #[cfg(not(any(target_os = "macos", target_os = "android")))]
        {
            if let Some(ev) = event_pump.wait_event_timeout(200) {
                for e in std::iter::once(ev).chain(event_pump.poll_iter()) {
                    input_mgr.handle_hotplug_event(&e);
                    match e {
                        Event::Quit { .. }
                        | Event::Window {
                            win_event: sdl2::event::WindowEvent::Close,
                            ..
                        }
                        | Event::KeyDown {
                            keycode: Some(Keycode::Escape),
                            ..
                        }
                        | Event::ControllerButtonDown {
                            button: SdlButton::B,
                            ..
                        } => return false,
                        Event::KeyDown {
                            keycode: Some(Keycode::Return | Keycode::Space),
                            ..
                        }
                        | Event::ControllerButtonDown {
                            button: SdlButton::A,
                            ..
                        } => return true,
                        Event::Window {
                            win_event:
                                sdl2::event::WindowEvent::Resized(_, _)
                                | sdl2::event::WindowEvent::SizeChanged(_, _),
                            ..
                        } => {
                            #[cfg(target_os = "linux")]
                            if let Some(vk) = vulkan_presenter.as_mut() {
                                vk.on_resize();
                            }
                            let _ = sdl_presenter;
                        }
                        _ => {}
                    }
                }
            }
        }
        #[cfg(any(target_os = "macos", target_os = "android"))]
        {
            if let Some(DesktopPresenter::Native(native)) = sdl_presenter {
                native.wait_events(200, &mut event_pump.scratch);
            } else {
                thread::sleep(Duration::from_millis(100));
                event_pump.scratch.clear();
            }
            for ev in event_pump.scratch.iter() {
                if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                    || (ev.kind == WIN_EVENT_KEY_DOWN && ev.key == KEY_ESCAPE)
                {
                    return false;
                }
                if ev.kind == WIN_EVENT_KEY_DOWN && matches!(ev.key, KEY_RETURN | KEY_SPACE) {
                    return true;
                }
            }
            let (a_edge, b_edge) = input_mgr.poll_modal_pad_edges();
            if b_edge {
                return false;
            }
            if a_edge {
                return true;
            }
        }

        while let Some(pev) = power_monitor.try_recv() {
            match pev {
                PowerEvent::WokeUp => return true,
                PowerEvent::GoingToSleep(ack) => {
                    let _ = ack.send(());
                }
            }
        }

        if suspend_clock.check_sleep_jump_ms(2_000).is_some() {
            return true;
        }
    }
}

enum ReconnectOutcome {
    Reconnected {
        rt: tokio::runtime::Runtime,
        xhome: XHomeClient,
        server_id: String,
        console_name: String,
    },
    UserCancelled,
}

#[allow(clippy::too_many_arguments)]
fn wait_for_wifi_and_reconnect(
    mut rt: tokio::runtime::Runtime,
    opts: &PlayOptions,
    prev_cfg: &SessionRunConfig,
    last_xbox_ip: Option<Ipv4Addr>,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    boot_console: &mut BootConsole,
    route_badge: &str,
    banner_title: &str,
    banner_reason: &str,
    skip_dhcp_settle: bool,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> ReconnectOutcome {
    loop {
        boot_console.reset(
            format!(
                "XSTREAM BIOS v{} // {banner_title}",
                env!("CARGO_PKG_VERSION")
            ),
            route_badge,
        );
        boot_console.push_line(BootLogLevel::Ok, banner_reason);

        // Phase 1: Wait up to 20s for Wi-Fi / LAN IPv4 interface to re-associate after resume
        let wifi_deadline = Instant::now() + Duration::from_secs(20);
        let mut wifi_ready_iface: Option<String> = None;
        while Instant::now() < wifi_deadline {
            let rem = wifi_deadline
                .saturating_duration_since(Instant::now())
                .as_secs();
            boot_console.set_busy(Some(format!("Waiting for Wi-Fi / LAN route ({rem}s)...")));
            if boot_console.tick_and_render_if_needed(false) {
                present_boot_screen(
                    boot_console,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
            if let Ok(ifaces) = discover_local_ipv4_interfaces()
                && let Some(iface) = ifaces.iter().find(|i| !i.is_likely_virtual)
            {
                wifi_ready_iface = Some(format!("{} {}", iface.name, iface.ip));
                break;
            }
            if !pump_banner_events(
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                80,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
            ) {
                return ReconnectOutcome::UserCancelled;
            }
        }

        if let Some(ref iface_desc) = wifi_ready_iface {
            boot_console.push_line(
                BootLogLevel::Ok,
                format!("Network interface online: {iface_desc}"),
            );
            if !skip_dhcp_settle {
                boot_console.set_busy(Some("Settling DHCP / default route...".into()));
                // Brief 600 ms settle beat for SteamOS DHCP / DNS / default gateway after link-up
                let settle_until = Instant::now() + Duration::from_millis(600);
                while Instant::now() < settle_until {
                    if boot_console.tick_and_render_if_needed(false) {
                        present_boot_screen(
                            boot_console,
                            #[cfg(target_os = "linux")]
                            vulkan_presenter,
                            sdl_presenter,
                            sdl_tex_cache,
                        );
                    }
                    if !pump_banner_events(
                        event_pump,
                        power_monitor,
                        focus_guards,
                        input_mgr,
                        60,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                    ) {
                        return ReconnectOutcome::UserCancelled;
                    }
                }
            }
        } else {
            boot_console.push_line(
                BootLogLevel::Warn,
                "Wi-Fi link wait timed out; attempting reconnect anyway...",
            );
        }

        // Phase 2: Refresh tokens, optionally wake Xbox if it nodded off, and resolve console
        boot_console.set_busy(Some(format!(
            "Refreshing auth & waking {}...",
            prev_cfg.console_name
        )));
        if boot_console.tick_and_render_if_needed(true) {
            present_boot_screen(
                boot_console,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
                sdl_tex_cache,
            );
        }

        let (done_tx, done_rx) =
            std_mpsc::channel::<(tokio::runtime::Runtime, Result<(XHomeClient, String, String)>)>();
        let (status_tx, status_rx) = std_mpsc::channel::<BootStatusEvent>();
        let reconnect_ctx = opts.reconnect.clone();
        let res_profile = prev_cfg.resolution;
        let prev_server_id = prev_cfg.server_id.clone();
        let prev_console_name = prev_cfg.console_name.clone();
        let is_cloud_session = prev_cfg.cloud_title_id.is_some();
        let wake_target = if is_cloud_session {
            None
        } else {
            reconnect_ctx.wake_ip.or(last_xbox_ip)
        };

        let join_handle = thread::Builder::new()
            .name("xstream-reconnect".into())
            .spawn(move || {
                let outcome = rt.block_on(async {
                    if let Some(ip) = wake_target {
                        let _ = status_tx.send(BootStatusEvent::Busy(format!(
                            "Sending Wake-on-Xbox -> {ip}:5050..."
                        )));
                        let _ = wake_console(ip, &prev_server_id, 2, Duration::from_millis(200))
                            .await;
                    }
                    let mut last_err = anyhow!("Reconnect failed");
                    for attempt in 1..=5u32 {
                        let _ = status_tx.send(BootStatusEvent::Busy(if is_cloud_session {
                            format!("Refreshing xCloud tokens (attempt {attempt}/5)...")
                        } else {
                            format!("Refreshing xHome tokens (attempt {attempt}/5)...")
                        }));
                        match try_resolve_after_wake(
                            &reconnect_ctx,
                            res_profile,
                            is_cloud_session,
                            &prev_server_id,
                            &prev_console_name,
                            wake_target,
                        )
                        .await
                        {
                            Ok(ok) => return Ok(ok),
                            Err(e) => {
                                warn!("[POWER] Wake reconnect attempt {attempt}/5 failed: {e:#}");
                                let _ = status_tx.send(BootStatusEvent::Line {
                                    level: BootLogLevel::Warn,
                                    text: format!("Attempt {attempt}/5 failed: {e}"),
                                });
                                last_err = e;
                                if attempt < 5 {
                                    tokio::time::sleep(Duration::from_millis(
                                        1200 * u64::from(attempt),
                                    ))
                                    .await;
                                }
                            }
                        }
                    }
                    Err(last_err)
                });
                let _ = done_tx.send((rt, outcome));
            });

        if join_handle.is_err() {
            return ReconnectOutcome::UserCancelled;
        }

        let (returned_rt, outcome) = loop {
            while let Ok(sev) = status_rx.try_recv() {
                boot_console.apply_event(sev);
            }
            if boot_console.tick_and_render_if_needed(false) {
                present_boot_screen(
                    boot_console,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                    sdl_tex_cache,
                );
            }
            if let Ok(res) = done_rx.try_recv() {
                while let Ok(sev) = status_rx.try_recv() {
                    boot_console.apply_event(sev);
                }
                break res;
            }
            if !pump_banner_events(
                event_pump,
                power_monitor,
                focus_guards,
                input_mgr,
                60,
                #[cfg(target_os = "linux")]
                vulkan_presenter,
                sdl_presenter,
            ) {
                return ReconnectOutcome::UserCancelled;
            }
        };
        if let Ok(h) = join_handle {
            let _ = h.join();
        }
        rt = returned_rt;

        match outcome {
            Ok((xhome, server_id, console_name)) => {
                println!("[POWER] Reconnected cleanly to {console_name}!");
                boot_console.push_line(
                    BootLogLevel::Ok,
                    format!("Auth & console ready: {console_name}"),
                );
                boot_console.set_busy(Some("Re-initializing WebRTC session...".into()));
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    );
                }
                return ReconnectOutcome::Reconnected {
                    rt,
                    xhome,
                    server_id,
                    console_name,
                };
            }
            Err(err) => {
                let err_line = format!("{err:#}");
                boot_console.push_line(BootLogLevel::Fail, format!("Reconnect failed: {err_line}"));
                boot_console.set_busy(None);
                boot_console.set_footer_left("[A / ENTER] RETRY  |  [B / ESC] EXIT");
                if boot_console.tick_and_render_if_needed(true) {
                    present_boot_screen(
                        boot_console,
                        #[cfg(target_os = "linux")]
                        vulkan_presenter,
                        sdl_presenter,
                        sdl_tex_cache,
                    );
                }
                if !wait_retry_or_exit(
                    event_pump,
                    power_monitor,
                    focus_guards,
                    input_mgr,
                    #[cfg(target_os = "linux")]
                    vulkan_presenter,
                    sdl_presenter,
                ) {
                    return ReconnectOutcome::UserCancelled;
                }
            }
        }
    }
}

/// Pumps window & controller events during status-banner waits. Returns `false` if the user wants to quit.
fn pump_banner_events(
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    timeout_ms: u32,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
) -> bool {
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    {
        let _ = sdl_presenter;
        if let Some(ev) = event_pump.wait_event_timeout(timeout_ms) {
            for e in std::iter::once(ev).chain(event_pump.poll_iter()) {
                update_window_focus_from_event(&e, focus_guards);
                input_mgr.handle_hotplug_event(&e);
                match e {
                    Event::Quit { .. }
                    | Event::Window {
                        win_event: sdl2::event::WindowEvent::Close,
                        ..
                    }
                    | Event::KeyDown {
                        keycode: Some(Keycode::Escape),
                        ..
                    }
                    | Event::ControllerButtonDown {
                        button: SdlButton::B,
                        ..
                    } => return false,
                    Event::Window {
                        win_event:
                            sdl2::event::WindowEvent::Resized(_, _)
                            | sdl2::event::WindowEvent::SizeChanged(_, _),
                        ..
                    } => {
                        #[cfg(target_os = "linux")]
                        if let Some(vk) = vulkan_presenter.as_mut() {
                            vk.on_resize();
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    #[cfg(any(target_os = "macos", target_os = "android"))]
    {
        if let Some(DesktopPresenter::Native(native)) = sdl_presenter {
            native.wait_events(timeout_ms, &mut event_pump.scratch);
        } else {
            thread::sleep(Duration::from_millis(u64::from(timeout_ms).min(50)));
            event_pump.scratch.clear();
        }
        for ev in event_pump.scratch.iter() {
            update_macos_focus_from_event(ev, focus_guards);
            if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                || (ev.kind == WIN_EVENT_KEY_DOWN && ev.key == KEY_ESCAPE)
            {
                return false;
            }
        }
        let (_, b_edge) = input_mgr.poll_modal_pad_edges();
        if b_edge {
            return false;
        }
    }
    while let Some(pev) = power_monitor.try_recv() {
        if let PowerEvent::GoingToSleep(ack) = pev {
            let _ = ack.send(());
        }
    }
    true
}

async fn try_resolve_after_wake(
    ctx: &ReconnectContext,
    res_profile: crate::xhome::ResolutionProfile,
    is_cloud_session: bool,
    prev_server_id: &str,
    prev_console_name: &str,
    wake_target: Option<Ipv4Addr>,
) -> Result<(XHomeClient, String, String)> {
    let auth = AuthClient::new()?;
    if is_cloud_session {
        let creds = auth
            .ensure_xcloud_credentials(&ctx.token_path, ctx.region.as_deref())
            .await?;
        let xcloud = XHomeClient::new(creds.base_uri, creds.gs_token, res_profile)?;
        return Ok((xcloud, String::new(), prev_console_name.to_string()));
    }
    let creds = auth
        .ensure_xhome_credentials(&ctx.token_path, ctx.region.as_deref())
        .await?;
    let xhome = XHomeClient::new(creds.base_uri, creds.gs_token, res_profile)?;
    let consoles = xhome.list_consoles().await?;
    let chosen = consoles
        .iter()
        .find(|c| c.server_id.eq_ignore_ascii_case(prev_server_id))
        .or_else(|| {
            ctx.console_query.as_deref().and_then(|q| {
                consoles
                    .iter()
                    .find(|c| c.server_id.eq_ignore_ascii_case(q) || c.device_name.eq_ignore_ascii_case(q))
            })
        })
        .or_else(|| consoles.first())
        .ok_or_else(|| anyhow!("No paired Xbox consoles found after wake"))?
        .clone();

    if chosen.power_state.eq_ignore_ascii_case("Off") {
        if let Some(ip) = wake_target {
            let _ = wake_console(ip, &chosen.server_id, 5, Duration::from_millis(350)).await;
            tokio::time::sleep(Duration::from_secs(2)).await;
        } else {
            return Err(anyhow!(
                "Xbox `{}` is Off (save --wake-ip to auto-wake)",
                chosen.device_name
            ));
        }
    }

    Ok((xhome, chosen.server_id, chosen.device_name))
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
#[allow(clippy::too_many_arguments)]
fn process_event(
    ev: &Event,
    exit_reason: &mut Option<SessionLoopExit>,
    boot_screen_active: bool,
    cancel_returns_to_cloud: bool,
    hud_visible: &mut bool,
    hud_needs_redraw: &mut bool,
    hud_needs_present: &mut bool,
    quick_menu_open: &mut bool,
    quick_menu_sel: &mut usize,
    quick_menu_dirty: &mut bool,
    input_mgr: &mut InputManager,
    latest_changed_frame: &mut Option<GamepadInputFrame>,
    cmd_tx: &tokio_mpsc::UnboundedSender<InputCommand>,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
) {
    if ev.is_user_event() {
        if ev.as_user_event_type::<SessionEndedWake>().is_some() && exit_reason.is_none() {
            *exit_reason = Some(SessionLoopExit::SessionEnded);
        }
        return;
    }

    // While the retro BIOS boot screen is visible (before frame #1), B / Esc cancels cleanly!
    if boot_screen_active
        && matches!(
            ev,
            Event::KeyDown {
                keycode: Some(Keycode::Escape),
                ..
            } | Event::ControllerButtonDown {
                button: SdlButton::B,
                ..
            }
        )
    {
        *exit_reason = Some(if cancel_returns_to_cloud {
            SessionLoopExit::ReturnToCloudUi
        } else {
            SessionLoopExit::UserQuit
        });
        return;
    }

    let (action, changed_frame) = input_mgr.handle_sdl_event(ev);
    if let Some(frame) = changed_frame {
        *latest_changed_frame = Some(frame);
    }

    match action {
        AppAction::None => {}
        AppAction::Quit => {
            *exit_reason = Some(SessionLoopExit::UserQuit);
        }
        AppAction::ToggleHud => {
            *hud_visible = !*hud_visible;
            if *hud_visible {
                *hud_needs_redraw = true;
            }
            *hud_needs_present = true;
            println!(
                "[HUD] Telemetry overlay {}",
                if *hud_visible { "ON" } else { "OFF" }
            );
        }
        AppAction::OpenQuickMenu => {
            *quick_menu_open = true;
            *quick_menu_sel = 0;
            *quick_menu_dirty = true;
            input_mgr.reset_menu_nav();
            *latest_changed_frame = Some(GamepadInputFrame::neutral(0));
        }
        AppAction::ToggleFullscreen => {
            #[cfg(target_os = "linux")]
            if let Some(vk) = vulkan_presenter.as_mut() {
                let _ = vk.toggle_fullscreen();
            }
            if let Some(pres) = sdl_presenter.as_mut() {
                let _ = pres.toggle_fullscreen();
            }
        }
        AppAction::RequestKeyframe => {
            let _ = cmd_tx.send(InputCommand::RequestKeyframe);
        }
        AppAction::WindowResized(_, _) => {
            #[cfg(target_os = "linux")]
            if let Some(vk) = vulkan_presenter.as_mut() {
                vk.on_resize();
            }
        }
    }
}

fn default_window_size((stream_w, stream_h): (u32, u32)) -> (u32, u32) {
    if stream_w >= 1920 {
        (1280, 720)
    } else {
        (stream_w.max(640), stream_h.max(360))
    }
}
