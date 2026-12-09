use crate::audio::AudioEngine;
use crate::auth::AuthClient;
use crate::awdl::AwdlSuppressor;
use crate::diagnose::{
    FlightEvent, SessionDiagnostics, SessionFlightHeader, SessionFlightRecorder,
};
use crate::input::{AppAction, InputManager};
use crate::platform::{self, StreamingActivityGuard, ThreadRole};
use crate::power::{PowerEvent, PowerMonitor, SuspendClockDetector};
use crate::protocol::input::GamepadInputFrame;
use crate::render::hud::{
    BootConsole, BootLogLevel, BootStatusEvent, HudCanvas, HudSnapshot, SystemPowerReading,
    read_system_power_status,
};
#[cfg(target_os = "macos")]
use crate::input::macos_gc::{KEY_ESCAPE, KEY_RETURN, KEY_SPACE};
#[cfg(target_os = "macos")]
use crate::render::metal_macos::{
    MetalMacosPresenter, RawMacosWinEvent, WIN_EVENT_CLOSE, WIN_EVENT_FOCUS_GAINED,
    WIN_EVENT_FOCUS_LOST, WIN_EVENT_KEY_DOWN, WIN_EVENT_MINIMIZED, WIN_EVENT_QUIT,
    wake_macos_window,
};
#[cfg(not(target_os = "macos"))]
use crate::render::sdl_presenter::{SdlPresenter, SdlTextureCache};
#[cfg(target_os = "linux")]
use crate::render::vulkan_linux::{VulkanLinuxPresenter, VulkanPresentTimings};
use crate::render::{PresentModePref, RenderConfig};
#[cfg(target_os = "linux")]
use crate::video::decoder::DecodeBackend;
use crate::video::decoder::{DecodedFrame, VideoDecoder};
use crate::video::depacketizer::VideoAccessUnit;
use crate::video::mailbox::FrameMailbox;
use crate::webrtc::lan::discover_local_ipv4_interfaces;
use crate::webrtc::{
    InputCommand, LiveSessionTelemetry, MediaSinks, SessionEndKind, SessionRunConfig,
    run_streaming_session,
};
use crate::xhome::XHomeClient;
use crate::xhome::wake::wake_console;
use anyhow::{Result, anyhow};
#[cfg(not(target_os = "macos"))]
use sdl2::controller::Button as SdlButton;
#[cfg(not(target_os = "macos"))]
use sdl2::event::Event;
#[cfg(not(target_os = "macos"))]
use sdl2::keyboard::Keycode;
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tokio_mpsc;
use tokio::sync::oneshot;
use tracing::{debug, info, warn};

/// Zero-sized custom SDL2 event pushed when the background WebRTC session terminates.
#[cfg(not(target_os = "macos"))]
struct SessionEndedWake;
/// Zero-sized custom SDL2 event pushed when OS suspend/resume (`systemd-logind`) fires.
#[cfg(not(target_os = "macos"))]
struct PowerEventWake;

#[cfg(not(target_os = "macos"))]
type PlatformEventPump = sdl2::EventPump;

#[cfg(target_os = "macos")]
struct PlatformEventPump {
    session_ended: Arc<AtomicBool>,
    scratch: Vec<RawMacosWinEvent>,
}

#[cfg(target_os = "macos")]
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

#[derive(Debug, Clone)]
pub struct PlayOptions {
    pub session: SessionRunConfig,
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
    pub suppress_awdl: bool,
    pub enable_session_log: bool,
    pub reconnect: ReconnectContext,
}

enum DesktopPresenter {
    #[cfg(not(target_os = "macos"))]
    Sdl(SdlPresenter),
    #[cfg(target_os = "macos")]
    Metal(MetalMacosPresenter),
}

impl DesktopPresenter {
    fn backend_label(&self) -> &str {
        match self {
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(p) => p.backend_label(),
            #[cfg(target_os = "macos")]
            Self::Metal(p) => p.backend_label(),
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn sdl_texture_creator(
        &self,
    ) -> Option<sdl2::render::TextureCreator<sdl2::video::WindowContext>> {
        match self {
            Self::Sdl(p) => Some(p.texture_creator()),
        }
    }

    fn set_window_title(&mut self, title: &str) {
        match self {
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(p) => p.set_window_title(title),
            #[cfg(target_os = "macos")]
            Self::Metal(p) => p.set_window_title(title),
        }
    }

    fn toggle_fullscreen(&mut self) -> Result<bool> {
        match self {
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(p) => p.toggle_fullscreen(),
            #[cfg(target_os = "macos")]
            Self::Metal(p) => p.toggle_fullscreen(),
        }
    }

    fn release_boot_texture(&mut self, sdl_cache: &mut Option<SdlTextureCache<'_>>) {
        match self {
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(_) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    cache.release_boot_texture();
                }
            }
            #[cfg(target_os = "macos")]
            Self::Metal(p) => {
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
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_boot_screen(cache, rgba)?;
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Self::Metal(p) => {
                let _ = sdl_cache;
                p.present_boot_screen(rgba)
            }
        }
    }

    fn present_frame(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<u64> {
        match self {
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_frame(cache, frame, hud_overlay)?;
                    Ok(p.last_present_us)
                } else {
                    Ok(0)
                }
            }
            #[cfg(target_os = "macos")]
            Self::Metal(p) => {
                let _ = sdl_cache;
                p.present_frame(frame, hud_overlay)?;
                Ok(p.last_present_us)
            }
        }
    }

    fn present_cached_hud(
        &mut self,
        sdl_cache: &mut Option<SdlTextureCache<'_>>,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        match self {
            #[cfg(not(target_os = "macos"))]
            Self::Sdl(p) => {
                if let Some(cache) = sdl_cache.as_mut() {
                    p.present_cached_hud(cache, hud_overlay)?;
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            Self::Metal(p) => {
                let _ = sdl_cache;
                p.present_cached_hud(hud_overlay)
            }
        }
    }
}

enum SessionLoopExit {
    UserQuit,
    SessionEnded,
    StreamStalled,
    GoingToSleep(oneshot::Sender<()>),
    WokeFromSleep,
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
    #[cfg(not(target_os = "macos"))]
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

        let power_wake_sender = event_subsys.event_sender();
        let power_monitor = PowerMonitor::start(move || {
            let _ = power_wake_sender.push_custom_event(PowerEventWake);
        });
        (sdl, video_subsys, event_subsys, controller_subsys, power_monitor)
    };

    #[cfg(target_os = "macos")]
    let power_monitor = PowerMonitor::start(wake_macos_window);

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

    // 2. Open audio subsystem once; AudioEngine itself is started per-connection so audio is
    //    torn down cleanly before OS sleep and reopened fresh on wake.
    #[cfg(not(target_os = "macos"))]
    let audio_subsys = if opts.enable_audio {
        Some(
            sdl.audio()
                .map_err(|e| anyhow!("SDL2 audio subsystem init failed: {e}"))?,
        )
    } else {
        None
    };
    #[cfg(not(target_os = "macos"))]
    let mut initial_audio_engine = audio_subsys
        .as_ref()
        .and_then(|subsys| match AudioEngine::start(subsys, opts.audio_gain) {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("Audio output initialization failed ({e}); continuing with video only");
                None
            }
        });

    #[cfg(target_os = "macos")]
    let mut initial_audio_engine = if opts.enable_audio {
        match AudioEngine::start(opts.audio_gain) {
            Ok(engine) => Some(engine),
            Err(e) => {
                warn!("CoreAudio initialization failed ({e}); continuing with video only");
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

    #[cfg(target_os = "macos")]
    let mut sdl_presenter = {
        let _ = decode_backend;
        Some(DesktopPresenter::Metal(MetalMacosPresenter::new(&render_cfg)?))
    };

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let mut sdl_presenter = Some(DesktopPresenter::Sdl(SdlPresenter::new(
        &video_subsys,
        &render_cfg,
    )?));

    // 4. Initialize physical gamepad + rumble + keyboard input manager
    #[cfg(not(target_os = "macos"))]
    let mut input_mgr = InputManager::new(controller_subsys, opts.deadzone, opts.rumble_gain);
    #[cfg(target_os = "macos")]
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

    let controller_label = input_mgr
        .controller_name()
        .unwrap_or_else(|| "None detected yet (hot-plug ready; Keyboard active)".into());

    // 5. Persistent UI / Presenter / Boot Console state shared across startup & sleep/wake
    #[cfg(not(target_os = "macos"))]
    let sdl_tex_creator = sdl_presenter
        .as_ref()
        .and_then(DesktopPresenter::sdl_texture_creator);
    #[cfg(not(target_os = "macos"))]
    let mut sdl_tex_cache = sdl_tex_creator.as_ref().map(SdlTextureCache::new);
    #[cfg(target_os = "macos")]
    let mut sdl_tex_cache: Option<SdlTextureCache<'_>> = None;

    #[cfg(not(target_os = "macos"))]
    let mut event_pump = sdl
        .event_pump()
        .map_err(|e| anyhow!("SDL2 event_pump failed: {e}"))?;
    #[cfg(target_os = "macos")]
    let mut event_pump = PlatformEventPump {
        session_ended: Arc::new(AtomicBool::new(false)),
        scratch: Vec::with_capacity(64),
    };
    #[cfg(target_os = "macos")]
    input_mgr.set_wake_callback(Some(wake_macos_window));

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
    boot_console.set_busy(Some("Loading xHome credentials...".into()));
    if boot_console.tick_and_render_if_needed(true) {
        present_boot_screen(
            &boot_console,
            #[cfg(target_os = "linux")]
            &mut vulkan_presenter,
            &mut sdl_presenter,
            &mut sdl_tex_cache,
        );
    }

    // Resolve auth credentials, discover paired console, and send Wake-on-Xbox while the BIOS
    // terminal is already live and interactive on screen (zero pre-window black screen!).
    let (mut current_rt, mut current_xhome, resolved_server_id, resolved_console_name) =
        match resolve_initial_session_with_boot_console(
            rt,
            &opts,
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
            ReconnectOutcome::Reconnected {
                rt,
                xhome,
                server_id,
                console_name,
            } => (Some(rt), xhome, server_id, console_name),
            ReconnectOutcome::UserCancelled => {
                if focus_guards.awdl.is_active() {
        info!(
            "[AWDL] Restoring awdl0 on exit (suppressed {} wakeups during session)",
            focus_guards.awdl.suppression_count()
        );
    }
    drop(focus_guards);
    drop(power_monitor);
                drop(sdl_tex_cache);
                #[cfg(not(target_os = "macos"))]
                drop(sdl_tex_creator);
                drop(sdl_presenter);
                #[cfg(target_os = "linux")]
                drop(vulkan_presenter);
                return Ok(());
            }
        };

    let mut active_session_cfg = opts.session.clone();
    active_session_cfg.server_id = resolved_server_id;
    active_session_cfg.console_name = resolved_console_name;
    active_session_cfg.quiet_live_stdout = true;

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
    #[cfg(not(target_os = "macos"))]
    input_mgr.attach_all_available();
    #[cfg(target_os = "macos")]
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
    println!("  Audio Output: {audio_label}");
    println!("  Controller:   {controller_label}");
    if let Some(log_path) = flight_recorder.path() {
        println!("  Session Log:  {}", log_path.display());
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

    let mut hud_visible = opts.show_hud;
    let mut hud_canvas = HudCanvas::new();
    let mut last_xbox_ip: Option<Ipv4Addr> = opts.reconnect.wake_ip;
    let mut consecutive_auto_reconnects: u32 = 0;
    let final_net_res: Result<()>;

    'session_outer: loop {
        #[cfg(not(target_os = "macos"))]
        input_mgr.attach_all_available();
        #[cfg(target_os = "macos")]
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
        #[cfg(not(target_os = "macos"))]
        let mut audio_engine = match initial_audio_engine.take() {
            Some(eng) => Some(eng),
            None => audio_subsys
                .as_ref()
                .and_then(|subsys| match AudioEngine::start(subsys, opts.audio_gain) {
                    Ok(engine) => Some(engine),
                    Err(e) => {
                        warn!("Audio reopen after wake failed ({e}); continuing with video only");
                        None
                    }
                }),
        };
        #[cfg(target_os = "macos")]
        let mut audio_engine = match initial_audio_engine.take() {
            Some(eng) => Some(eng),
            None => if opts.enable_audio {
                match AudioEngine::start(opts.audio_gain) {
                    Ok(engine) => Some(engine),
                    Err(e) => {
                        warn!("CoreAudio reopen after wake failed ({e}); continuing with video only");
                        None
                    }
                }
            } else {
                None
            },
        };

        let mailbox = Arc::new(FrameMailbox::<DecodedFrame>::new());
        let decode_telemetry = Arc::new(DecodeTelemetry::default());
        let last_take_us = Arc::new(AtomicU64::new(0));
        let stop_decode = Arc::new(AtomicBool::new(false));
        // 16-slot pre-decode burst queue prevents giant 1440p IDRs (~18 ms VCN decode) or short Wi-Fi
        // delivery bursts from overflowing and triggering false PLI/IDR stutter cascades (0 ms added
        // latency in steady state since FrameMailbox post-decode still drops any stale frame).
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
                while let Ok(au) = video_rx.recv() {
                    if dec_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let au_bytes = au.payload_len;
                    let au_gap_us = prev_au_assembled
                        .map(|p| au.assembled_at.saturating_duration_since(p).as_micros() as u64);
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
                        Ok(Some(frame)) => {
                            let dec_done = Instant::now();
                            let dec_gap_ms = prev_dec_done
                                .map(|p| {
                                    dec_done.saturating_duration_since(p).as_secs_f64() * 1000.0
                                })
                                .unwrap_or(0.0);
                            prev_dec_done = Some(dec_done);
                            let dec_ms = frame.decode_us as f64 / 1000.0;
                            let reasm_ms = reasm_us as f64 / 1000.0;
                            let au_gap_ms = au_gap_us.unwrap_or(0) as f64 / 1000.0;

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
                                    is_idr: au.is_keyframe,
                                });
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            dec_stats.decode_errors.fetch_add(1, Ordering::Relaxed);
                            debug!("H.264 decode error (keyframe={}): {e}", au.is_keyframe);
                        }
                    }
                }
                info!("Video decode thread exiting cleanly.");
            })?;

        // Spawn Thread 2: WebRTC / str0m Network Thread (returns Runtime on exit so wake can reuse it!)
        #[cfg(not(target_os = "macos"))]
        let ended_wake = event_subsys.event_sender();
        #[cfg(target_os = "macos")]
        let ended_flag = {
            event_pump.session_ended.store(false, Ordering::Release);
            Arc::clone(&event_pump.session_ended)
        };
        #[cfg(target_os = "macos")]
        {
            // Wake the FrameMailbox condvar immediately (<0.02 ms!) whenever Apple GameController
            // receives a button/stick/trigger event — without posting redundant AppKit NSEvents
            // on every analog stick micro-tick!
            let gp_mailbox = Arc::clone(&mailbox);
            input_mgr.set_wake_callback(Some(move || {
                gp_mailbox.notify_wake();
            }));
        }
        let ended_mailbox = Arc::clone(&mailbox);
        let sinks = MediaSinks {
            video_tx: Some(video_tx),
            video_buf_rx: Some(video_buf_rx),
            audio_tx: audio_engine.as_ref().and_then(AudioEngine::packet_sender),
            vibration_tx: Some(vibration_tx),
            telemetry_tx: Some(telemetry_tx),
            status_tx: Some(status_tx),
            end_kind: Some(Arc::clone(&end_kind)),
            on_session_ended: Some(Box::new(move || {
                #[cfg(not(target_os = "macos"))]
                let _ = ended_wake.push_custom_event(SessionEndedWake);
                #[cfg(target_os = "macos")]
                {
                    ended_flag.store(true, Ordering::Release);
                    wake_macos_window();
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
        let mut last_power_sample = Instant::now() - Duration::from_secs(10);
        let mut last_clock_check = Instant::now();

        let mut exit_reason: Option<SessionLoopExit> = None;
        let mut last_telemetry: Option<LiveSessionTelemetry> = None;
        let mut max_rtt_ms: Option<f64> = None;
        let mut last_gap_at: Option<Instant> = None;
        let mut last_title_update = Instant::now() - Duration::from_secs(2);
        let mut presented_in_window: u64 = 0;
        let mut total_presented_ok: u64 = 0;
        let mut startup_drop_baseline: Option<u64> = None;
        let mut fps_window_start = Instant::now();
        let mut presented_fps: f64 = 0.0;
        let mut last_wake_us: u64 = 0;
        let mut last_client_cpu_us: u64 = 0;
        let mut last_present_us: u64 = 0;
        let mut last_fence_us: u64 = 0;
        let mut last_acquire_us: u64 = 0;
        let mut last_submit_us: u64 = 0;
        let mut last_vid_dims: (u32, u32) = (0, 0);
        let mut mailbox_wake_gen: u64 = 0;

        // Running counters for 1 Hz flight-recorder deltas
        let mut prev_log_drops: u64 = 0;
        let mut prev_log_gaps: u64 = 0;
        let mut prev_log_pli: u64 = 0;
        let mut prev_log_und: u64 = 0;
        let mut prev_log_plc: u64 = 0;
        let mut prev_log_trim: u64 = 0;
        let mut prev_log_ice = String::new();
        let mut logged_sock_buf = false;
        #[cfg(not(target_os = "macos"))]
        let mut last_mouse_activity = Instant::now();
        #[cfg(not(target_os = "macos"))]
        let mut cursor_hidden = false;
        suspend_clock.reset();

        while exit_reason.is_none() {
            // Sleep cleanly in OS futex (`FrameMailbox` Condvar) until a decoded frame arrives
            // (~0.02 ms wake!) or our 4 ms gamepad/window poll cadence elapses (16 ms during boot).
            // Eliminates SDL2's internal 1 ms `SDL_WaitEventTimeout` polling delay on every frame!
            let wait_cap = if first_frame_presented {
                Duration::from_millis(4)
            } else {
                Duration::from_millis(16)
            };
            mailbox.wait_for_frame_or_wake(wait_cap, &mut mailbox_wake_gen);

            let iter_start = Instant::now();
            #[cfg(not(target_os = "macos"))]
            {
                // Coalesce all simultaneous controller axis/button events within one SDL poll batch
                // into a single 38-byte binary Xbox packet (cuts half-duplex Wi-Fi TX packets by ~65%!).
                let mut latest_changed_frame: Option<GamepadInputFrame> = None;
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
                    process_event(
                        &ev,
                        &mut exit_reason,
                        !first_frame_presented,
                        &mut hud_visible,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &mut input_mgr,
                        &mut latest_changed_frame,
                        &cmd_tx,
                        #[cfg(target_os = "linux")]
                        &mut vulkan_presenter,
                        &mut sdl_presenter,
                    );
                }
                if !cursor_hidden && last_mouse_activity.elapsed() >= Duration::from_millis(2500) {
                    sdl.mouse().show_cursor(false);
                    cursor_hidden = true;
                }
                if let Some(frame) = latest_changed_frame {
                    let _ = cmd_tx.send(InputCommand::SetGamepadState(frame));
                }
            }
            #[cfg(target_os = "macos")]
            {
                if event_pump.session_ended.swap(false, Ordering::Acquire)
                    && exit_reason.is_none()
                {
                    exit_reason = Some(SessionLoopExit::SessionEnded);
                }

                let mut latest_changed_frame: Option<GamepadInputFrame> = None;
                if let Some(DesktopPresenter::Metal(ref mut metal)) = sdl_presenter {
                    metal.poll_events(&mut event_pump.scratch);
                }
                for ev in event_pump.scratch.iter() {
                    update_macos_focus_from_event(ev, &mut focus_guards);
                    if !first_frame_presented
                        && ev.kind == WIN_EVENT_KEY_DOWN
                        && ev.key == KEY_ESCAPE
                    {
                        exit_reason = Some(SessionLoopExit::UserQuit);
                        continue;
                    }
                    let (action, changed) = input_mgr.handle_window_event(ev);
                    if let Some(frame) = changed {
                        latest_changed_frame = Some(frame);
                    }
                    apply_app_action(
                        action,
                        &mut exit_reason,
                        &mut hud_visible,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &cmd_tx,
                        &mut sdl_presenter,
                    );
                }

                let (gp_action, gp_frame, gp_b_edge) = input_mgr.poll_gamepad();
                if !first_frame_presented && gp_b_edge {
                    exit_reason = Some(SessionLoopExit::UserQuit);
                } else {
                    if let Some(frame) = gp_frame {
                        latest_changed_frame = Some(frame);
                    }
                    apply_app_action(
                        gp_action,
                        &mut exit_reason,
                        &mut hud_visible,
                        &mut hud_needs_redraw,
                        &mut hud_needs_present,
                        &cmd_tx,
                        &mut sdl_presenter,
                    );
                }

                if let Some(frame) = latest_changed_frame {
                    let _ = cmd_tx.send(InputCommand::SetGamepadState(frame));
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
            let ice_tag = if tel.is_direct_lan {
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

        // Redraw HUD bitmap at 2 Hz ONLY while HUD is toggled ON (0% cost when OFF)
        let t_hud = Instant::now();
        if hud_visible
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
                boot_console.apply_event(sev);
            }
        }

        // Present the newest decoded frame from the 1-slot Latest-Frame Mailbox (zero drift!)
        let mut had_frame = false;
        let mut pres_iter_ms = 0.0;
        if let Some(frame) = mailbox.take_latest() {
            let taken_at = Instant::now();
            let frame_wake_us = taken_at
                .saturating_duration_since(frame.decoded_at)
                .as_micros() as u64;
            let frame_wake_ms = frame_wake_us as f64 / 1000.0;
            let frame_assembled_at = frame.assembled_at;
            if !first_frame_presented {
                first_frame_presented = true;
                first_frame_at = Some(taken_at);
                flight_handle.record(FlightEvent::SessionNote {
                    t_ms: flight_handle.elapsed_ms(),
                    tag: "STREAM",
                    msg: format!(
                        "first_frame_ready connect={:.2}s",
                        session_started_at.elapsed().as_secs_f64()
                    ),
                });
                if let Some(ref mut pres) = sdl_presenter {
                    pres.release_boot_texture(&mut sdl_tex_cache);
                }
            }
            if first_frame_at.is_some_and(|t| t.elapsed() >= Duration::from_secs(15)) {
                consecutive_auto_reconnects = 0;
            }
            stall_pli_sent = false;
            had_frame = true;
            last_take_us.store(flight_handle.elapsed_ms() * 1000, Ordering::Relaxed);
            last_video_frame_at = taken_at;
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

            let hud_will_upload = hud_visible && hud_upload_dirty;
            let hud_arg = if hud_visible {
                Some((hud_canvas.rgba.as_slice(), hud_upload_dirty))
            } else {
                None
            };

            let present_res = {
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    let r = vk.present_frame(frame, hud_arg);
                    let t: VulkanPresentTimings = vk.last_timings;
                    last_present_us = t.total_us;
                    last_fence_us = t.fence_us;
                    last_acquire_us = t.acquire_us;
                    last_submit_us = t.submit_us;
                    r
                } else if let Some(pres) = sdl_presenter.as_mut() {
                    match pres.present_frame(&mut sdl_tex_cache, frame, hud_arg) {
                        Ok(us) => {
                            last_present_us = us;
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(())
                }

                #[cfg(not(target_os = "linux"))]
                if let Some(pres) = sdl_presenter.as_mut() {
                    match pres.present_frame(&mut sdl_tex_cache, frame, hud_arg) {
                        Ok(us) => {
                            last_present_us = us;
                            last_fence_us = 0;
                            last_acquire_us = 0;
                            last_submit_us = us;
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(())
                }
            };
            pres_iter_ms = last_present_us as f64 / 1000.0;
            let frame_client_cpu_us = frame_assembled_at.elapsed().as_micros() as u64;
            let frame_client_cpu_ms = frame_client_cpu_us as f64 / 1000.0;
            last_wake_us = frame_wake_us;
            last_client_cpu_us = frame_client_cpu_us;

            if hud_visible && hud_upload_dirty {
                hud_upload_dirty = false;
            }
            hud_needs_present = false;

            match present_res {
                Ok(()) => {
                    presented_in_window += 1;
                    total_presented_ok += 1;
                    // Snapshot startup drop baseline after the Gamescope launch animation settles
                    // (3rd presented frame) so HUD DROP reflects gameplay drops, not launch transition.
                    if total_presented_ok == 3 && startup_drop_baseline.is_none() {
                        startup_drop_baseline = Some(mailbox.stats().dropped_stale);
                    }
                    SessionDiagnostics::push_sample(&mut diagnostics.reasm_ms, frame_reasm_ms);
                    SessionDiagnostics::push_sample(&mut diagnostics.decode_ms, frame_dec_ms);
                    SessionDiagnostics::push_sample(&mut diagnostics.wake_ms, frame_wake_ms);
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
            // Re-present the last cached video frame immediately when HUD toggles or refreshes
            // during a video/Wi-Fi stall so View+Menu / F3 is ALWAYS responsive (<1 ms).
            let hud_arg = if hud_visible {
                Some((hud_canvas.rgba.as_slice(), hud_upload_dirty))
            } else {
                None
            };
            let redraw_res = {
                #[cfg(target_os = "linux")]
                if let Some(ref mut vk) = vulkan_presenter {
                    vk.present_cached_hud(hud_arg)
                } else if let Some(pres) = sdl_presenter.as_mut() {
                    pres.present_cached_hud(&mut sdl_tex_cache, hud_arg)
                } else {
                    Ok(())
                }

                #[cfg(not(target_os = "linux"))]
                if let Some(pres) = sdl_presenter.as_mut() {
                    pres.present_cached_hud(&mut sdl_tex_cache, hud_arg)
                } else {
                    Ok(())
                }
            };
            if let Err(e) = redraw_res {
                debug!("Cached HUD redraw skipped: {e}");
            }
            if hud_visible && hud_upload_dirty {
                hud_upload_dirty = false;
            }
            hud_needs_present = false;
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
        let webrtc_end_kind = SessionEndKind::from_u8(end_kind.load(Ordering::Acquire));

        let reason_label = match &reason {
            SessionLoopExit::UserQuit => "UserQuit",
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
        // Drop PipeWire / CoreAudio / SDL audio cleanly across sleep so resume never glitches audio
        drop(audio_engine.take());
        #[cfg(not(target_os = "macos"))]
        if cursor_hidden {
            sdl.mouse().show_cursor(true);
        }
        #[cfg(target_os = "macos")]
        input_mgr.set_wake_callback(Some(wake_macos_window));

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
                if first_frame_presented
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
                final_net_res = Ok(());
                break 'session_outer;
            }
            SessionLoopExit::UserQuit | SessionLoopExit::SessionEnded => {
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
    #[cfg(not(target_os = "macos"))]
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

fn short_render_label(label: &str) -> &str {
    if label.contains("VK DMA-BUF") {
        "VK DMA-BUF"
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

#[cfg(not(target_os = "macos"))]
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

#[cfg(target_os = "macos")]
fn update_macos_focus_from_event(ev: &RawMacosWinEvent, focus_guards: &mut FocusGuards) {
    match ev.kind {
        WIN_EVENT_FOCUS_GAINED => focus_guards.set_focused(true),
        WIN_EVENT_FOCUS_LOST | WIN_EVENT_MINIMIZED => focus_guards.set_focused(false),
        _ => {}
    }
}

#[cfg(target_os = "macos")]
fn apply_app_action(
    action: AppAction,
    exit_reason: &mut Option<SessionLoopExit>,
    hud_visible: &mut bool,
    hud_needs_redraw: &mut bool,
    hud_needs_present: &mut bool,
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
        #[cfg(not(target_os = "macos"))]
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
        #[cfg(target_os = "macos")]
        {
            if let Some(DesktopPresenter::Metal(metal)) = sdl_presenter {
                metal.wait_events(120, &mut event_pump.scratch);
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

#[allow(clippy::too_many_arguments)]
fn resolve_initial_session_with_boot_console(
    mut rt: tokio::runtime::Runtime,
    opts: &PlayOptions,
    event_pump: &mut PlatformEventPump,
    power_monitor: &PowerMonitor,
    focus_guards: &mut FocusGuards,
    input_mgr: &mut InputManager,
    boot_console: &mut BootConsole,
    route_badge: &str,
    #[cfg(target_os = "linux")] vulkan_presenter: &mut Option<VulkanLinuxPresenter>,
    sdl_presenter: &mut Option<DesktopPresenter>,
    sdl_tex_cache: &mut Option<SdlTextureCache<'_>>,
) -> ReconnectOutcome {
    loop {
        let (status_tx, status_rx) = std_mpsc::channel::<BootStatusEvent>();
        let (done_tx, done_rx) =
            std_mpsc::channel::<(tokio::runtime::Runtime, Result<(XHomeClient, String, String)>)>();
        let ctx = opts.reconnect.clone();
        let res_profile = opts.session.resolution;

        let join_handle = thread::Builder::new()
            .name("xstream-init-auth".into())
            .spawn(move || {
                let outcome = rt.block_on(try_resolve_initial(&ctx, res_profile, &status_tx));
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
                50,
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
                    return ReconnectOutcome::UserCancelled;
                }
                boot_console.reset(
                    format!(
                        "XSTREAM BIOS v{} // RETRYING",
                        env!("CARGO_PKG_VERSION")
                    ),
                    route_badge,
                );
                boot_console.set_busy(Some("Retrying xHome credentials...".into()));
            }
        }
    }
}

async fn try_resolve_initial(
    ctx: &ReconnectContext,
    res_profile: crate::xhome::ResolutionProfile,
    status_tx: &std_mpsc::Sender<BootStatusEvent>,
) -> Result<(XHomeClient, String, String)> {
    let _ = status_tx.send(BootStatusEvent::Busy(
        "Refreshing cached xHome credentials...".into(),
    ));
    let auth = AuthClient::new()?;
    let creds = auth
        .ensure_xhome_credentials(&ctx.token_path, ctx.region.as_deref())
        .await?;
    let _ = status_tx.send(BootStatusEvent::Step {
        level: BootLogLevel::Ok,
        done: format!("xHome auth ready (region={})", creds.region_name),
        next_busy: Some("Discovering paired Xbox consoles...".into()),
    });

    let xhome = XHomeClient::new(creds.base_uri, creds.gs_token, res_profile)?;
    let consoles = xhome.list_consoles().await?;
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

    let _ = status_tx.send(BootStatusEvent::Line {
        level: BootLogLevel::Ok,
        text: format!(
            "Console: {} (Power: {})",
            chosen.device_name, chosen.power_state
        ),
    });

    if let Some(ip) = ctx.wake_ip {
        let _ = status_tx.send(BootStatusEvent::Busy(format!(
            "Sending Wake-on-Xbox UDP 5050 -> {ip}..."
        )));
        println!(
            "[WAKE] Sending Wake-on-Xbox packets to {ip} for {} ({})...",
            chosen.device_name, chosen.server_id
        );
        let awake = wake_console(ip, &chosen.server_id, 5, Duration::from_millis(400))
            .await
            .map_err(|e| anyhow!("Wake-on-Xbox failed: {e}"))?;
        println!(
            "[WAKE] Console wake probe: {}",
            if awake {
                "RESPONDED"
            } else {
                "no ping reply yet, proceeding..."
            }
        );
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
        #[cfg(not(target_os = "macos"))]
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
        #[cfg(target_os = "macos")]
        {
            if let Some(DesktopPresenter::Metal(metal)) = sdl_presenter {
                metal.wait_events(200, &mut event_pump.scratch);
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
        let wake_target = reconnect_ctx.wake_ip.or(last_xbox_ip);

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
                        let _ = status_tx.send(BootStatusEvent::Busy(format!(
                            "Refreshing xHome tokens (attempt {attempt}/5)..."
                        )));
                        match try_resolve_after_wake(
                            &reconnect_ctx,
                            res_profile,
                            &prev_server_id,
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
    #[cfg(not(target_os = "macos"))]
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
    #[cfg(target_os = "macos")]
    {
        if let Some(DesktopPresenter::Metal(metal)) = sdl_presenter {
            metal.wait_events(timeout_ms, &mut event_pump.scratch);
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
    prev_server_id: &str,
    wake_target: Option<Ipv4Addr>,
) -> Result<(XHomeClient, String, String)> {
    let auth = AuthClient::new()?;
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

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn process_event(
    ev: &Event,
    exit_reason: &mut Option<SessionLoopExit>,
    boot_screen_active: bool,
    hud_visible: &mut bool,
    hud_needs_redraw: &mut bool,
    hud_needs_present: &mut bool,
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
        *exit_reason = Some(SessionLoopExit::UserQuit);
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
