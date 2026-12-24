//! Meta Quest 3 / Android native runtime entry point invoked from `XStreamActivity.onCreate()`.
//!
//! Spawns `xstream-main` on a dedicated thread (keeping Android's UI Looper 100% responsive),
//! configures app-private storage, installs the `rustls` crypto provider, handles first-run
//! Microsoft Device Code login in-panel, and launches our bare-metal playable client!

use crate::config::{
    default_config_path, default_token_path, load_app_config, load_tokens, set_android_paths,
};
use crate::play::{BootModePreference, PlayOptions, ReconnectContext, run_playable_client};
use crate::render::PresentModePref;
use crate::render::gui_prompt::{run_graphical_device_login, show_graphical_error};
use crate::webrtc::SessionRunConfig;
use crate::xhome::ResolutionProfile;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

static RUNTIME_STARTED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn xb_android_log(level: i32, msg: *const c_char);
    fn xb_jni_on_load(vm: *mut c_void, reserved: *mut c_void) -> i32;
    fn xb_jni_native_init(env: *mut c_void, thiz: *mut c_void, data_dir: *mut c_void, apk_path: *mut c_void);
    fn xb_jni_native_enter_xr_mode(env: *mut c_void, thiz: *mut c_void);
    fn xb_jni_native_exit_xr_mode(env: *mut c_void, thiz: *mut c_void);
    fn xb_jni_native_set_surface(env: *mut c_void, thiz: *mut c_void, surface: *mut c_void, w: i32, h: i32);
    fn xb_jni_native_on_lifecycle(env: *mut c_void, thiz: *mut c_void, going_to_sleep: u8);
    fn xb_jni_native_on_destroy(env: *mut c_void, thiz: *mut c_void);
    fn xb_jni_native_on_key_event(
        env: *mut c_void,
        thiz: *mut c_void,
        device_id: i32,
        device_name: *mut c_void,
        is_gamepad: u8,
        keycode: i32,
        is_down: u8,
        repeat: i32,
        unicode_char: i32,
    );
    fn xb_jni_native_on_gamepad_axes(
        env: *mut c_void,
        thiz: *mut c_void,
        device_id: i32,
        device_name: *mut c_void,
        lx: f32,
        ly: f32,
        rx: f32,
        ry: f32,
        lt: f32,
        rt: f32,
        hat_x: f32,
        hat_y: f32,
    );
    fn xb_jni_native_on_pointer_event(
        env: *mut c_void,
        thiz: *mut c_void,
        kind: i32,
        norm_x: i32,
        norm_y: i32,
        scroll_y: i32,
    );
    fn xb_jni_native_on_text_input(env: *mut c_void, thiz: *mut c_void, text: *mut c_void);
    fn xb_jni_native_submit_depth_map(
        env: *mut c_void,
        thiz: *mut c_void,
        depth_bytes: *mut c_void,
        width: i32,
        height: i32,
        infer_us: i32,
        ep_code: i32,
    );
}

/*
 * Explicit Rust `#[no_mangle] pub extern "C"` JNI exports so `rustc`'s cdylib version script
 * ALWAYS exports every JNI entry point in `libxstream.so`'s `.dynsym` table (even under LTO+strip).
 */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn JNI_OnLoad(vm: *mut c_void, reserved: *mut c_void) -> i32 {
    unsafe { xb_jni_on_load(vm, reserved) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeInit(
    env: *mut c_void,
    thiz: *mut c_void,
    data_dir: *mut c_void,
    apk_path: *mut c_void,
) {
    unsafe { xb_jni_native_init(env, thiz, data_dir, apk_path) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeSetSurface(
    env: *mut c_void,
    thiz: *mut c_void,
    surface: *mut c_void,
    width: i32,
    height: i32,
) {
    unsafe { xb_jni_native_set_surface(env, thiz, surface, width, height) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeOnLifecycle(
    env: *mut c_void,
    thiz: *mut c_void,
    going_to_sleep: u8,
) {
    unsafe { xb_jni_native_on_lifecycle(env, thiz, going_to_sleep) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeOnDestroy(
    env: *mut c_void,
    thiz: *mut c_void,
) {
    unsafe { xb_jni_native_on_destroy(env, thiz) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeOnKeyEvent(
    env: *mut c_void,
    thiz: *mut c_void,
    device_id: i32,
    device_name: *mut c_void,
    is_gamepad: u8,
    keycode: i32,
    is_down: u8,
    repeat: i32,
    unicode_char: i32,
) {
    unsafe {
        xb_jni_native_on_key_event(
            env,
            thiz,
            device_id,
            device_name,
            is_gamepad,
            keycode,
            is_down,
            repeat,
            unicode_char,
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeOnGamepadAxes(
    env: *mut c_void,
    thiz: *mut c_void,
    device_id: i32,
    device_name: *mut c_void,
    lx: f32,
    ly: f32,
    rx: f32,
    ry: f32,
    lt: f32,
    rt: f32,
    hat_x: f32,
    hat_y: f32,
) {
    unsafe {
        xb_jni_native_on_gamepad_axes(
            env,
            thiz,
            device_id,
            device_name,
            lx,
            ly,
            rx,
            ry,
            lt,
            rt,
            hat_x,
            hat_y,
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeOnPointerEvent(
    env: *mut c_void,
    thiz: *mut c_void,
    kind: i32,
    norm_x: i32,
    norm_y: i32,
    scroll_y: i32,
) {
    unsafe { xb_jni_native_on_pointer_event(env, thiz, kind, norm_x, norm_y, scroll_y) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamActivity_nativeOnTextInput(
    env: *mut c_void,
    thiz: *mut c_void,
    text: *mut c_void,
) {
    unsafe { xb_jni_native_on_text_input(env, thiz, text) };
}

/* ==== XStreamXrActivity (Immersive OpenXR Hybrid Activity) JNI Exports ==== */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamXrActivity_nativeEnterXrMode(
    env: *mut c_void,
    thiz: *mut c_void,
) {
    unsafe { xb_jni_native_enter_xr_mode(env, thiz) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamXrActivity_nativeExitXrMode(
    env: *mut c_void,
    thiz: *mut c_void,
) {
    unsafe { xb_jni_native_exit_xr_mode(env, thiz) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamXrActivity_nativeOnXrLifecycle(
    env: *mut c_void,
    thiz: *mut c_void,
    going_to_sleep: u8,
) {
    unsafe { xb_jni_native_on_lifecycle(env, thiz, going_to_sleep) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamXrActivity_nativeOnXrKeyEvent(
    env: *mut c_void,
    thiz: *mut c_void,
    device_id: i32,
    device_name: *mut c_void,
    is_gamepad: u8,
    keycode: i32,
    is_down: u8,
    repeat: i32,
    unicode_char: i32,
) {
    unsafe {
        xb_jni_native_on_key_event(
            env,
            thiz,
            device_id,
            device_name,
            is_gamepad,
            keycode,
            is_down,
            repeat,
            unicode_char,
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamXrActivity_nativeOnXrGamepadAxes(
    env: *mut c_void,
    thiz: *mut c_void,
    device_id: i32,
    device_name: *mut c_void,
    lx: f32,
    ly: f32,
    rx: f32,
    ry: f32,
    lt: f32,
    rt: f32,
    hat_x: f32,
    hat_y: f32,
) {
    unsafe {
        xb_jni_native_on_gamepad_axes(
            env,
            thiz,
            device_id,
            device_name,
            lx,
            ly,
            rx,
            ry,
            lt,
            rt,
            hat_x,
            hat_y,
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_com_xstream_quest_XStreamXrActivity_nativeSubmitDepthMap(
    env: *mut c_void,
    thiz: *mut c_void,
    depth_bytes: *mut c_void,
    width: i32,
    height: i32,
    infer_us: i32,
    ep_code: i32,
) {
    unsafe {
        xb_jni_native_submit_depth_map(env, thiz, depth_bytes, width, height, infer_us, ep_code);
    }
}

fn logcat(level: i32, msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe { xb_android_log(level, c.as_ptr()) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_start(data_dir: *const c_char, apk_path: *const c_char) {
    if RUNTIME_STARTED.swap(true, Ordering::AcqRel) {
        logcat(1, "xStream native runtime already running");
        return;
    }

    let data_dir_str = if data_dir.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(data_dir) }
            .to_string_lossy()
            .into_owned()
    };
    let apk_path_str = if apk_path.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(apk_path) }
            .to_string_lossy()
            .into_owned()
    };

    if !data_dir_str.is_empty() {
        let apk = if apk_path_str.is_empty() {
            None
        } else {
            Some(PathBuf::from(apk_path_str))
        };
        set_android_paths(PathBuf::from(&data_dir_str), apk);
    }

    let _ = thread::Builder::new()
        .name("xstream-main".into())
        .spawn(move || {
            let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
            logcat(
                1,
                &format!(
                    "xStream v{} starting on Meta Quest / Android (data_dir={})",
                    env!("CARGO_PKG_VERSION"),
                    data_dir_str
                ),
            );

            if let Err(err) = run_android_app() {
                let msg = format!("{err:#}");
                logcat(3, &format!("xStream fatal error: {msg}"));
                show_graphical_error(
                    "XSTREAM ERROR",
                    &msg,
                    "Check Wi-Fi connection and relaunch xStream from Unknown Sources.",
                    true,
                );
            }
            RUNTIME_STARTED.store(false, Ordering::Release);
            logcat(1, "xStream native runtime exited cleanly");
        });
}

fn run_android_app() -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    let cfg_path = default_config_path()?;
    let cfg = load_app_config(&cfg_path).unwrap_or_default();
    let token_path = default_token_path()?;

    // First-run Microsoft Device Code sign-in directly inside the flat 2D Quest panel!
    let has_tokens = load_tokens(&token_path).ok().flatten().is_some();
    if !has_tokens {
        let _ = run_graphical_device_login(&rt, token_path.clone(), true)?;
    }

    let resolution = match cfg.resolution.to_ascii_lowercase().as_str() {
        "1080p" => ResolutionProfile::P1080,
        _ => ResolutionProfile::P1440,
    };
    let present_mode = match cfg.present_mode.to_ascii_lowercase().as_str() {
        "fifo" => PresentModePref::Fifo,
        "immediate" => PresentModePref::Immediate,
        _ => PresentModePref::Mailbox,
    };

    let opts = PlayOptions {
        session: SessionRunConfig {
            server_id: String::new(),
            cloud_title_id: None,
            fallback_regions: Vec::new(),
            msa_refresh_token: None,
            console_name: cfg
                .console
                .clone()
                .unwrap_or_else(|| "Xbox".to_string()),
            resolution,
            max_video_bitrate_kbps: cfg.bitrate_kbps,
            strict_lan: cfg.strict_lan,
            lock_resolution: true,
            remb_lock: false,
            is_home_lan_hint: cfg.strict_lan,
            bind_ip: cfg.bind_ip,
            locale: cfg.locale.clone(),
            duration: None,
            test_button: None,
            interactive: true,
            quiet_live_stdout: true,
        },
        boot_mode: BootModePreference::Auto,
        present_mode,
        fullscreen: true,
        show_hud: cfg.show_hud,
        enable_audio: cfg.enable_audio,
        audio_gain: cfg.audio_gain,
        deadzone: cfg.deadzone,
        rumble_gain: cfg.rumble_gain,
        drm_render_node: None,
        allow_sw_decode: false,
        force_sdl_presenter: false,
        cpu_vasync: false,
        raw_pacing: false,
        suppress_awdl: false,
        enable_session_log: false,
        reconnect: ReconnectContext {
            token_path,
            region: None,
            console_query: cfg.console,
            wake_ip: cfg.wake_ip,
        },
    };

    run_playable_client(rt, opts)
}
