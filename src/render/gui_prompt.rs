//! Self-contained graphical screens for first-run Microsoft Device Code sign-in and error reporting.
//!
//! Ensures launching `xstream-x86_64.AppImage` in Steam Deck Gaming Mode or `xStream.app` from
//! Finder/Dock (without any terminal) is 100% visible, controller-navigable, and never silent.
//!
//! - Linux / SteamOS: SDL2 accelerated window + gamepad
//! - macOS: pure AppKit `NSWindow` + Metal `CAMetalLayer` + Apple `GameController` (zero SDL2!)

use crate::auth::{AuthClient, DeviceLoginPrompt};
use crate::config::TokenStore;
use crate::render::hud::glyph_5x7;
use anyhow::{Result, anyhow, bail};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::controller::Button;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::event::Event;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::keyboard::Keycode;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::pixels::{Color, PixelFormatEnum};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::rect::Rect;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const SCREEN_W: u32 = 960;
const SCREEN_H: u32 = 540;

struct SimpleCanvas {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

impl SimpleCanvas {
    fn new(w: u32, h: u32, bg: [u8; 4]) -> Self {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.as_chunks_mut::<4>().0 {
            *px = bg;
        }
        Self { w, h, rgba }
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 4]) {
        let x_end = (x + w).min(self.w);
        let y_end = (y + h).min(self.h);
        for py in y..y_end {
            let row = (py * self.w) as usize;
            for px in x..x_end {
                let idx = (row + px as usize) * 4;
                self.rgba[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    fn draw_text_scaled(&mut self, x: u32, y: u32, text: &str, scale: u32, color: [u8; 4]) {
        let step = 6 * scale;
        let mut cx = x;
        for ch in text.chars() {
            if cx + 5 * scale >= self.w {
                break;
            }
            let glyph = glyph_5x7(ch);
            for (r, &bits) in glyph.iter().enumerate() {
                for c in 0..5u32 {
                    if (bits & (1 << (4 - c))) != 0 {
                        self.fill_rect(
                            cx + c * scale,
                            y + (r as u32) * scale,
                            scale,
                            scale,
                            color,
                        );
                    }
                }
            }
            cx += step;
        }
    }

    fn draw_centered_text(&mut self, y: u32, text: &str, scale: u32, color: [u8; 4]) {
        let text_w = (text.chars().count() as u32) * 6 * scale;
        let x = self.w.saturating_sub(text_w) / 2;
        self.draw_text_scaled(x, y, text, scale, color);
    }

    fn draw_wrapped(
        &mut self,
        x: u32,
        start_y: u32,
        max_chars: usize,
        text: &str,
        scale: u32,
        color: [u8; 4],
    ) {
        let line_h = 10 * scale;
        let mut y = start_y;
        for raw_line in text.lines() {
            let mut cur = String::new();
            for word in raw_line.split_whitespace() {
                if !cur.is_empty() && cur.len() + 1 + word.len() > max_chars {
                    self.draw_text_scaled(x, y, &cur, scale, color);
                    y += line_h;
                    if y + line_h >= self.h {
                        return;
                    }
                    cur.clear();
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
            }
            if !cur.is_empty() {
                self.draw_text_scaled(x, y, &cur, scale, color);
                y += line_h;
                if y + line_h >= self.h {
                    return;
                }
            }
        }
    }
}

fn render_login_canvas(
    prompt: &DeviceLoginPrompt,
    spaced_code: &str,
    started: Instant,
) -> SimpleCanvas {
    let dots = match (started.elapsed().as_millis() / 500) % 4 {
        0 => "",
        1 => ".",
        2 => "..",
        _ => "...",
    };
    let remaining = prompt
        .expires_in
        .saturating_sub(started.elapsed().as_secs());

    let mut img = SimpleCanvas::new(SCREEN_W, SCREEN_H, [13, 17, 23, 255]);
    img.fill_rect(0, 0, SCREEN_W, 74, [16, 124, 16, 255]);
    img.draw_centered_text(24, "XSTREAM - MICROSOFT SIGN-IN", 4, [255, 255, 255, 255]);

    img.draw_centered_text(
        115,
        "1. OPEN THIS PAGE ON YOUR PHONE OR PC:",
        3,
        [209, 213, 219, 255],
    );
    img.draw_centered_text(155, &prompt.verification_uri, 4, [56, 189, 248, 255]);

    img.draw_centered_text(220, "2. ENTER THIS CODE:", 3, [209, 213, 219, 255]);
    img.fill_rect(140, 260, SCREEN_W - 280, 108, [22, 30, 42, 255]);
    img.fill_rect(140, 260, SCREEN_W - 280, 3, [74, 222, 128, 255]);
    img.fill_rect(140, 365, SCREEN_W - 280, 3, [74, 222, 128, 255]);
    img.draw_centered_text(290, spaced_code, 7, [74, 222, 128, 255]);

    let wait_msg = format!("WAITING FOR SIGN-IN ({remaining}S LEFT){dots}");
    img.draw_centered_text(410, &wait_msg, 3, [243, 244, 246, 255]);
    img.draw_centered_text(
        470,
        "STREAM STARTS AUTOMATICALLY ONCE APPROVED - PRESS B / ESC TO CANCEL",
        2,
        [156, 163, 175, 255],
    );
    img
}

fn render_error_canvas(title: &str, message: &str, log_hint: &str) -> SimpleCanvas {
    let mut img = SimpleCanvas::new(SCREEN_W, SCREEN_H, [18, 13, 15, 255]);
    img.fill_rect(0, 0, SCREEN_W, 70, [185, 28, 28, 255]);
    img.draw_centered_text(22, title, 4, [255, 255, 255, 255]);
    img.draw_wrapped(44, 108, 48, message, 3, [254, 226, 226, 255]);
    img.draw_wrapped(44, 390, 72, log_hint, 2, [156, 163, 175, 255]);
    img.draw_centered_text(
        480,
        "PRESS A / B / ENTER / ESC OR CLOSE WINDOW TO EXIT",
        2,
        [251, 191, 36, 255],
    );
    img
}

/// Runs Microsoft Device Code sign-in inside a visible graphical window.
pub fn run_graphical_device_login(
    rt: &tokio::runtime::Runtime,
    token_path: PathBuf,
    fullscreen: bool,
) -> Result<TokenStore> {
    let auth = AuthClient::new()?;
    let prompt: DeviceLoginPrompt = rt.block_on(auth.start_device_login())?;

    println!();
    println!("=== Microsoft / Xbox Sign-In (Device Code) ===");
    println!("1. Open:  {}", prompt.verification_uri);
    println!("2. Enter: {}", prompt.user_code);
    println!("Waiting for sign-in...");

    // Start polling Microsoft on a dedicated OS thread driving its own current_thread Tokio
    // runtime while the main thread runs the synchronous UI loop.
    let (done_tx, done_rx) = mpsc::channel::<Result<TokenStore>>();
    let poll_prompt = prompt.clone();
    let poll_path = token_path.clone();
    std::thread::Builder::new()
        .name("xstream-oauth-poll".into())
        .spawn(move || {
            let res = (|| -> Result<TokenStore> {
                let poll_rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| anyhow!("Failed to create OAuth polling runtime: {e}"))?;
                let client = AuthClient::new()?;
                poll_rt.block_on(client.finish_device_login(&poll_prompt, &poll_path))
            })();
            let _ = done_tx.send(res);
            #[cfg(target_os = "macos")]
            crate::render::metal_macos::wake_macos_window();
            #[cfg(target_os = "android")]
            crate::render::vulkan_android::wake_android_window();
        })
        .map_err(|e| anyhow!("Failed to spawn Microsoft sign-in polling thread: {e}"))?;

    let spaced_code: String = prompt
        .user_code
        .chars()
        .map(|c| c.to_string())
        .collect::<Vec<_>>()
        .join(" ");

    #[cfg(any(target_os = "macos", target_os = "android"))]
    {
        run_native_login_loop(&prompt, &spaced_code, done_rx, fullscreen)
    }

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    {
        run_sdl_login_loop(&prompt, &spaced_code, done_rx, fullscreen)
    }
}

#[cfg(any(target_os = "macos", target_os = "android"))]
fn run_native_login_loop(
    prompt: &DeviceLoginPrompt,
    spaced_code: &str,
    done_rx: mpsc::Receiver<Result<TokenStore>>,
    fullscreen: bool,
) -> Result<TokenStore> {
    use crate::input::InputManager;
    #[cfg(target_os = "android")]
    use crate::input::android_input::{KEY_ESCAPE, KEY_Q};
    #[cfg(target_os = "macos")]
    use crate::input::macos_gc::{KEY_ESCAPE, KEY_Q};
    #[cfg(target_os = "macos")]
    use crate::render::metal_macos::{
        MetalMacosPresenter as NativePresenter, RawMacosWinEvent as RawWinEvent, WIN_EVENT_CLOSE,
        WIN_EVENT_KEY_DOWN, WIN_EVENT_QUIT, wake_macos_window as wake_native_window,
    };
    #[cfg(target_os = "android")]
    use crate::render::vulkan_android::{
        RawAndroidWinEvent as RawWinEvent, VulkanAndroidPresenter as NativePresenter,
        WIN_EVENT_CLOSE, WIN_EVENT_KEY_DOWN, WIN_EVENT_QUIT,
        wake_android_window as wake_native_window,
    };
    use crate::render::{PresentModePref, RenderConfig};

    let cfg = RenderConfig {
        title: "xStream — Sign In".into(),
        initial_width: SCREEN_W,
        initial_height: SCREEN_H,
        fullscreen,
        present_mode: PresentModePref::Mailbox,
    };
    let mut presenter = match NativePresenter::new(&cfg) {
        Ok(p) => p,
        Err(_) => {
            return done_rx
                .recv()
                .map_err(|_| anyhow!("Sign-in worker terminated unexpectedly"))?;
        }
    };
    let mut input_mgr = InputManager::new(0.15, 0.0);
    input_mgr.set_wake_callback(Some(wake_native_window));

    let started = Instant::now();
    let mut events = Vec::<RawWinEvent>::with_capacity(32);

    loop {
        if let Ok(res) = done_rx.try_recv() {
            return res;
        }

        let img = render_login_canvas(prompt, spaced_code, started);
        let _ = presenter.present_rgba(&img.rgba, SCREEN_W, SCREEN_H);

        presenter.wait_events(120, &mut events);
        for ev in &events {
            if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                || (ev.kind == WIN_EVENT_KEY_DOWN && matches!(ev.key, KEY_ESCAPE | KEY_Q))
            {
                bail!("Microsoft sign-in cancelled by user.");
            }
        }
        let (_, b_pressed) = input_mgr.poll_modal_pad_edges();
        if b_pressed {
            bail!("Microsoft sign-in cancelled by user.");
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn run_sdl_login_loop(
    prompt: &DeviceLoginPrompt,
    spaced_code: &str,
    done_rx: mpsc::Receiver<Result<TokenStore>>,
    fullscreen: bool,
) -> Result<TokenStore> {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("SDL_VIDEODRIVER").is_none() {
            let _ = sdl2::hint::set("SDL_VIDEODRIVER", "wayland,x11");
        }
        let _ = sdl2::hint::set("SDL_VIDEO_WAYLAND_PREFER_LIBDECOR", "0");
    }

    let sdl = match sdl2::init() {
        Ok(s) => s,
        Err(_) => {
            return done_rx
                .recv()
                .map_err(|_| anyhow!("Sign-in worker terminated unexpectedly"))?;
        }
    };
    let video = sdl
        .video()
        .map_err(|e| anyhow!("SDL2 video init failed during login: {e}"))?;
    let controllers = sdl.game_controller().ok();
    let mut _opened_pads = Vec::new();
    if let Some(ref c) = controllers {
        for i in 0..c.num_joysticks().unwrap_or(0) {
            if c.is_game_controller(i)
                && let Ok(pad) = c.open(i)
            {
                _opened_pads.push(pad);
            }
        }
    }

    let mut wb = video.window("XSTREAM — Sign In", SCREEN_W, SCREEN_H);
    wb.position_centered().resizable();
    if fullscreen {
        wb.fullscreen_desktop();
    }
    let window = wb
        .build()
        .map_err(|e| anyhow!("Failed to create sign-in window: {e}"))?;
    let mut canvas = window
        .into_canvas()
        .accelerated()
        .present_vsync()
        .build()
        .map_err(|e| anyhow!("Failed to create sign-in canvas: {e}"))?;
    let creator = canvas.texture_creator();
    let mut tex = creator
        .create_texture_streaming(PixelFormatEnum::ABGR8888, SCREEN_W, SCREEN_H)
        .map_err(|e| anyhow!("Failed to create sign-in texture: {e}"))?;

    let mut event_pump = sdl
        .event_pump()
        .map_err(|e| anyhow!("SDL2 event_pump failed: {e}"))?;
    let started = Instant::now();

    loop {
        if let Ok(res) = done_rx.try_recv() {
            return res;
        }

        if let Some(ev) = event_pump.wait_event_timeout(120) {
            if is_cancel_event(&ev) {
                bail!("Microsoft sign-in cancelled by user.");
            }
            for ev in event_pump.poll_iter() {
                if is_cancel_event(&ev) {
                    bail!("Microsoft sign-in cancelled by user.");
                }
            }
        }

        let img = render_login_canvas(prompt, spaced_code, started);
        let _ = tex.update(None, &img.rgba, (SCREEN_W * 4) as usize);
        let (ow, oh) = canvas.output_size().unwrap_or((SCREEN_W, SCREEN_H));
        let (dx, dy, dw, dh) = crate::render::compute_aspect_rect(ow, oh, SCREEN_W, SCREEN_H);
        canvas.set_draw_color(Color::RGB(13, 17, 23));
        canvas.clear();
        let _ = canvas.copy(&tex, None, Some(Rect::new(dx, dy, dw, dh)));
        canvas.present();
    }
}

/// Shows a clear visible error screen so launching without a terminal never fails silently.
pub fn show_graphical_error(title: &str, message: &str, log_hint: &str, fullscreen: bool) {
    #[cfg(any(target_os = "macos", target_os = "android"))]
    {
        use crate::input::InputManager;
        #[cfg(target_os = "android")]
        use crate::input::android_input::{KEY_ESCAPE, KEY_Q, KEY_RETURN, KEY_SPACE};
        #[cfg(target_os = "macos")]
        use crate::input::macos_gc::{KEY_ESCAPE, KEY_Q, KEY_RETURN, KEY_SPACE};
        #[cfg(target_os = "macos")]
        use crate::render::metal_macos::{
            MetalMacosPresenter as NativePresenter, RawMacosWinEvent as RawWinEvent,
            WIN_EVENT_CLOSE, WIN_EVENT_KEY_DOWN, WIN_EVENT_QUIT,
            wake_macos_window as wake_native_window,
        };
        #[cfg(target_os = "android")]
        use crate::render::vulkan_android::{
            RawAndroidWinEvent as RawWinEvent, VulkanAndroidPresenter as NativePresenter,
            WIN_EVENT_CLOSE, WIN_EVENT_KEY_DOWN, WIN_EVENT_QUIT,
            wake_android_window as wake_native_window,
        };
        use crate::render::{PresentModePref, RenderConfig};

        let cfg = RenderConfig {
            title: title.to_string(),
            initial_width: SCREEN_W,
            initial_height: SCREEN_H,
            fullscreen,
            present_mode: PresentModePref::Mailbox,
        };
        let Ok(mut presenter) = NativePresenter::new(&cfg) else {
            return;
        };
        let mut input_mgr = InputManager::new(0.15, 0.0);
        input_mgr.set_wake_callback(Some(wake_native_window));

        let img = render_error_canvas(title, message, log_hint);
        let opened = Instant::now();
        let mut events = Vec::<RawWinEvent>::with_capacity(32);

        loop {
            let _ = presenter.present_rgba(&img.rgba, SCREEN_W, SCREEN_H);
            presenter.wait_events(50, &mut events);
            if opened.elapsed() > Duration::from_millis(400) {
                for ev in &events {
                    if matches!(ev.kind, WIN_EVENT_QUIT | WIN_EVENT_CLOSE)
                        || (ev.kind == WIN_EVENT_KEY_DOWN
                            && matches!(ev.key, KEY_ESCAPE | KEY_RETURN | KEY_SPACE | KEY_Q))
                    {
                        return;
                    }
                }
                let (a_edge, b_edge) = input_mgr.poll_modal_pad_edges();
                if a_edge || b_edge {
                    return;
                }
            }
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    {
        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("SDL_VIDEODRIVER").is_none() {
                let _ = sdl2::hint::set("SDL_VIDEODRIVER", "wayland,x11");
            }
            let _ = sdl2::hint::set("SDL_VIDEO_WAYLAND_PREFER_LIBDECOR", "0");
        }
        let Ok(sdl) = sdl2::init() else { return };
        let Ok(video) = sdl.video() else { return };
        let controllers = sdl.game_controller().ok();
        let mut _opened_pads = Vec::new();
        if let Some(ref c) = controllers {
            for i in 0..c.num_joysticks().unwrap_or(0) {
                if c.is_game_controller(i)
                    && let Ok(pad) = c.open(i)
                {
                    _opened_pads.push(pad);
                }
            }
        }

        let mut wb = video.window(title, SCREEN_W, SCREEN_H);
        wb.position_centered().resizable();
        if fullscreen {
            wb.fullscreen_desktop();
        }
        let Ok(window) = wb.build() else { return };
        let Ok(mut canvas) = window.into_canvas().accelerated().present_vsync().build() else {
            return;
        };
        let creator = canvas.texture_creator();
        let Ok(mut tex) =
            creator.create_texture_streaming(PixelFormatEnum::ABGR8888, SCREEN_W, SCREEN_H)
        else {
            return;
        };

        let img = render_error_canvas(title, message, log_hint);
        let _ = tex.update(None, &img.rgba, (SCREEN_W * 4) as usize);

        let Ok(mut event_pump) = sdl.event_pump() else {
            return;
        };
        let opened = Instant::now();
        loop {
            let (ow, oh) = canvas.output_size().unwrap_or((SCREEN_W, SCREEN_H));
            let (dx, dy, dw, dh) = crate::render::compute_aspect_rect(ow, oh, SCREEN_W, SCREEN_H);
            canvas.set_draw_color(Color::RGB(18, 13, 15));
            canvas.clear();
            let _ = canvas.copy(&tex, None, Some(Rect::new(dx, dy, dw, dh)));
            canvas.present();

            if let Some(ev) = event_pump.wait_event_timeout(50)
                && opened.elapsed() > Duration::from_millis(400)
                && is_dismiss_event(&ev)
            {
                break;
            }
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn is_cancel_event(ev: &Event) -> bool {
    matches!(
        ev,
        Event::Quit { .. }
            | Event::KeyDown {
                keycode: Some(Keycode::Escape | Keycode::Q),
                ..
            }
            | Event::ControllerButtonDown {
                button: Button::B,
                ..
            }
    )
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn is_dismiss_event(ev: &Event) -> bool {
    matches!(
        ev,
        Event::Quit { .. }
            | Event::KeyDown {
                keycode: Some(Keycode::Escape | Keycode::Return | Keycode::Space | Keycode::Q),
                ..
            }
            | Event::ControllerButtonDown {
                button: Button::A | Button::B | Button::Start,
                ..
            }
    )
}
