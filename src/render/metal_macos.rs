//! Pure Apple `AppKit` (`NSWindow`) + Metal zero-copy NV12 presenter (`CVMetalTextureCache` → `CAMetalLayer`).
//!
//! Zero SDL2 dependency on macOS: owns a native Cocoa `NSWindow` backed directly by a Retina
//! `CAMetalLayer`, handles AppKit focus/resize/fullscreen/keyboard events, and presents
//! VideoToolbox `CVPixelBuffer`s directly via `IOSurface` with **zero RAM copies**.

use crate::render::hud::{BOOT_HEIGHT, BOOT_WIDTH, HUD_HEIGHT, HUD_WIDTH};
use crate::render::{PresentModePref, RenderConfig};
use crate::video::decoder::DecodedFrame;
use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::time::Instant;

#[repr(C)]
struct XbMacosWindow {
    _private: [u8; 0],
}

#[repr(C)]
struct XbMetalPresenter {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RawMacosWinEvent {
    pub kind: i32,
    pub key: i32,
    pub mods: u32,
    pub repeat: i32,
    pub width: u32,
    pub height: u32,
    pub char_code: u32,
}

pub const WIN_EVENT_QUIT: i32 = 1;
pub const WIN_EVENT_CLOSE: i32 = 2;
pub const WIN_EVENT_FOCUS_GAINED: i32 = 3;
pub const WIN_EVENT_FOCUS_LOST: i32 = 4;
pub const WIN_EVENT_MINIMIZED: i32 = 5;
pub const WIN_EVENT_RESIZED: i32 = 6;
pub const WIN_EVENT_KEY_DOWN: i32 = 7;
pub const WIN_EVENT_KEY_UP: i32 = 8;
pub const WIN_EVENT_WAKE: i32 = 9;
pub const WIN_EVENT_MOUSE_MOVE: i32 = 10;
pub const WIN_EVENT_MOUSE_DOWN: i32 = 11;
pub const WIN_EVENT_SCROLL: i32 = 12;

pub const KEYMOD_CTRL: u32 = 1 << 0;
pub const KEYMOD_CMD: u32 = 1 << 1;

unsafe extern "C" {
    fn xb_macos_window_create(
        title_utf8: *const c_char,
        width: u32,
        height: u32,
        fullscreen: i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut XbMacosWindow;
    fn xb_macos_window_destroy(win: *mut XbMacosWindow);
    fn xb_macos_window_get_metal_layer(win: *mut XbMacosWindow) -> *mut c_void;
    fn xb_macos_window_get_drawable_size(win: *mut XbMacosWindow, out_w: *mut u32, out_h: *mut u32);
    fn xb_macos_window_set_live_resize_callback(
        win: *mut XbMacosWindow,
        cb: Option<unsafe extern "C" fn(u32, u32, *mut c_void)>,
        userdata: *mut c_void,
    );
    fn xb_macos_window_set_title(win: *mut XbMacosWindow, title_utf8: *const c_char);
    fn xb_macos_window_toggle_fullscreen(win: *mut XbMacosWindow) -> i32;
    fn xb_macos_window_poll_events(
        win: *mut XbMacosWindow,
        out_events: *mut RawMacosWinEvent,
        max_events: usize,
    ) -> usize;
    fn xb_macos_window_wait_events(
        win: *mut XbMacosWindow,
        timeout_ms: u32,
        out_events: *mut RawMacosWinEvent,
        max_events: usize,
    ) -> usize;
    fn xb_macos_window_set_cursor_auto_hide(win: *mut XbMacosWindow, enabled: i32);
    fn xb_macos_window_wake();

    fn xb_metal_presenter_create(
        cametal_layer: *mut c_void,
        present_mode: i32,
        device_name_buf: *mut c_char,
        device_name_buf_len: usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut XbMetalPresenter;

    fn xb_metal_presenter_destroy(pres: *mut XbMetalPresenter);

    fn xb_metal_presenter_present_cv_frame(
        pres: *mut XbMetalPresenter,
        cv_pixel_buffer: *mut c_void,
        drawable_w: u32,
        drawable_h: u32,
        hud_rgba: *const u8,
        hud_w: u32,
        hud_h: u32,
        hud_dirty: i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn xb_metal_presenter_present_cached_hud(
        pres: *mut XbMetalPresenter,
        drawable_w: u32,
        drawable_h: u32,
        hud_rgba: *const u8,
        hud_w: u32,
        hud_h: u32,
        hud_dirty: i32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn xb_metal_presenter_present_rgba(
        pres: *mut XbMetalPresenter,
        rgba: *const u8,
        img_w: u32,
        img_h: u32,
        drawable_w: u32,
        drawable_h: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn xb_metal_presenter_release_boot_texture(pres: *mut XbMetalPresenter);
}

/// Thread-safe wakeup for any `wait_events()` call running on the macOS AppKit main thread.
pub fn wake_macos_window() {
    unsafe { xb_macos_window_wake() };
}

pub struct MetalMacosPresenter {
    window: *mut XbMacosWindow,
    raw: *mut XbMetalPresenter,
    backend_label: String,
    pub presented_frames: u64,
    pub last_video_dims: (u32, u32),
    pub last_present_us: u64,
}

impl MetalMacosPresenter {
    pub fn new(cfg: &RenderConfig) -> Result<Self> {
        let title_c = CString::new(cfg.title.as_str()).unwrap_or_else(|_| CString::new("xStream").unwrap());
        let mut err_buf = [0 as c_char; 512];
        let window = unsafe {
            xb_macos_window_create(
                title_c.as_ptr(),
                cfg.initial_width,
                cfg.initial_height,
                i32::from(cfg.fullscreen),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if window.is_null() {
            bail!("Failed to create native AppKit window: {}", c_buf_to_string(&err_buf));
        }

        let cametal_layer = unsafe { xb_macos_window_get_metal_layer(window) };
        if cametal_layer.is_null() {
            unsafe { xb_macos_window_destroy(window) };
            bail!("Native AppKit view returned NULL CAMetalLayer");
        }

        let pm_int = match cfg.present_mode {
            PresentModePref::Fifo => 0,
            PresentModePref::Mailbox => 1,
            PresentModePref::Immediate => 2,
        };
        let mut dev_name_buf = [0 as c_char; 128];
        let raw = unsafe {
            xb_metal_presenter_create(
                cametal_layer,
                pm_int,
                dev_name_buf.as_mut_ptr(),
                dev_name_buf.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if raw.is_null() {
            unsafe { xb_macos_window_destroy(window) };
            let msg = c_buf_to_string(&err_buf);
            bail!("Metal zero-copy presenter init failed: {msg}");
        }

        let dev_name = c_buf_to_string(&dev_name_buf);
        let backend_label = format!(
            "Metal ZERO-COPY ({dev_name}, AppKit, {})",
            cfg.present_mode.label()
        );

        Ok(Self {
            window,
            raw,
            backend_label,
            presented_frames: 0,
            last_video_dims: (0, 0),
            last_present_us: 0,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn set_window_title(&mut self, title: &str) {
        if let Ok(c) = CString::new(title) {
            unsafe { xb_macos_window_set_title(self.window, c.as_ptr()) };
        }
    }

    pub fn toggle_fullscreen(&mut self) -> Result<bool> {
        let next = unsafe { xb_macos_window_toggle_fullscreen(self.window) };
        Ok(next != 0)
    }

    pub fn set_cursor_auto_hide(&mut self, enabled: bool) {
        unsafe { xb_macos_window_set_cursor_auto_hide(self.window, i32::from(enabled)) };
    }

    pub fn release_boot_texture(&mut self) {
        unsafe { xb_metal_presenter_release_boot_texture(self.raw) };
    }

    pub fn poll_events(&mut self, out: &mut Vec<RawMacosWinEvent>) {
        out.clear();
        let mut scratch = [RawMacosWinEvent::default(); 64];
        loop {
            let n = unsafe {
                xb_macos_window_poll_events(self.window, scratch.as_mut_ptr(), scratch.len())
            };
            if n == 0 {
                break;
            }
            out.extend_from_slice(&scratch[..n]);
            if n < scratch.len() {
                break;
            }
        }
    }

    pub fn wait_events(&mut self, timeout_ms: u32, out: &mut Vec<RawMacosWinEvent>) {
        out.clear();
        let mut scratch = [RawMacosWinEvent::default(); 64];
        let n = unsafe {
            xb_macos_window_wait_events(
                self.window,
                timeout_ms,
                scratch.as_mut_ptr(),
                scratch.len(),
            )
        };
        if n > 0 {
            out.extend_from_slice(&scratch[..n]);
        }
    }

    /// Waits for AppKit window events while invoking `on_resize` synchronously inside macOS's
    /// modal live-resize loop (`windowDidResize:`), allowing fluid 60fps UI reflow while dragging.
    pub fn wait_events_with_live_resize<F>(
        &mut self,
        timeout_ms: u32,
        out: &mut Vec<RawMacosWinEvent>,
        mut on_resize: F,
    ) where
        F: FnMut(u32, u32, &mut dyn FnMut(&[u8], u32, u32)),
    {
        struct LiveResizeCtx<'a, F> {
            raw: *mut XbMetalPresenter,
            on_resize: &'a mut F,
        }
        struct ClearGuard(*mut XbMacosWindow);
        impl Drop for ClearGuard {
            fn drop(&mut self) {
                unsafe {
                    xb_macos_window_set_live_resize_callback(self.0, None, ptr::null_mut());
                }
            }
        }
        unsafe extern "C" fn trampoline<F>(dw: u32, dh: u32, userdata: *mut c_void)
        where
            F: FnMut(u32, u32, &mut dyn FnMut(&[u8], u32, u32)),
        {
            if userdata.is_null() {
                return;
            }
            let ctx = unsafe { &mut *(userdata as *mut LiveResizeCtx<'_, F>) };
            let raw = ctx.raw;
            let mut present = |rgba: &[u8], img_w: u32, img_h: u32| {
                if rgba.len() == (img_w * img_h * 4) as usize {
                    let mut err_buf = [0 as c_char; 128];
                    unsafe {
                        let _ = xb_metal_presenter_present_rgba(
                            raw,
                            rgba.as_ptr(),
                            img_w,
                            img_h,
                            dw,
                            dh,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        );
                    }
                }
            };
            (ctx.on_resize)(dw, dh, &mut present);
        }

        let mut ctx = LiveResizeCtx {
            raw: self.raw,
            on_resize: &mut on_resize,
        };
        unsafe {
            xb_macos_window_set_live_resize_callback(
                self.window,
                Some(trampoline::<F>),
                (&mut ctx as *mut LiveResizeCtx<'_, F>).cast::<c_void>(),
            );
        }
        let _guard = ClearGuard(self.window);
        self.wait_events(timeout_ms, out);
    }

    pub fn drawable_size(&self) -> (u32, u32) {
        let mut w: u32 = 1;
        let mut h: u32 = 1;
        unsafe { xb_macos_window_get_drawable_size(self.window, &mut w, &mut h) };
        (w.max(1), h.max(1))
    }

    pub fn present_rgba(&mut self, rgba: &[u8], img_w: u32, img_h: u32) -> Result<()> {
        let (dw, dh) = self.drawable_size();
        let mut err_buf = [0 as c_char; 256];
        let rc = unsafe {
            xb_metal_presenter_present_rgba(
                self.raw,
                rgba.as_ptr(),
                img_w,
                img_h,
                dw,
                dh,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc < 0 {
            bail!("{}", c_buf_to_string(&err_buf));
        }
        Ok(())
    }

    pub fn present_boot_screen(&mut self, rgba: &[u8]) -> Result<()> {
        self.present_rgba(rgba, BOOT_WIDTH, BOOT_HEIGHT)
    }

    pub fn present_frame(
        &mut self,
        frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        let started = Instant::now();
        let Some(cv_ptr) = frame.cv_pixel_buffer() else {
            bail!("Decoded frame did not carry a VideoToolbox CVPixelBuffer");
        };
        let (dw, dh) = self.drawable_size();
        let (hud_ptr, hud_dirty) = match hud_overlay {
            Some((rgba, dirty)) => (rgba.as_ptr(), i32::from(dirty)),
            None => (ptr::null(), 0),
        };
        let mut err_buf = [0 as c_char; 256];
        let rc = unsafe {
            xb_metal_presenter_present_cv_frame(
                self.raw,
                cv_ptr,
                dw,
                dh,
                hud_ptr,
                HUD_WIDTH,
                HUD_HEIGHT,
                hud_dirty,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc < 0 {
            bail!("{}", c_buf_to_string(&err_buf));
        }

        self.presented_frames += 1;
        self.last_video_dims = (frame.width, frame.height);
        self.last_present_us = started.elapsed().as_micros() as u64;
        Ok(())
    }

    pub fn present_cached_hud(&mut self, hud_overlay: Option<(&[u8], bool)>) -> Result<()> {
        let (dw, dh) = self.drawable_size();
        let (hud_ptr, hud_dirty) = match hud_overlay {
            Some((rgba, dirty)) => (rgba.as_ptr(), i32::from(dirty)),
            None => (ptr::null(), 0),
        };
        let mut err_buf = [0 as c_char; 256];
        let rc = unsafe {
            xb_metal_presenter_present_cached_hud(
                self.raw,
                dw,
                dh,
                hud_ptr,
                HUD_WIDTH,
                HUD_HEIGHT,
                hud_dirty,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc < 0 {
            bail!("{}", c_buf_to_string(&err_buf));
        }
        Ok(())
    }
}

impl Drop for MetalMacosPresenter {
    fn drop(&mut self) {
        // Destroy Metal presenter BEFORE tearing down the AppKit window & CAMetalLayer
        if !self.raw.is_null() {
            unsafe { xb_metal_presenter_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
        if !self.window.is_null() {
            unsafe { xb_macos_window_destroy(self.window) };
            self.window = ptr::null_mut();
        }
    }
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
