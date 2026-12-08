//! Direct Apple Metal zero-copy NV12 presenter (`CVMetalTextureCache` → `CAMetalLayer`).
//!
//! Mirrors `vulkan_linux.rs` on Steam Deck: owns an SDL2 Metal-capable window (for events,
//! focus, Retina HiDPI sizing, fullscreen, and gamepad input) while presenting VideoToolbox
//! `CVPixelBuffer`s directly via `IOSurface` with **zero RAM copies**.

use crate::render::hud::{BOOT_HEIGHT, BOOT_WIDTH, HUD_HEIGHT, HUD_WIDTH};
use crate::render::{PresentModePref, RenderConfig};
use crate::video::decoder::DecodedFrame;
use anyhow::{Result, anyhow, bail};
use sdl2::VideoSubsystem;
use sdl2::video::{FullscreenType, Window};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::time::Instant;

#[repr(C)]
struct XbMetalPresenter {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn SDL_Metal_CreateView(window: *mut sdl2::sys::SDL_Window) -> *mut c_void;
    fn SDL_Metal_GetLayer(view: *mut c_void) -> *mut c_void;
    fn SDL_Metal_DestroyView(view: *mut c_void);
    fn SDL_Metal_GetDrawableSize(
        window: *mut sdl2::sys::SDL_Window,
        w: *mut c_int,
        h: *mut c_int,
    );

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

pub struct MetalMacosPresenter {
    window: Window,
    metal_view: *mut c_void,
    raw: *mut XbMetalPresenter,
    backend_label: String,
    fullscreen: bool,
    pub presented_frames: u64,
    pub last_video_dims: (u32, u32),
    pub last_present_us: u64,
}

impl MetalMacosPresenter {
    pub fn new(video: &VideoSubsystem, cfg: &RenderConfig) -> Result<Self> {
        let mut builder = video.window(&cfg.title, cfg.initial_width, cfg.initial_height);
        builder
            .position_centered()
            .resizable()
            .allow_highdpi()
            .metal_view();
        if cfg.fullscreen {
            builder.fullscreen_desktop();
        }
        let window = builder
            .build()
            .map_err(|e| anyhow!("Failed to create Metal SDL2 window: {e}"))?;

        let metal_view = unsafe { SDL_Metal_CreateView(window.raw()) };
        if metal_view.is_null() {
            bail!("SDL_Metal_CreateView failed: {}", sdl2::get_error());
        }
        let cametal_layer = unsafe { SDL_Metal_GetLayer(metal_view) };
        if cametal_layer.is_null() {
            unsafe { SDL_Metal_DestroyView(metal_view) };
            bail!("SDL_Metal_GetLayer returned NULL");
        }

        let pm_int = match cfg.present_mode {
            PresentModePref::Fifo => 0,
            PresentModePref::Mailbox => 1,
            PresentModePref::Immediate => 2,
        };
        let mut dev_name_buf = [0 as c_char; 128];
        let mut err_buf = [0 as c_char; 512];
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
            unsafe { SDL_Metal_DestroyView(metal_view) };
            let msg = c_buf_to_string(&err_buf);
            bail!("Metal zero-copy presenter init failed: {msg}");
        }

        let dev_name = c_buf_to_string(&dev_name_buf);
        let backend_label = format!(
            "Metal ZERO-COPY ({dev_name}, {})",
            cfg.present_mode.label()
        );

        Ok(Self {
            window,
            metal_view,
            raw,
            backend_label,
            fullscreen: cfg.fullscreen,
            presented_frames: 0,
            last_video_dims: (0, 0),
            last_present_us: 0,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn set_window_title(&mut self, title: &str) {
        let _ = self.window.set_title(title);
    }

    pub fn toggle_fullscreen(&mut self) -> Result<bool> {
        let next = !self.fullscreen;
        let mode = if next {
            FullscreenType::Desktop
        } else {
            FullscreenType::Off
        };
        self.window
            .set_fullscreen(mode)
            .map_err(|e| anyhow!("Failed to toggle fullscreen: {e}"))?;
        self.fullscreen = next;
        Ok(next)
    }

    pub fn release_boot_texture(&mut self) {
        unsafe { xb_metal_presenter_release_boot_texture(self.raw) };
    }

    fn drawable_size(&self) -> (u32, u32) {
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        unsafe { SDL_Metal_GetDrawableSize(self.window.raw(), &mut w, &mut h) };
        (w.max(1) as u32, h.max(1) as u32)
    }

    pub fn present_boot_screen(&mut self, rgba: &[u8]) -> Result<()> {
        let (dw, dh) = self.drawable_size();
        let mut err_buf = [0 as c_char; 256];
        let rc = unsafe {
            xb_metal_presenter_present_rgba(
                self.raw,
                rgba.as_ptr(),
                BOOT_WIDTH,
                BOOT_HEIGHT,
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
        if !self.raw.is_null() {
            unsafe { xb_metal_presenter_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
        if !self.metal_view.is_null() {
            unsafe { SDL_Metal_DestroyView(self.metal_view) };
            self.metal_view = ptr::null_mut();
        }
    }
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
