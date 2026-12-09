use crate::render::hud::{BOOT_HEIGHT, BOOT_WIDTH, HUD_HEIGHT, HUD_WIDTH};
use crate::render::{PresentModePref, RenderConfig, compute_aspect_rect};
use crate::video::decoder::{DecodedFrame, PlaneFormat};
use anyhow::{Result, anyhow};
use sdl2::VideoSubsystem;
use sdl2::pixels::{Color, PixelFormatEnum};
use sdl2::rect::Rect;
use sdl2::render::{BlendMode, Canvas, Texture, TextureCreator};
use sdl2::video::{FullscreenType, Window, WindowContext};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::time::Instant;

const SDL_YUV_CONVERSION_BT709: c_int = 2;

unsafe extern "C" {
    fn SDL_SetYUVConversionMode(mode: c_int);

    fn SDL_UpdateNVTexture(
        texture: *mut sdl2::sys::SDL_Texture,
        rect: *const c_void,
        y_plane: *const u8,
        y_pitch: c_int,
        uv_plane: *const u8,
        uv_pitch: c_int,
    ) -> c_int;
}

/// Hardware-accelerated SDL2 NV12 / IYUV presenter.
///
/// Primary presenter on macOS (uses Apple Metal with direct NV12 texture upload from locked
/// `VideoToolbox` `CVPixelBuffer`s in Unified Memory), and clean fallback on Linux if Vulkan
/// zero-copy DMA-BUF is unavailable.
pub struct SdlPresenter {
    canvas: Canvas<Window>,
    backend_label: String,
    fullscreen: bool,
    pub presented_frames: u64,
    pub last_video_dims: (u32, u32),
    pub last_present_us: u64,
}

/// Reusable streaming GPU textures bound to `SdlPresenter`'s `TextureCreator`.
pub struct SdlTextureCache<'a> {
    creator: &'a TextureCreator<WindowContext>,
    texture: Option<Texture<'a>>,
    hud_texture: Option<Texture<'a>>,
    boot_texture: Option<Texture<'a>>,
    ui_texture: Option<Texture<'a>>,
    ui_width: u32,
    ui_height: u32,
    width: u32,
    height: u32,
    format: Option<PixelFormatEnum>,
}

impl<'a> SdlTextureCache<'a> {
    pub fn new(creator: &'a TextureCreator<WindowContext>) -> Self {
        Self {
            creator,
            texture: None,
            hud_texture: None,
            boot_texture: None,
            ui_texture: None,
            ui_width: 0,
            ui_height: 0,
            width: 0,
            height: 0,
            format: None,
        }
    }

    /// Drops the boot console & UI textures once the first video frame arrives (frees VRAM).
    pub fn release_boot_texture(&mut self) {
        self.boot_texture = None;
        self.ui_texture = None;
        self.ui_width = 0;
        self.ui_height = 0;
    }

    fn ensure_ui_texture(&mut self, w: u32, h: u32) -> Result<&mut Texture<'a>> {
        if self.ui_texture.is_none() || self.ui_width != w || self.ui_height != h {
            let tex = self
                .creator
                .create_texture_streaming(PixelFormatEnum::ABGR8888, w, h)
                .map_err(|e| anyhow!("SDL2 create UI texture ({w}x{h}) failed: {e}"))?;
            self.ui_texture = Some(tex);
            self.ui_width = w;
            self.ui_height = h;
        }
        Ok(self.ui_texture.as_mut().expect("ui texture initialized"))
    }

    fn ensure_boot_texture(&mut self) -> Result<&mut Texture<'a>> {
        if self.boot_texture.is_none() {
            let tex = self
                .creator
                .create_texture_streaming(PixelFormatEnum::ABGR8888, BOOT_WIDTH, BOOT_HEIGHT)
                .map_err(|e| anyhow!("SDL2 create boot console texture failed: {e}"))?;
            self.boot_texture = Some(tex);
        }
        Ok(self.boot_texture.as_mut().expect("boot texture initialized"))
    }

    fn ensure_hud_texture(&mut self) -> Result<&mut Texture<'a>> {
        if self.hud_texture.is_none() {
            // ABGR8888 matches [R, G, B, A] byte order on little-endian arm64 / x86_64.
            let mut tex = self
                .creator
                .create_texture_streaming(PixelFormatEnum::ABGR8888, HUD_WIDTH, HUD_HEIGHT)
                .map_err(|e| anyhow!("SDL2 create HUD texture failed: {e}"))?;
            tex.set_blend_mode(BlendMode::Blend);
            self.hud_texture = Some(tex);
        }
        Ok(self.hud_texture.as_mut().expect("hud texture initialized"))
    }

    fn ensure_texture(
        &mut self,
        width: u32,
        height: u32,
        format: PixelFormatEnum,
    ) -> Result<&mut Texture<'a>> {
        if self.texture.is_none()
            || self.width != width
            || self.height != height
            || self.format != Some(format)
        {
            let tex = self
                .creator
                .create_texture_streaming(format, width, height)
                .map_err(|e| anyhow!("SDL2 create_texture_streaming({format:?}, {width}x{height}) failed: {e}"))?;
            self.texture = Some(tex);
            self.width = width;
            self.height = height;
            self.format = Some(format);
        }
        Ok(self.texture.as_mut().expect("texture just initialized"))
    }
}

impl SdlPresenter {
    pub fn new(video: &VideoSubsystem, cfg: &RenderConfig) -> Result<Self> {
        // Xbox 1080p/1440p H.264 uses BT.709 color space; configure SDL2 Metal/GL YUV shader
        unsafe { SDL_SetYUVConversionMode(SDL_YUV_CONVERSION_BT709) };

        // Linear filtering for crisp 1440p -> display downscale/upscale
        let _ = sdl2::hint::set("SDL_RENDER_SCALE_QUALITY", "1");
        let _ = sdl2::hint::set(
            "SDL_RENDER_VSYNC",
            if cfg.present_mode == PresentModePref::Immediate {
                "0"
            } else {
                "1"
            },
        );

        let mut builder = video.window(&cfg.title, cfg.initial_width, cfg.initial_height);
        builder.position_centered().resizable().allow_highdpi();
        if cfg.fullscreen {
            builder.fullscreen_desktop();
        }
        let window = builder
            .build()
            .map_err(|e| anyhow!("Failed to create SDL2 window: {e}"))?;

        let mut canvas_builder = window.into_canvas().accelerated();
        if cfg.present_mode != PresentModePref::Immediate {
            canvas_builder = canvas_builder.present_vsync();
        }
        let mut canvas = canvas_builder
            .build()
            .map_err(|e| anyhow!("Failed to create hardware SDL2 canvas: {e}"))?;

        let driver = canvas.info().name.to_string();
        let backend_label = format!("SDL2/{driver} NV12 ({})", cfg.present_mode.label());

        canvas.set_draw_color(Color::RGB(0, 0, 0));
        canvas.clear();
        canvas.present();

        Ok(Self {
            canvas,
            backend_label,
            fullscreen: cfg.fullscreen,
            presented_frames: 0,
            last_video_dims: (0, 0),
            last_present_us: 0,
        })
    }

    pub fn texture_creator(&self) -> TextureCreator<WindowContext> {
        self.canvas.texture_creator()
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn set_window_title(&mut self, title: &str) {
        let _ = self.canvas.window_mut().set_title(title);
    }

    pub fn output_size(&self) -> (u32, u32) {
        self.canvas.window().size()
    }

    pub fn toggle_fullscreen(&mut self) -> Result<bool> {
        let next = !self.fullscreen;
        let mode = if next {
            FullscreenType::Desktop
        } else {
            FullscreenType::Off
        };
        self.canvas
            .window_mut()
            .set_fullscreen(mode)
            .map_err(|e| anyhow!("Failed to toggle fullscreen: {e}"))?;
        self.fullscreen = next;
        Ok(next)
    }

    pub fn present_frame<'a>(
        &mut self,
        cache: &mut SdlTextureCache<'a>,
        mut frame: DecodedFrame,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        let started = Instant::now();
        let locked = frame.lock_planes()?;
        let vid_w = locked.width();
        let vid_h = locked.height();

        match locked.planes() {
            PlaneFormat::Nv12 {
                y,
                y_pitch,
                uv,
                uv_pitch,
            } => {
                let tex = cache.ensure_texture(vid_w, vid_h, PixelFormatEnum::NV12)?;
                let ret = unsafe {
                    SDL_UpdateNVTexture(
                        tex.raw(),
                        ptr::null(),
                        y.as_ptr(),
                        y_pitch as c_int,
                        uv.as_ptr(),
                        uv_pitch as c_int,
                    )
                };
                if ret != 0 {
                    return Err(anyhow!(
                        "SDL_UpdateNVTexture failed: {}",
                        sdl2::get_error()
                    ));
                }
            }
            PlaneFormat::Yuv420p {
                y,
                y_pitch,
                u,
                u_pitch,
                v,
                v_pitch,
            } => {
                let tex = cache.ensure_texture(vid_w, vid_h, PixelFormatEnum::IYUV)?;
                tex.update_yuv(None, y, y_pitch, u, u_pitch, v, v_pitch)
                    .map_err(|e| anyhow!("SDL2 Texture::update_yuv failed: {e}"))?;
            }
        }
        drop(locked);

        self.draw_cached_and_present(cache, vid_w, vid_h, hud_overlay)?;

        self.presented_frames += 1;
        self.last_video_dims = (vid_w, vid_h);
        self.last_present_us = started.elapsed().as_micros() as u64;
        Ok(())
    }

    /// Re-presents the last uploaded video texture with an updated HUD overlay so toggling or
    /// refreshing the HUD remains instant even while incoming video frames are stalled.
    pub fn present_cached_hud<'a>(
        &mut self,
        cache: &mut SdlTextureCache<'a>,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        let (vid_w, vid_h) = if self.last_video_dims.0 > 0 && self.last_video_dims.1 > 0 {
            self.last_video_dims
        } else {
            (cache.width, cache.height)
        };
        self.draw_cached_and_present(cache, vid_w, vid_h, hud_overlay)
    }

    fn draw_cached_and_present<'a>(
        &mut self,
        cache: &mut SdlTextureCache<'a>,
        vid_w: u32,
        vid_h: u32,
        hud_overlay: Option<(&[u8], bool)>,
    ) -> Result<()> {
        let (out_w, out_h) = self
            .canvas
            .output_size()
            .map_err(|e| anyhow!("SDL2 canvas.output_size failed: {e}"))?;

        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
        self.canvas.clear();
        if let Some(ref tex) = cache.texture
            && vid_w > 0
            && vid_h > 0
        {
            let (dx, dy, dw, dh) = compute_aspect_rect(out_w, out_h, vid_w, vid_h);
            self.canvas
                .copy(tex, None, Some(Rect::new(dx, dy, dw, dh)))
                .map_err(|e| anyhow!("SDL2 canvas.copy failed: {e}"))?;
        }

        // Optional alpha-blended telemetry HUD (0 cost when toggled off)
        if let Some((rgba, dirty)) = hud_overlay {
            let hud_tex = cache.ensure_hud_texture()?;
            if dirty {
                hud_tex
                    .update(None, rgba, (HUD_WIDTH * 4) as usize)
                    .map_err(|e| anyhow!("SDL2 HUD texture update failed: {e}"))?;
            }
            let max_w = out_w.saturating_sub(32).max(1);
            let scale = (f64::from(max_w) / f64::from(HUD_WIDTH)).min(1.0);
            let draw_w = ((f64::from(HUD_WIDTH) * scale).round() as u32).max(1);
            let draw_h = ((f64::from(HUD_HEIGHT) * scale).round() as u32).max(1);
            self.canvas
                .copy(hud_tex, None, Some(Rect::new(16, 16, draw_w, draw_h)))
                .map_err(|e| anyhow!("SDL2 HUD copy failed: {e}"))?;
        }

        self.canvas.present();
        Ok(())
    }

    /// Presents the full-screen retro BIOS boot console while connecting (no video yet).
    pub fn present_boot_screen<'a>(
        &mut self,
        cache: &mut SdlTextureCache<'a>,
        rgba: &[u8],
    ) -> Result<()> {
        let (out_w, out_h) = self
            .canvas
            .output_size()
            .map_err(|e| anyhow!("SDL2 canvas.output_size failed: {e}"))?;
        let tex = cache.ensure_boot_texture()?;
        tex.update(None, rgba, (BOOT_WIDTH * 4) as usize)
            .map_err(|e| anyhow!("SDL2 boot texture update failed: {e}"))?;
        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
        self.canvas.clear();
        let (dx, dy, dw, dh) = compute_aspect_rect(out_w, out_h, BOOT_WIDTH, BOOT_HEIGHT);
        self.canvas
            .copy(tex, None, Some(Rect::new(dx, dy, dw, dh)))
            .map_err(|e| anyhow!("SDL2 boot copy failed: {e}"))?;
        self.canvas.present();
        Ok(())
    }

    /// Presents an arbitrary RGBA8888 UI frame (e.g. 1280x720 Xbox Cloud UI), aspect-fit.
    pub fn present_rgba<'a>(
        &mut self,
        cache: &mut SdlTextureCache<'a>,
        rgba: &[u8],
        img_w: u32,
        img_h: u32,
    ) -> Result<()> {
        let (out_w, out_h) = self
            .canvas
            .output_size()
            .map_err(|e| anyhow!("SDL2 canvas.output_size failed: {e}"))?;
        let tex = cache.ensure_ui_texture(img_w, img_h)?;
        tex.update(None, rgba, (img_w * 4) as usize)
            .map_err(|e| anyhow!("SDL2 UI texture update failed: {e}"))?;
        self.canvas.set_draw_color(Color::RGB(16, 16, 16));
        self.canvas.clear();
        let (dx, dy, dw, dh) = compute_aspect_rect(out_w, out_h, img_w, img_h);
        self.canvas
            .copy(tex, None, Some(Rect::new(dx, dy, dw, dh)))
            .map_err(|e| anyhow!("SDL2 UI copy failed: {e}"))?;
        self.canvas.present();
        Ok(())
    }
}
