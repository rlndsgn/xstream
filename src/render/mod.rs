pub mod cloud_ui;
pub mod gui_prompt;
pub mod hud;
#[cfg(target_os = "macos")]
pub mod metal_macos;
#[cfg(target_os = "android")]
pub mod openxr_android;
pub mod quest_xr;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
pub mod sdl_presenter;
pub mod spirv;
#[cfg(target_os = "android")]
pub mod vulkan_android;
#[cfg(target_os = "linux")]
pub mod vulkan_linux;

/// Swapchain / presentation timing preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentModePref {
    /// Strict VBlank-synchronized tear-free presentation (`VK_PRESENT_MODE_FIFO_KHR`, zero queue drift with 1-slot mailbox).
    Fifo,
    /// Tear-free triple-buffered latest-frame presentation (`VK_PRESENT_MODE_MAILBOX_KHR`).
    Mailbox,
    /// Lowest latency with tearing allowed (`VK_PRESENT_MODE_IMMEDIATE_KHR` / VSync off).
    Immediate,
}

impl PresentModePref {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fifo => "fifo",
            Self::Mailbox => "mailbox",
            Self::Immediate => "immediate",
        }
    }
}

/// Configuration for creating the streaming presentation window.
#[derive(Debug, Clone)]
pub struct RenderConfig {
    pub title: String,
    pub initial_width: u32,
    pub initial_height: u32,
    pub fullscreen: bool,
    pub present_mode: PresentModePref,
}

/// Computes a centered aspect-ratio-preserving destination rectangle `(x, y, w, h)`
/// inside `(win_w, win_h)` for a video frame of `(vid_w, vid_h)`.
pub fn compute_aspect_rect(win_w: u32, win_h: u32, vid_w: u32, vid_h: u32) -> (i32, i32, u32, u32) {
    if win_w == 0 || win_h == 0 || vid_w == 0 || vid_h == 0 {
        return (0, 0, win_w.max(1), win_h.max(1));
    }
    let win_aspect = f64::from(win_w) / f64::from(win_h);
    let vid_aspect = f64::from(vid_w) / f64::from(vid_h);
    // Snap edge-to-edge when aspect ratios match within 0.8% (eliminates 1px even-rounding seams
    // on Retina / 16:10 / arbitrary resized UI canvases while preserving real video letterboxing).
    if (win_aspect - vid_aspect).abs() / win_aspect < 0.008 {
        return (0, 0, win_w, win_h);
    }

    if win_aspect > vid_aspect {
        // Window is wider than video -> pillarbox
        let dst_h = win_h;
        let dst_w = ((f64::from(dst_h) * vid_aspect).round() as u32).clamp(1, win_w);
        let x = ((win_w - dst_w) / 2) as i32;
        (x, 0, dst_w, dst_h)
    } else {
        // Window is taller than video -> letterbox (e.g. 16:9 Xbox on 16:10 Steam Deck OLED 1280x800)
        let dst_w = win_w;
        let dst_h = ((f64::from(dst_w) / vid_aspect).round() as u32).clamp(1, win_h);
        let y = ((win_h - dst_h) / 2) as i32;
        (0, y, dst_w, dst_h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterboxes_16_9_xbox_cleanly_on_steam_deck_1280x800() {
        assert_eq!(compute_aspect_rect(1280, 800, 2560, 1440), (0, 40, 1280, 720));
    }

    #[test]
    fn pillarboxes_16_9_on_ultrawide() {
        assert_eq!(compute_aspect_rect(2560, 1080, 1920, 1080), (320, 0, 1920, 1080));
    }
}
