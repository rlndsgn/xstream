//! Native Microsoft Xbox Cloud Gaming (`xCloud`) storefront & library UI.
//!
//! Renders a crisp Full HD (`1920x1080`) vector-anti-aliased RGBA dashboard inspired by
//! `xbox.com/play` and modern Xbox / Fluent UI:
//! - Analytical Signed Distance Field (SDF) sub-pixel anti-aliasing on every rounded corner,
//!   pill, circle, card mask, icon, focus halo, and Gaussian-falloff soft drop shadow
//! - Optical cap-height vertical text centering across all fonts (`Avenir Next` / `SF Pro` on
//!   macOS, `Roboto` / `Noto Sans` / `Cantarell` on Linux/SteamOS)
//! - Smooth 60 fps damped animations for the sliding tab pill, expanding Remote Play label,
//!   and vertical/horizontal card row scrolling on Home, All Games, and Search
//! - Pre-baked background & hero vignette caches so animated frames stay ultra-lightweight
//!   (<2 ms/frame on CPU) and idle CPU usage drops to 0.0%.

use crate::auth::XCloudTier;
use crate::config::default_art_cache_dir;
use crate::input::MenuNav;
use crate::xcloud::{CloudCatalog, CloudGame, HydratedProduct, XCloudCatalogClient};
use fontdue::{Font, FontSettings};
use image::imageops::FilterType;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tokio::sync::Semaphore;

pub const CLOUD_UI_W: u32 = 1920;
pub const CLOUD_UI_H: u32 = 1080;

const MARGIN_X: i32 = 88;
const CARD_W: u32 = 260;
const CARD_H: u32 = 348;
const CARD_GAP: i32 = 26;
const HERO_W: u32 = CLOUD_UI_W;
const HERO_H: u32 = 550;

// Vertical layout geometry for smooth animated scrolling
const HOME_VIEW_TOP: i32 = 466;
const HOME_VIEW_BOTTOM: i32 = 944;
const HOME_ROW_STRIDE: f32 = 438.0;

const GRID_TOP: i32 = 186;
const GRID_VIEW_BOTTOM: i32 = 944;
const GRID_ROW_STRIDE: f32 = 374.0;
const RIGHT_RAIL_X: f32 = 1858.0;

const ALPHA_LABELS: [&str; 27] = [
    "#", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
];

const APP_ICON_PNG: &[u8] = include_bytes!("../../packaging/xstream-256.png");

/// Detected physical controller family for native button iconography in the dashboard UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControllerFamily {
    #[default]
    Xbox,
    PlayStation,
    Nintendo,
}

impl ControllerFamily {
    pub fn from_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("dualsense")
            || lower.contains("dualshock")
            || lower.contains("playstation")
            || lower.contains("sony")
            || lower.contains("ps4")
            || lower.contains("ps5")
        {
            Self::PlayStation
        } else if lower.contains("nintendo")
            || lower.contains("switch")
            || lower.contains("joy-con")
            || lower.contains("pro controller")
        {
            Self::Nintendo
        } else {
            Self::Xbox
        }
    }

    fn lb_label(self) -> &'static str {
        match self {
            Self::Xbox => "LB",
            Self::PlayStation => "L1",
            Self::Nintendo => "L",
        }
    }

    fn rb_label(self) -> &'static str {
        match self {
            Self::Xbox => "RB",
            Self::PlayStation => "R1",
            Self::Nintendo => "R",
        }
    }

    fn search_label(self) -> &'static str {
        match self {
            Self::Xbox => "Y",
            Self::PlayStation => "Tri",
            Self::Nintendo => "X",
        }
    }

    fn remote_label(self) -> &'static str {
        match self {
            Self::Xbox => "X",
            Self::PlayStation => "Sq",
            Self::Nintendo => "Y",
        }
    }
}

/// High-level action emitted by `CloudUi` back to `play.rs`.
#[derive(Debug, Clone)]
pub enum CloudUiAction {
    None,
    LaunchCloudGame(CloudGame),
    LaunchRemotePlay,
    BackToBootMenu,
    QuitApp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloudTab {
    Home,
    YourGames,
    AllGames,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FocusArea {
    /// 0=Home, 1=Your Games, 2=All Games, 3=Remote Play icon
    TopBar(usize),
    /// Centered Search input capsule on Your Games & All Games (selectable with Up/Down!)
    SearchBar,
    Content,
}

struct GameRow {
    heading: String,
    games: Vec<CloudGame>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HitTarget {
    Tab(CloudTab),
    RemotePlay,
    SearchBar,
    AlphaLetter(usize),
    ActionPlay,
    ActionBack,
    HomeCard { row: usize, col: usize },
    GridCard { index: usize },
}

#[derive(Debug, Clone, Copy)]
struct HitRect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    target: HitTarget,
}

impl HitRect {
    fn contains(&self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }
}

struct DecodedArt {
    key: String,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

/// Async non-blocking cover-art, hero-backdrop, & Gamerpic fetcher with OS disk cache.
struct ArtManager {
    cache_dir: PathBuf,
    client: Arc<XCloudCatalogClient>,
    sem: Arc<Semaphore>,
    tx: mpsc::Sender<DecodedArt>,
    rx: mpsc::Receiver<DecodedArt>,
    meta_tx: mpsc::Sender<HashMap<String, HydratedProduct>>,
    meta_rx: mpsc::Receiver<HashMap<String, HydratedProduct>>,
    meta_inflight: HashSet<String>,
    inflight: HashSet<String>,
    loaded: HashMap<String, DecodedArt>,
    rt_handle: Option<tokio::runtime::Handle>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    worker_thread: Option<std::thread::JoinHandle<()>>,
    wake_fn: Option<fn()>,
}

impl Drop for ArtManager {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.rt_handle = None;
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

impl ArtManager {
    fn new(wake_fn: Option<fn()>) -> Self {
        let cache_dir = default_art_cache_dir().unwrap_or_else(|_| PathBuf::from(".xstream_art"));
        let client = Arc::new(
            XCloudCatalogClient::new().expect("XCloudCatalogClient HTTP builder should succeed"),
        );
        let (tx, rx) = mpsc::channel();
        let (meta_tx, meta_rx) = mpsc::channel();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let (handle_tx, handle_rx) = mpsc::channel::<Option<tokio::runtime::Handle>>();

        let worker_thread = std::thread::Builder::new()
            .name("xstream-art-io".into())
            .spawn(move || {
                let Ok(bg_rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    let _ = handle_tx.send(None);
                    return;
                };
                let _ = handle_tx.send(Some(bg_rt.handle().clone()));
                bg_rt.block_on(async move {
                    let _ = shutdown_rx.await;
                });
            })
            .ok();

        let rt_handle = handle_rx.recv().ok().flatten();

        Self {
            cache_dir,
            client,
            sem: Arc::new(Semaphore::new(8)),
            tx,
            rx,
            meta_tx,
            meta_rx,
            meta_inflight: HashSet::new(),
            inflight: HashSet::new(),
            loaded: HashMap::new(),
            rt_handle,
            shutdown_tx: Some(shutdown_tx),
            worker_thread,
            wake_fn,
        }
    }

    fn drain_completed(&mut self) -> (bool, Vec<(String, HydratedProduct)>) {
        let mut any = false;
        while let Ok(art) = self.rx.try_recv() {
            self.inflight.remove(&art.key);
            self.loaded.insert(art.key.clone(), art);
            any = true;
        }
        let mut meta_updates = Vec::new();
        while let Ok(map) = self.meta_rx.try_recv() {
            for (pid, meta) in map {
                self.meta_inflight.remove(&pid);
                meta_updates.push((pid, meta));
                any = true;
            }
        }
        (any, meta_updates)
    }

    fn request_metadata(&mut self, pids: Vec<String>, market: String, locale: String) {
        let Some(rt_handle) = self.rt_handle.as_ref() else {
            return;
        };
        let needed: Vec<String> = pids
            .into_iter()
            .filter(|pid| pid.len() == 12 && !self.meta_inflight.contains(pid))
            .collect();
        if needed.is_empty() {
            return;
        }
        for pid in &needed {
            self.meta_inflight.insert(pid.clone());
        }
        let client = Arc::clone(&self.client);
        let tx = self.meta_tx.clone();
        let wake_fn = self.wake_fn;
        rt_handle.spawn(async move {
            if let Ok(map) = client.hydrate_products(&needed, &market, &locale).await
                && !map.is_empty()
            {
                let _ = tx.send(map);
                if let Some(wake) = wake_fn {
                    wake();
                }
            }
        });
    }

    fn get(&self, key: &str) -> Option<&DecodedArt> {
        self.loaded.get(key)
    }

    fn request(&mut self, key: String, url: String, target_w: u32, target_h: u32) {
        let Some(rt_handle) = self.rt_handle.as_ref() else {
            return;
        };
        if self.loaded.contains_key(&key) || self.inflight.contains(&key) {
            return;
        }
        self.inflight.insert(key.clone());
        let cache_dir = self.cache_dir.clone();
        let client = Arc::clone(&self.client);
        let sem = Arc::clone(&self.sem);
        let tx = self.tx.clone();
        let wake_fn = self.wake_fn;

        rt_handle.spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                return;
            };
            let Ok(bytes) = client.fetch_cached_image_bytes(&cache_dir, &key, &url).await else {
                return;
            };
            let decoded = tokio::task::spawn_blocking(move || {
                let img = image::load_from_memory(&bytes).ok()?;
                let resized = img.resize_to_fill(target_w, target_h, FilterType::Triangle);
                let rgba = resized.to_rgba8();
                Some(DecodedArt {
                    key,
                    width: rgba.width(),
                    height: rgba.height(),
                    rgba: rgba.into_raw(),
                })
            })
            .await
            .ok()
            .flatten();

            if let Some(art) = decoded {
                let _ = tx.send(art);
                if let Some(wake) = wake_fn {
                    wake();
                }
            }
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FontWeight {
    Regular,
    SemiBold,
    Bold,
}

struct CachedGlyph {
    width: usize,
    height: usize,
    xmin: i32,
    ymin: i32,
    advance: f32,
    bitmap: Vec<u8>,
}

/// Crisp modern geometric sans-serif renderer with exact optical cap-height centering.
struct UiFont {
    regular: Option<Font>,
    semibold: Option<Font>,
    bold: Option<Font>,
    cache: HashMap<(char, u16, FontWeight), CachedGlyph>,
}

impl UiFont {
    fn load_system() -> Self {
        let load_face = |path: &str, collection_index: u32| -> Option<Font> {
            let bytes = std::fs::read(path).ok()?;
            let settings = FontSettings {
                collection_index,
                scale: 48.0,
                ..FontSettings::default()
            };
            Font::from_bytes(bytes, settings).ok()
        };

        let regular_candidates: &[(&str, u32)] = &[
            ("/System/Library/Fonts/Avenir Next.ttc", 7),
            ("/System/Library/Fonts/SFNS.ttf", 0),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/usr/share/fonts/TTF/Roboto-Regular.ttf", 0),
            ("/usr/share/fonts/truetype/roboto/Roboto-Regular.ttf", 0),
            ("/usr/share/fonts/noto/NotoSans-Regular.ttf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
            ("/usr/share/fonts/cantarell/Cantarell-Regular.otf", 0),
            ("/usr/share/fonts/liberation/LiberationSans-Regular.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
            ("/usr/share/fonts/TTF/DejaVuSans.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
        ];
        let semibold_candidates: &[(&str, u32)] = &[
            ("/System/Library/Fonts/Avenir Next.ttc", 2),
            ("/System/Library/Fonts/Avenir Next.ttc", 5),
            ("/usr/share/fonts/TTF/Roboto-Medium.ttf", 0),
            ("/usr/share/fonts/truetype/roboto/Roboto-Medium.ttf", 0),
            ("/usr/share/fonts/noto/NotoSans-SemiBold.ttf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf", 0),
            ("/usr/share/fonts/cantarell/Cantarell-Bold.otf", 0),
        ];
        let bold_candidates: &[(&str, u32)] = &[
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/usr/share/fonts/TTF/Roboto-Bold.ttf", 0),
            ("/usr/share/fonts/truetype/roboto/Roboto-Bold.ttf", 0),
            ("/usr/share/fonts/noto/NotoSans-Bold.ttf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
            ("/usr/share/fonts/cantarell/Cantarell-Bold.otf", 0),
            ("/usr/share/fonts/liberation/LiberationSans-Bold.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
            ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
            ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ];

        let load_first = |list: &[(&str, u32)]| -> Option<Font> {
            for &(p, idx) in list {
                if let Some(f) = load_face(p, idx) {
                    return Some(f);
                }
            }
            None
        };

        let regular = load_first(regular_candidates);
        let semibold = load_first(semibold_candidates);
        let bold = load_first(bold_candidates);
        Self {
            regular,
            semibold,
            bold,
            cache: HashMap::with_capacity(768),
        }
    }

    fn glyph(&mut self, ch: char, px_size: u16, weight: FontWeight) -> Option<&CachedGlyph> {
        let key = (ch, px_size, weight);
        if !self.cache.contains_key(&key) {
            let font = match weight {
                FontWeight::Bold => self
                    .bold
                    .as_ref()
                    .or(self.semibold.as_ref())
                    .or(self.regular.as_ref()),
                FontWeight::SemiBold => self
                    .semibold
                    .as_ref()
                    .or(self.bold.as_ref())
                    .or(self.regular.as_ref()),
                FontWeight::Regular => self.regular.as_ref().or(self.semibold.as_ref()),
            }?;
            let (metrics, bitmap) = font.rasterize(ch, f32::from(px_size));
            self.cache.insert(
                key,
                CachedGlyph {
                    width: metrics.width,
                    height: metrics.height,
                    xmin: metrics.xmin,
                    ymin: metrics.ymin,
                    advance: metrics.advance_width,
                    bitmap,
                },
            );
        }
        self.cache.get(&key)
    }

    /// Exact optical cap height above baseline (from rasterized `'H'`), so vertically centered
    /// text sits dead-center inside pills, buttons, bumpers, and next to icons on every font.
    fn cap_height(&mut self, px_size: u16, weight: FontWeight) -> f32 {
        if let Some(g) = self.glyph('H', px_size, weight) {
            (g.height as i32 + g.ymin).max(1) as f32
        } else {
            f32::from(px_size) * 0.72
        }
    }

    fn measure(&mut self, text: &str, px_size: u16, weight: FontWeight) -> i32 {
        if self.regular.is_none() && self.bold.is_none() {
            let scale = (px_size / 8).max(1) as i32;
            return (text.chars().count() as i32) * 6 * scale;
        }
        let mut w = 0.0f32;
        for ch in text.chars() {
            if let Some(g) = self.glyph(ch, px_size, weight) {
                w += g.advance;
            }
        }
        w.ceil() as i32
    }

    /// Draws text using an explicit baseline Y, clipped vertically to `[clip_y0, clip_y1)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_at_baseline_clipped(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        baseline: i32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
        clip_y0: i32,
        clip_y1: i32,
    ) {
        if color[3] == 0 {
            return;
        }
        if self.regular.is_none() && self.bold.is_none() {
            let scale = (px_size / 8).max(1) as u32;
            let top = (baseline - (px_size as i32)).max(0) as u32;
            draw_bitmap_fallback(rgba, buf_w, buf_h, x.max(0) as u32, top, text, scale, color);
            return;
        }
        let y_min = clip_y0.max(0);
        let y_max = clip_y1.min(buf_h as i32);
        let mut pen_x = x as f32;
        for ch in text.chars() {
            let Some(g) = self.glyph(ch, px_size, weight) else {
                continue;
            };
            let gx0 = pen_x.round() as i32 + g.xmin;
            let gy0 = baseline - g.height as i32 - g.ymin;
            let gw = g.width;
            let gh = g.height;
            let alpha_mul = u32::from(color[3]);
            for row in 0..gh {
                let py = gy0 + row as i32;
                if py < y_min || py >= y_max {
                    continue;
                }
                let row_off = (py as u32 * buf_w) as usize;
                let g_off = row * gw;
                for col in 0..gw {
                    let cov = u32::from(g.bitmap[g_off + col]);
                    if cov == 0 {
                        continue;
                    }
                    let px = gx0 + col as i32;
                    if px < 0 || px >= buf_w as i32 {
                        continue;
                    }
                    let a = (cov * alpha_mul) / 255;
                    let idx = (row_off + px as usize) * 4;
                    blend_pixel(&mut rgba[idx..idx + 4], color[0], color[1], color[2], a as u8);
                }
            }
            pen_x += g.advance;
        }
    }

    /// Draws text optically vertically centered around `center_y`!
    #[allow(clippy::too_many_arguments)]
    fn draw_vcenter(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        center_y: f32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
    ) {
        let cap = self.cap_height(px_size, weight);
        let baseline = (center_y + cap * 0.5).round() as i32;
        self.draw_at_baseline_clipped(
            rgba,
            buf_w,
            buf_h,
            x,
            baseline,
            text,
            px_size,
            weight,
            color,
            0,
            buf_h as i32,
        );
    }

    /// Draws text optically centered both horizontally around `center_x` and vertically around `center_y`.
    #[allow(clippy::too_many_arguments)]
    fn draw_center_xy(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        center_x: f32,
        center_y: f32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
    ) {
        let tw = self.measure(text, px_size, weight);
        let x = (center_x - tw as f32 * 0.5).round() as i32;
        self.draw_vcenter(rgba, buf_w, buf_h, x, center_y, text, px_size, weight, color);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_clipped(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        y: i32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
        clip_y0: i32,
        clip_y1: i32,
    ) {
        let cap = self.cap_height(px_size, weight);
        let baseline = y + cap.round() as i32;
        self.draw_at_baseline_clipped(
            rgba, buf_w, buf_h, x, baseline, text, px_size, weight, color, clip_y0, clip_y1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        y: i32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
    ) {
        self.draw_clipped(rgba, buf_w, buf_h, x, y, text, px_size, weight, color, 0, buf_h as i32);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ellipsized_clipped(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        y: i32,
        max_w: i32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
        clip_y0: i32,
        clip_y1: i32,
    ) {
        if self.measure(text, px_size, weight) <= max_w {
            self.draw_clipped(rgba, buf_w, buf_h, x, y, text, px_size, weight, color, clip_y0, clip_y1);
            return;
        }
        let mut out = String::new();
        for ch in text.chars() {
            out.push(ch);
            let test = format!("{out}...");
            if self.measure(&test, px_size, weight) > max_w {
                out.pop();
                break;
            }
        }
        out.push_str("...");
        self.draw_clipped(rgba, buf_w, buf_h, x, y, &out, px_size, weight, color, clip_y0, clip_y1);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ellipsized(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        y: i32,
        max_w: i32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
    ) {
        self.draw_ellipsized_clipped(
            rgba,
            buf_w,
            buf_h,
            x,
            y,
            max_w,
            text,
            px_size,
            weight,
            color,
            0,
            buf_h as i32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ellipsized_vcenter(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        center_y: f32,
        max_w: i32,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
    ) {
        if self.measure(text, px_size, weight) <= max_w {
            self.draw_vcenter(rgba, buf_w, buf_h, x, center_y, text, px_size, weight, color);
            return;
        }
        let mut out = String::new();
        for ch in text.chars() {
            out.push(ch);
            let test = format!("{out}...");
            if self.measure(&test, px_size, weight) > max_w {
                out.pop();
                break;
            }
        }
        out.push_str("...");
        self.draw_vcenter(rgba, buf_w, buf_h, x, center_y, &out, px_size, weight, color);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_wrapped(
        &mut self,
        rgba: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        x: i32,
        y: i32,
        max_w: i32,
        max_lines: usize,
        text: &str,
        px_size: u16,
        weight: FontWeight,
        color: [u8; 4],
    ) {
        let line_h = (f32::from(px_size) * 1.42).round() as i32;
        let mut lines: Vec<String> = Vec::new();
        let mut cur = String::new();
        for word in text.split_whitespace() {
            let candidate = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && self.measure(&candidate, px_size, weight) > max_w {
                lines.push(std::mem::take(&mut cur));
                if lines.len() >= max_lines {
                    break;
                }
                cur = word.to_string();
            } else {
                cur = candidate;
            }
        }
        if !cur.is_empty() && lines.len() < max_lines {
            lines.push(cur);
        }
        for (i, line) in lines.iter().enumerate() {
            let ly = y + (i as i32) * line_h;
            if i + 1 == max_lines || self.measure(line, px_size, weight) > max_w {
                self.draw_ellipsized(rgba, buf_w, buf_h, x, ly, max_w, line, px_size, weight, color);
            } else {
                self.draw(rgba, buf_w, buf_h, x, ly, line, px_size, weight, color);
            }
        }
    }
}

fn decode_embedded_app_icon(size: u32) -> Option<DecodedArt> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?;
    let resized = img.resize_exact(size, size, FilterType::Lanczos3);
    let rgba = resized.to_rgba8();
    Some(DecodedArt {
        key: "app_icon".into(),
        width: rgba.width(),
        height: rgba.height(),
        rgba: rgba.into_raw(),
    })
}

fn bake_ambient_background() -> Vec<u8> {
    let mut bg = vec![0u8; (CLOUD_UI_W * CLOUD_UI_H * 4) as usize];
    for y in 0..CLOUD_UI_H {
        let t = y as f32 / CLOUD_UI_H as f32;
        let r = (20.0 - 7.0 * t).round() as u8;
        let g = (24.0 - 9.0 * t).round() as u8;
        let b = (30.0 - 11.0 * t).round() as u8;
        let row = (y * CLOUD_UI_W) as usize;
        for x in 0..CLOUD_UI_W as usize {
            let idx = (row + x) * 4;
            bg[idx] = r;
            bg[idx + 1] = g;
            bg[idx + 2] = b;
            bg[idx + 3] = 255;
        }
    }
    draw_radial_glow(&mut bg, CLOUD_UI_W, CLOUD_UI_H, 960.0, -80.0, 780.0, [20, 128, 42, 34]);
    bg
}

/// Interactive native Xbox Cloud Gaming storefront state + 1920x1080 vector-AA RGBA renderer.
pub struct CloudUi {
    pub rgba: Vec<u8>,
    bg_cache: Vec<u8>,
    hero_cache_key: String,
    hero_cache: Vec<u8>,
    catalog: CloudCatalog,
    has_xbox: bool,
    _xbox_label: Option<String>,
    can_back_to_boot: bool,
    controller: ControllerFamily,
    tab: CloudTab,
    focus: FocusArea,
    rows: Vec<GameRow>,
    /// Alphabetically sorted lists for the `Your Games` and `All Games` grids (A-Z rail).
    your_games_alpha: Vec<CloudGame>,
    all_games_alpha: Vec<CloudGame>,
    sel_row: usize,
    sel_col_per_row: Vec<usize>,
    scroll_col_per_row: Vec<usize>,
    grid_sel: usize,
    grid_scroll_row: usize,
    search_query: String,
    search_active: bool,
    pending_keyboard_req: Option<bool>,
    toast_msg: Option<(String, Instant)>,
    hit_rects: Vec<HitRect>,
    hover_target: Option<HitTarget>,
    font: UiFont,
    app_icon: Option<DecodedArt>,
    art: ArtManager,
    dirty: bool,
    last_hero_pid: String,

    // Smooth 60 fps damped animation state
    last_tick: Instant,
    tab_pill_x: f32,
    tab_pill_w: f32,
    tab_pill_initialized: bool,
    remote_expand_t: f32,
    home_row_scroll_y: f32,
    home_col_scroll_x: Vec<f32>,
    grid_scroll_y: f32,
    animating: bool,
}

impl CloudUi {
    pub fn new(
        catalog: CloudCatalog,
        has_xbox: bool,
        xbox_label: Option<String>,
        can_back_to_boot: bool,
        controller: ControllerFamily,
        wake_fn: Option<fn()>,
    ) -> Self {
        let mut rows = Vec::new();
        if !catalog.playable_now.is_empty() {
            let heading = if catalog.has_gamepass_sub {
                "Playable with Game Pass".into()
            } else {
                format!("Your Playable Cloud Games ({})", catalog.playable_now.len())
            };
            rows.push(GameRow {
                heading,
                games: catalog.playable_now.iter().take(24).cloned().collect(),
            });
        }
        if !catalog.jump_back_in.is_empty() {
            let heading = if catalog.tier == XCloudTier::FreeToPlay && !catalog.has_gamepass_sub {
                "Free to Play on Cloud".into()
            } else {
                "Jump Back In".into()
            };
            rows.push(GameRow {
                heading,
                games: catalog.jump_back_in.clone(),
            });
        }
        if !catalog.recently_added.is_empty() {
            rows.push(GameRow {
                heading: "Recently Added to Cloud".into(),
                games: catalog.recently_added.clone(),
            });
        }
        if !catalog.popular_gamepass.is_empty() {
            rows.push(GameRow {
                heading: "Popular on Xbox Cloud Gaming".into(),
                games: catalog.popular_gamepass.clone(),
            });
        }
        if rows.is_empty() && !catalog.all_games.is_empty() {
            rows.push(GameRow {
                heading: "Available Cloud Games".into(),
                games: catalog.all_games.clone(),
            });
        }

        let row_count = rows.len().max(1);
        let mut art = ArtManager::new(wake_fn);
        if let Some(ref pic_url) = catalog.gamerpic_url {
            art.request("user_gamerpic".into(), pic_url.clone(), 88, 88);
        }

        let mut your_games_alpha = catalog.playable_now.clone();
        your_games_alpha.sort_by(|a, b| sort_key_title(&a.title).cmp(&sort_key_title(&b.title)));
        let mut all_games_alpha = catalog.all_games.clone();
        all_games_alpha.sort_by(|a, b| sort_key_title(&a.title).cmp(&sort_key_title(&b.title)));

        let bg_cache = bake_ambient_background();
        let mut ui = Self {
            rgba: vec![0u8; (CLOUD_UI_W * CLOUD_UI_H * 4) as usize],
            bg_cache,
            hero_cache_key: String::new(),
            hero_cache: Vec::new(),
            catalog,
            has_xbox,
            _xbox_label: xbox_label,
            can_back_to_boot,
            controller,
            tab: CloudTab::Home,
            focus: FocusArea::Content,
            rows,
            your_games_alpha,
            all_games_alpha,
            sel_row: 0,
            sel_col_per_row: vec![0; row_count],
            scroll_col_per_row: vec![0; row_count],
            grid_sel: 0,
            grid_scroll_row: 0,
            search_query: String::new(),
            search_active: false,
            pending_keyboard_req: None,
            toast_msg: None,
            hit_rects: Vec::with_capacity(64),
            hover_target: None,
            font: UiFont::load_system(),
            app_icon: decode_embedded_app_icon(42),
            art,
            dirty: true,
            last_hero_pid: String::new(),
            last_tick: Instant::now(),
            tab_pill_x: 0.0,
            tab_pill_w: 0.0,
            tab_pill_initialized: false,
            remote_expand_t: 0.0,
            home_row_scroll_y: 0.0,
            home_col_scroll_x: vec![0.0; row_count],
            grid_scroll_y: 0.0,
            animating: false,
        };
        ui.prefetch_visible_art();
        ui
    }

    pub fn set_controller_family(&mut self, family: ControllerFamily) {
        if self.controller != family {
            self.controller = family;
            self.dirty = true;
        }
    }

    pub fn is_animating(&self) -> bool {
        self.animating
    }

    /// Consumes a pending virtual keyboard open/close request (triggers Steam Deck OSK on SteamOS).
    pub fn take_keyboard_request(&mut self) -> Option<bool> {
        self.pending_keyboard_req.take()
    }

    fn set_search_active(&mut self, active: bool) {
        if self.search_active != active {
            self.search_active = active;
            self.pending_keyboard_req = Some(active);
            self.dirty = true;
        }
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some((msg.into(), Instant::now()));
        self.dirty = true;
    }

    fn compute_centered_tab_geometry(&mut self) -> (i32, i32, [(CloudTab, &'static str, i32, i32); 3]) {
        const LABELS: [(CloudTab, &str); 3] = [
            (CloudTab::Home, "Home"),
            (CloudTab::YourGames, "Your Games"),
            (CloudTab::AllGames, "All Games"),
        ];
        let mut widths = [0i32; 3];
        let mut total_w = 12;
        for (i, &(_, lbl)) in LABELS.iter().enumerate() {
            let w = (self.font.measure(lbl, 19, FontWeight::SemiBold) + 44).max(112);
            widths[i] = w;
            total_w += w;
        }
        total_w += 8;
        let track_x = (CLOUD_UI_W as i32 - total_w) / 2;
        let mut cx = track_x + 6;
        let mut out = [
            (CloudTab::Home, "Home", 0, 0),
            (CloudTab::YourGames, "Your Games", 0, 0),
            (CloudTab::AllGames, "All Games", 0, 0),
        ];
        for i in 0..3 {
            out[i] = (LABELS[i].0, LABELS[i].1, cx, widths[i]);
            cx += widths[i] + 4;
        }
        (track_x, total_w, out)
    }

    /// Polls background artwork/metadata & advances smooth 60fps UI animations.
    pub fn tick(&mut self) -> bool {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().clamp(0.001, 0.05);
        self.last_tick = now;

        let (art_dirty, meta_updates) = self.art.drain_completed();
        if art_dirty {
            // Invalidate pre-baked hero if newly downloaded art matches current hero
            self.hero_cache_key.clear();
            self.dirty = true;
        }
        if !meta_updates.is_empty() {
            for (pid, meta) in meta_updates {
                let apply = |g: &mut CloudGame| {
                    if g.product_id == pid {
                        g.title = meta.title.clone();
                        g.publisher = meta.publisher.clone();
                        g.description = meta.description.clone();
                        g.categories = meta.categories.clone();
                        g.poster_url = meta.poster_url.clone();
                        g.hero_url = meta.hero_url.clone();
                    }
                };
                for g in &mut self.catalog.all_games {
                    apply(g);
                }
                for g in &mut self.your_games_alpha {
                    apply(g);
                }
                for g in &mut self.all_games_alpha {
                    apply(g);
                }
                for row in &mut self.rows {
                    for g in &mut row.games {
                        apply(g);
                    }
                }
            }
            self.prefetch_visible_art();
        }

        let mut still_anim = false;
        let smooth = 1.0 - (-dt * 16.0).exp();

        // 1. Smooth tab pill glide
        let (_, _, tabs) = self.compute_centered_tab_geometry();
        let (_, _, target_x, target_w) = tabs[self.tab_index()];
        let tx = target_x as f32;
        let tw = target_w as f32;
        if !self.tab_pill_initialized {
            self.tab_pill_x = tx;
            self.tab_pill_w = tw;
            self.tab_pill_initialized = true;
        } else if (self.tab_pill_x - tx).abs() > 0.35 || (self.tab_pill_w - tw).abs() > 0.35 {
            self.tab_pill_x += (tx - self.tab_pill_x) * smooth;
            self.tab_pill_w += (tw - self.tab_pill_w) * smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.tab_pill_x = tx;
            self.tab_pill_w = tw;
        }

        // 2. Smooth Remote Play pill label expansion (only on active focus/hover)
        let remote_active = self.focus == FocusArea::TopBar(3)
            || self.hover_target == Some(HitTarget::RemotePlay);
        let target_expand = if remote_active { 1.0f32 } else { 0.0f32 };
        if (self.remote_expand_t - target_expand).abs() > 0.008 {
            self.remote_expand_t += (target_expand - self.remote_expand_t) * smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.remote_expand_t = target_expand;
        }

        // 3. Smooth vertical row sliding on Home
        let target_home_y = (self.sel_row as f32) * HOME_ROW_STRIDE;
        if (self.home_row_scroll_y - target_home_y).abs() > 0.5 {
            self.home_row_scroll_y += (target_home_y - self.home_row_scroll_y) * smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.home_row_scroll_y = target_home_y;
        }

        // 4. Smooth horizontal carousel gliding on Home
        let step_x = (CARD_W as i32 + CARD_GAP) as f32;
        for (i, cur_x) in self.home_col_scroll_x.iter_mut().enumerate() {
            let target_x = self.scroll_col_per_row.get(i).copied().unwrap_or(0) as f32 * step_x;
            if (*cur_x - target_x).abs() > 0.5 {
                *cur_x += (target_x - *cur_x) * smooth;
                self.dirty = true;
                still_anim = true;
            } else {
                *cur_x = target_x;
            }
        }

        // 5. Smooth vertical grid scrolling on All Games & Search
        let target_grid_y = (self.grid_scroll_row as f32) * GRID_ROW_STRIDE;
        if (self.grid_scroll_y - target_grid_y).abs() > 0.5 {
            self.grid_scroll_y += (target_grid_y - self.grid_scroll_y) * smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.grid_scroll_y = target_grid_y;
        }

        self.animating = still_anim;

        if let Some((_, since)) = &self.toast_msg
            && since.elapsed().as_secs() >= 4
        {
            self.toast_msg = None;
            self.dirty = true;
        }
        self.dirty
    }

    pub fn handle_nav(&mut self, nav: MenuNav) -> CloudUiAction {
        if !nav.any() {
            return CloudUiAction::None;
        }
        self.dirty = true;

        if nav.lb {
            self.switch_tab(match self.tab {
                CloudTab::Home => CloudTab::AllGames,
                CloudTab::YourGames => CloudTab::Home,
                CloudTab::AllGames => CloudTab::YourGames,
            });
            return CloudUiAction::None;
        }
        if nav.rb {
            self.switch_tab(match self.tab {
                CloudTab::Home => CloudTab::YourGames,
                CloudTab::YourGames => CloudTab::AllGames,
                CloudTab::AllGames => CloudTab::Home,
            });
            return CloudUiAction::None;
        }
        if nav.x && self.has_xbox && !self.search_active {
            return CloudUiAction::LaunchRemotePlay;
        }
        if nav.y && !self.search_active {
            if self.tab == CloudTab::Home {
                self.switch_tab(CloudTab::AllGames);
            }
            self.focus = FocusArea::SearchBar;
            self.set_search_active(true);
            return CloudUiAction::None;
        }
        if nav.back {
            return self.handle_back_action();
        }

        match self.focus {
            FocusArea::TopBar(idx) => {
                let max_idx = if self.has_xbox { 3 } else { 2 };
                if nav.left && idx > 0 {
                    self.focus = FocusArea::TopBar(idx - 1);
                } else if nav.right && idx < max_idx {
                    self.focus = FocusArea::TopBar(idx + 1);
                } else if nav.down {
                    self.focus = if self.tab == CloudTab::Home {
                        FocusArea::Content
                    } else {
                        FocusArea::SearchBar
                    };
                } else if nav.confirm {
                    match idx {
                        0 => self.switch_tab(CloudTab::Home),
                        1 => self.switch_tab(CloudTab::YourGames),
                        2 => self.switch_tab(CloudTab::AllGames),
                        3 if self.has_xbox => return CloudUiAction::LaunchRemotePlay,
                        _ => {}
                    }
                }
            }
            FocusArea::SearchBar => {
                if nav.up {
                    self.set_search_active(false);
                    self.focus = FocusArea::TopBar(self.tab_index());
                } else if nav.down {
                    self.set_search_active(false);
                    self.focus = FocusArea::Content;
                } else if nav.confirm {
                    if self.search_active {
                        self.set_search_active(false);
                        self.focus = FocusArea::Content;
                    } else {
                        self.set_search_active(true);
                    }
                }
            }
            FocusArea::Content => match self.tab {
                CloudTab::Home => {
                    if self.rows.is_empty() {
                        if nav.up {
                            self.focus = FocusArea::TopBar(0);
                        }
                        return CloudUiAction::None;
                    }
                    let row_len = self.rows[self.sel_row].games.len();
                    let col = &mut self.sel_col_per_row[self.sel_row];
                    if nav.left && *col > 0 {
                        *col -= 1;
                    } else if nav.right && *col + 1 < row_len {
                        *col += 1;
                    } else if nav.up {
                        if self.sel_row > 0 {
                            self.sel_row -= 1;
                        } else {
                            self.focus = FocusArea::TopBar(self.tab_index());
                        }
                    } else if nav.down {
                        if self.sel_row + 1 < self.rows.len() {
                            self.sel_row += 1;
                        }
                    } else if nav.confirm {
                        return self.activate_selected_game();
                    }
                    self.clamp_home_scroll();
                }
                CloudTab::YourGames | CloudTab::AllGames => {
                    const COLS: usize = 6;
                    let total = self.filtered_grid_games().len();
                    if total == 0 {
                        if nav.up {
                            self.focus = FocusArea::SearchBar;
                        }
                        return CloudUiAction::None;
                    }
                    if self.grid_sel >= total {
                        self.grid_sel = total - 1;
                    }
                    if nav.left && self.grid_sel % COLS > 0 {
                        self.grid_sel -= 1;
                    } else if nav.right && self.grid_sel + 1 < total && self.grid_sel % COLS < COLS - 1 {
                        self.grid_sel += 1;
                    } else if nav.up {
                        if self.grid_sel >= COLS {
                            self.grid_sel -= COLS;
                        } else {
                            self.focus = FocusArea::SearchBar;
                        }
                    } else if nav.down {
                        if self.grid_sel + COLS < total {
                            self.grid_sel += COLS;
                        } else if self.grid_sel / COLS < (total - 1) / COLS {
                            self.grid_sel = total - 1;
                        }
                    } else if nav.confirm {
                        return self.activate_selected_game();
                    }
                    let sel_row = self.grid_sel / COLS;
                    if sel_row < self.grid_scroll_row {
                        self.grid_scroll_row = sel_row;
                    } else if sel_row >= self.grid_scroll_row + 2 {
                        self.grid_scroll_row = sel_row - 1;
                    }
                }
            },
        }

        self.prefetch_visible_art();
        CloudUiAction::None
    }

    fn handle_back_action(&mut self) -> CloudUiAction {
        if self.search_active {
            self.set_search_active(false);
            return CloudUiAction::None;
        }
        if self.tab != CloudTab::Home {
            self.switch_tab(CloudTab::Home);
            return CloudUiAction::None;
        }
        if !matches!(self.focus, FocusArea::Content) {
            self.focus = FocusArea::Content;
            self.dirty = true;
            return CloudUiAction::None;
        }
        if self.can_back_to_boot {
            return CloudUiAction::BackToBootMenu;
        }
        CloudUiAction::None
    }

    pub fn is_typing_search(&self) -> bool {
        self.tab != CloudTab::Home && (self.search_active || self.focus == FocusArea::SearchBar)
    }

    pub fn handle_text_char(&mut self, ch: char) {
        if (ch.is_ascii_graphic() || ch == ' ') && self.is_typing_search() {
            if !self.search_active {
                self.set_search_active(true);
            }
            if self.search_query.len() < 40 {
                self.search_query.push(ch);
                self.grid_sel = 0;
                self.grid_scroll_row = 0;
                self.grid_scroll_y = 0.0;
                self.dirty = true;
                self.prefetch_visible_art();
            }
        }
    }

    pub fn handle_backspace(&mut self) -> bool {
        if self.tab != CloudTab::Home && !self.search_query.is_empty() && self.is_typing_search() {
            self.search_query.pop();
            self.grid_sel = 0;
            self.grid_scroll_row = 0;
            self.grid_scroll_y = 0.0;
            self.dirty = true;
            self.prefetch_visible_art();
            return true;
        }
        false
    }

    pub fn handle_mouse_move(&mut self, ui_x: u32, ui_y: u32) {
        let px = ui_x.min(CLOUD_UI_W) as i32;
        let py = ui_y.min(CLOUD_UI_H) as i32;
        let mut hit = None;
        for rect in self.hit_rects.iter().rev() {
            if rect.contains(px, py) {
                hit = Some(rect.target);
                break;
            }
        }
        if self.hover_target != hit {
            self.hover_target = hit;
            self.dirty = true;
        }
        if let Some(target) = hit {
            match target {
                HitTarget::HomeCard { row, col } => {
                    if self.sel_row != row
                        || self.sel_col_per_row.get(row).copied() != Some(col)
                        || self.focus != FocusArea::Content
                    {
                        self.sel_row = row;
                        if let Some(c) = self.sel_col_per_row.get_mut(row) {
                            *c = col;
                        }
                        self.focus = FocusArea::Content;
                        self.dirty = true;
                        self.prefetch_visible_art();
                    }
                }
                HitTarget::GridCard { index } => {
                    if self.grid_sel != index || self.focus != FocusArea::Content {
                        self.grid_sel = index;
                        self.focus = FocusArea::Content;
                        self.dirty = true;
                        self.prefetch_visible_art();
                    }
                }
                _ => {}
            }
        }
    }

    pub fn handle_mouse_click(&mut self, ui_x: u32, ui_y: u32) -> CloudUiAction {
        let px = ui_x.min(CLOUD_UI_W) as i32;
        let py = ui_y.min(CLOUD_UI_H) as i32;
        for rect in self.hit_rects.iter().rev() {
            if rect.contains(px, py) {
                return match rect.target {
                    HitTarget::Tab(tab) => {
                        self.switch_tab(tab);
                        CloudUiAction::None
                    }
                    HitTarget::RemotePlay => {
                        self.set_search_active(false);
                        CloudUiAction::LaunchRemotePlay
                    }
                    HitTarget::SearchBar => {
                        self.focus = FocusArea::SearchBar;
                        self.set_search_active(true);
                        CloudUiAction::None
                    }
                    HitTarget::AlphaLetter(alpha_idx) => {
                        self.jump_to_alpha_letter(alpha_idx);
                        CloudUiAction::None
                    }
                    HitTarget::ActionPlay => {
                        if self.focus == FocusArea::SearchBar {
                            let next = !self.search_active;
                            self.set_search_active(next);
                            if !next {
                                self.focus = FocusArea::Content;
                            }
                            CloudUiAction::None
                        } else {
                            self.activate_selected_game()
                        }
                    }
                    HitTarget::ActionBack => self.handle_back_action(),
                    HitTarget::HomeCard { row, col } => {
                        self.set_search_active(false);
                        self.sel_row = row;
                        if let Some(c) = self.sel_col_per_row.get_mut(row) {
                            *c = col;
                        }
                        self.focus = FocusArea::Content;
                        self.dirty = true;
                        self.activate_selected_game()
                    }
                    HitTarget::GridCard { index } => {
                        self.set_search_active(false);
                        self.grid_sel = index;
                        self.focus = FocusArea::Content;
                        self.dirty = true;
                        self.activate_selected_game()
                    }
                };
            }
        }
        CloudUiAction::None
    }

    pub fn handle_scroll(&mut self, delta_y: i32) {
        if delta_y == 0 {
            return;
        }
        match self.tab {
            CloudTab::Home => {
                if delta_y < 0 && self.sel_row + 1 < self.rows.len() {
                    self.sel_row += 1;
                    self.dirty = true;
                } else if delta_y > 0 && self.sel_row > 0 {
                    self.sel_row -= 1;
                    self.dirty = true;
                }
            }
            CloudTab::YourGames | CloudTab::AllGames => {
                const COLS: usize = 6;
                let total = self.filtered_grid_games().len();
                let max_row = total.saturating_sub(1) / COLS;
                if delta_y < 0 && self.grid_scroll_row + 1 < max_row {
                    self.grid_scroll_row += 1;
                    self.dirty = true;
                } else if delta_y > 0 && self.grid_scroll_row > 0 {
                    self.grid_scroll_row -= 1;
                    self.dirty = true;
                }
            }
        }
        self.prefetch_visible_art();
    }

    fn jump_to_alpha_letter(&mut self, alpha_idx: usize) {
        let target_idx = {
            let games = self.filtered_grid_games();
            games
                .iter()
                .position(|g| title_alpha_index(&g.title) == alpha_idx)
        };
        if let Some(idx) = target_idx {
            self.set_search_active(false);
            self.focus = FocusArea::Content;
            self.grid_sel = idx;
            self.grid_scroll_row = idx / 6;
            self.dirty = true;
            self.prefetch_visible_art();
        }
    }

    fn tab_index(&self) -> usize {
        match self.tab {
            CloudTab::Home => 0,
            CloudTab::YourGames => 1,
            CloudTab::AllGames => 2,
        }
    }

    fn switch_tab(&mut self, tab: CloudTab) {
        if self.tab != tab {
            self.set_search_active(false);
            self.search_query.clear();
            self.grid_sel = 0;
            self.grid_scroll_row = 0;
            self.grid_scroll_y = 0.0;
        }
        self.tab = tab;
        self.focus = FocusArea::Content;
        self.dirty = true;
        self.prefetch_visible_art();
    }

    fn clamp_home_scroll(&mut self) {
        if self.sel_row >= self.rows.len() {
            return;
        }
        const VISIBLE_COLS: usize = 6;
        let col = self.sel_col_per_row[self.sel_row];
        let scroll = &mut self.scroll_col_per_row[self.sel_row];
        if col < *scroll {
            *scroll = col;
        } else if col >= *scroll + VISIBLE_COLS {
            *scroll = col + 1 - VISIBLE_COLS;
        }
    }

    fn filtered_grid_games(&self) -> Vec<&CloudGame> {
        let base: &[CloudGame] = match self.tab {
            CloudTab::YourGames => &self.your_games_alpha,
            CloudTab::AllGames | CloudTab::Home => &self.all_games_alpha,
        };
        let q = self.search_query.trim().to_ascii_lowercase();
        if !q.is_empty() {
            base.iter()
                .filter(|g| {
                    g.title.to_ascii_lowercase().contains(&q)
                        || g.publisher.to_ascii_lowercase().contains(&q)
                        || g.categories
                            .iter()
                            .any(|c| c.to_ascii_lowercase().contains(&q))
                })
                .collect()
        } else {
            base.iter().collect()
        }
    }

    fn selected_game(&self) -> Option<CloudGame> {
        match self.tab {
            CloudTab::Home => self
                .rows
                .get(self.sel_row)
                .and_then(|r| {
                    let col = self.sel_col_per_row.get(self.sel_row).copied().unwrap_or(0);
                    r.games.get(col).or_else(|| r.games.first())
                })
                .cloned(),
            CloudTab::YourGames | CloudTab::AllGames => {
                let list = self.filtered_grid_games();
                list.get(self.grid_sel)
                    .or_else(|| list.first())
                    .copied()
                    .cloned()
            }
        }
    }

    fn activate_selected_game(&mut self) -> CloudUiAction {
        let Some(game) = self.selected_game() else {
            return CloudUiAction::None;
        };
        if game.playable && !game.title_id.is_empty() {
            CloudUiAction::LaunchCloudGame(game)
        } else if game.is_free_to_play {
            self.set_toast(format!(
                "Claim {} (Free) on xbox.com first to stream it, or launch a game from Your Playable Cloud Games.",
                game.title
            ));
            CloudUiAction::None
        } else if !self.catalog.playable_now.is_empty() {
            self.set_toast(format!(
                "{} requires Game Pass or ownership — choose any title in Your Playable Cloud Games.",
                game.title
            ));
            CloudUiAction::None
        } else {
            self.set_toast(format!(
                "{} requires Xbox Game Pass or digital ownership on this Microsoft account.",
                game.title
            ));
            CloudUiAction::None
        }
    }

    fn prefetch_visible_art(&mut self) {
        if let Some(sel) = self.selected_game() {
            if let Some(url) = &sel.hero_url {
                let key = format!("hero_{}", sel.product_id);
                self.art.request(key, url.clone(), HERO_W, HERO_H);
            }
            self.last_hero_pid = sel.product_id.clone();
        }
        match self.tab {
            CloudTab::Home => {
                let mut missing_meta = Vec::new();
                let r_start = self.sel_row.saturating_sub(1);
                let r_end = (self.sel_row + 2).min(self.rows.len());
                for r_idx in r_start..r_end {
                    let start = self.scroll_col_per_row.get(r_idx).copied().unwrap_or(0);
                    let end = (start + 8).min(self.rows[r_idx].games.len());
                    for g in &self.rows[r_idx].games[start..end] {
                        if let Some(url) = &g.poster_url {
                            let key = format!("poster_{}", g.product_id);
                            self.art.request(key, url.clone(), CARD_W, CARD_H);
                        } else if !g.product_id.is_empty() {
                            missing_meta.push(g.product_id.clone());
                        }
                    }
                }
                if !missing_meta.is_empty() {
                    self.art.request_metadata(
                        missing_meta,
                        self.catalog.market.clone(),
                        self.catalog.locale.clone(),
                    );
                }
            }
            CloudTab::YourGames | CloudTab::AllGames => {
                let start_row = self.grid_scroll_row.saturating_sub(1);
                let visible: Vec<(String, Option<String>)> = self
                    .filtered_grid_games()
                    .into_iter()
                    .skip(start_row * 6)
                    .take(30)
                    .map(|g| (g.product_id.clone(), g.poster_url.clone()))
                    .collect();
                let mut missing_meta = Vec::new();
                for (pid, url) in visible {
                    if let Some(u) = url {
                        let key = format!("poster_{pid}");
                        self.art.request(key, u, CARD_W, CARD_H);
                    } else if !pid.is_empty() {
                        missing_meta.push(pid);
                    }
                }
                if !missing_meta.is_empty() {
                    self.art.request_metadata(
                        missing_meta,
                        self.catalog.market.clone(),
                        self.catalog.locale.clone(),
                    );
                }
            }
        }
    }

    /// Renders the complete 1920x1080 vector-AA Xbox Cloud Gaming dashboard into `self.rgba`.
    pub fn render(&mut self) {
        // Fast 0.2ms memcpy from pre-baked gradient background cache
        self.rgba.copy_from_slice(&self.bg_cache);
        self.hit_rects.clear();

        match self.tab {
            CloudTab::Home => {
                self.render_hero_banner();
                self.render_home_carousels();
            }
            CloudTab::YourGames => {
                self.render_grid_view(true);
            }
            CloudTab::AllGames => {
                self.render_grid_view(false);
            }
        }

        self.render_top_navbar();
        self.render_bottom_action_toolbar();
        self.render_footer_bar();
        self.render_toast();
        self.dirty = false;
    }

    fn render_top_navbar(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const MUTED: [u8; 4] = [176, 185, 196, 255];
        const XBOX_GREEN: [u8; 4] = [16, 124, 16, 255];
        const GREEN_BRIGHT: [u8; 4] = [34, 178, 66, 255];

        // Soft top vignette behind navbar so it blends over full-bleed hero art
        for y in 0..98i32 {
            let t = 1.0 - (y as f32 / 98.0);
            let a = (t * t * 195.0).round() as u8;
            blend_rect(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, 0, y, CLOUD_UI_W as i32, 1, [10, 12, 16, a]);
        }

        let nav_cy = 44.0f32;

        // --- LEFT: Official xStream App Icon + optically vertically centered wordmark ---
        let icon_x = MARGIN_X;
        let icon_y = (nav_cy - 21.0).round() as i32;
        if let Some(icon) = &self.app_icon {
            draw_soft_shadow_rounded_rect(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                icon_x as f32,
                (icon_y + 3) as f32,
                icon.width as f32,
                icon.height as f32,
                10.0,
                10.0,
                110,
            );
            blit_rounded_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, icon_x, icon_y, icon, 10.0);
        } else {
            fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, (icon_x + 21) as f32, nav_cy, 20.0, XBOX_GREEN);
        }
        self.font.draw_vcenter(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            icon_x + 56,
            nav_cy,
            "xStream",
            25,
            FontWeight::Bold,
            WHITE,
        );

        // --- CENTER: Always horizontally centered sleek glass tab switcher + LB/RB bumpers ---
        let (track_x, track_w, tabs) = self.compute_centered_tab_geometry();
        let track_h = 48i32;
        let track_y = (nav_cy - track_h as f32 * 0.5).round() as i32;

        draw_soft_shadow_rounded_rect(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            track_x as f32,
            (track_y + 4) as f32,
            track_w as f32,
            track_h as f32,
            24.0,
            14.0,
            120,
        );
        fill_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            track_x as f32,
            track_y as f32,
            track_w as f32,
            track_h as f32,
            24.0,
            [22, 26, 33, 218],
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            track_x as f32,
            track_y as f32,
            track_w as f32,
            track_h as f32,
            24.0,
            1.2,
            [255, 255, 255, 32],
        );

        // LB/RB (or L1/R1) bumper badges optically centered vertically with the tab bar
        let lb_lbl = self.controller.lb_label();
        let rb_lbl = self.controller.rb_label();
        let bump_w = 46i32;
        let bump_h = 28i32;
        let bump_y = (nav_cy - bump_h as f32 * 0.5).round() as i32;
        self.draw_bumper_badge(track_x - bump_w - 14, bump_y, bump_w, bump_h, lb_lbl);
        self.draw_bumper_badge(track_x + track_w + 14, bump_y, bump_w, bump_h, rb_lbl);

        // Smoothly sliding active tab pill
        let pill_x = if self.tab_pill_initialized {
            self.tab_pill_x
        } else {
            tabs[self.tab_index()].2 as f32
        };
        let pill_w = if self.tab_pill_initialized {
            self.tab_pill_w
        } else {
            tabs[self.tab_index()].3 as f32
        };
        let pill_y = (track_y + 5) as f32;
        let pill_h = (track_h - 10) as f32;
        let topbar_on_tabs = matches!(self.focus, FocusArea::TopBar(0..=2));
        fill_pill_gradient_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            pill_h * 0.5,
            if topbar_on_tabs { [32, 168, 62, 255] } else { [52, 60, 72, 245] },
            if topbar_on_tabs { [16, 124, 24, 255] } else { [38, 44, 54, 245] },
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            pill_h * 0.5,
            1.2,
            if topbar_on_tabs { [255, 255, 255, 210] } else { [255, 255, 255, 48] },
        );

        for (idx, &(tab, label, tx, tw)) in tabs.iter().enumerate() {
            let active = self.tab == tab;
            let focused = self.focus == FocusArea::TopBar(idx);
            let hovered = self.hover_target == Some(HitTarget::Tab(tab));

            if (focused || hovered) && !active {
                fill_rounded_rect_aa(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    tx as f32,
                    pill_y,
                    tw as f32,
                    pill_h,
                    pill_h * 0.5,
                    [255, 255, 255, if focused { 32 } else { 18 }],
                );
                if focused {
                    stroke_rounded_rect_aa(
                        &mut self.rgba,
                        CLOUD_UI_W,
                        CLOUD_UI_H,
                        tx as f32,
                        pill_y,
                        tw as f32,
                        pill_h,
                        pill_h * 0.5,
                        1.4,
                        [255, 255, 255, 190],
                    );
                }
            }

            let weight = if active || focused {
                FontWeight::SemiBold
            } else {
                FontWeight::Regular
            };
            let col = if active || focused || hovered { WHITE } else { MUTED };
            self.font.draw_center_xy(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                tx as f32 + tw as f32 * 0.5,
                nav_cy,
                label,
                19,
                weight,
                col,
            );

            self.hit_rects.push(HitRect {
                x: tx,
                y: track_y,
                w: tw,
                h: track_h,
                target: HitTarget::Tab(tab),
            });
        }

        // --- RIGHT: Circular Xbox Gamerpic ONLY + Remote Play Icon Button ---
        let avatar_d = 46i32;
        let avatar_x = CLOUD_UI_W as i32 - MARGIN_X - avatar_d;
        let avatar_y = (nav_cy - avatar_d as f32 * 0.5).round() as i32;
        let avatar_cx = avatar_x as f32 + avatar_d as f32 * 0.5;
        let avatar_cy = nav_cy;

        draw_soft_shadow_rounded_rect(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            avatar_x as f32,
            (avatar_y + 3) as f32,
            avatar_d as f32,
            avatar_d as f32,
            avatar_d as f32 * 0.5,
            10.0,
            115,
        );

        if let Some(pic) = self.art.get("user_gamerpic") {
            blit_circle_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                avatar_cx,
                avatar_cy,
                avatar_d as f32 * 0.5,
                pic,
            );
        } else {
            fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, avatar_cx, avatar_cy, avatar_d as f32 * 0.5, XBOX_GREEN);
            let initial = self
                .catalog
                .gamertag
                .as_deref()
                .and_then(|s| s.chars().next())
                .unwrap_or('X')
                .to_ascii_uppercase()
                .to_string();
            self.font.draw_center_xy(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                avatar_cx,
                avatar_cy,
                &initial,
                20,
                FontWeight::Bold,
                WHITE,
            );
        }
        stroke_circle_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            avatar_cx,
            avatar_cy,
            avatar_d as f32 * 0.5,
            1.5,
            [255, 255, 255, 75],
        );
        let dot_x = avatar_cx + 15.0;
        let dot_y = avatar_cy + 15.0;
        fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, dot_x, dot_y, 7.2, [14, 17, 22, 255]);
        fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, dot_x, dot_y, 5.0, [46, 213, 95, 255]);

        if self.has_xbox {
            let rp_label = "Remote Play";
            let label_w = self.font.measure(rp_label, 17, FontWeight::SemiBold);
            let collapsed_w = 46.0f32;
            let expanded_w = collapsed_w + label_w as f32 + 22.0;
            let t = self.remote_expand_t.clamp(0.0, 1.0);
            let rp_w = collapsed_w + (expanded_w - collapsed_w) * t;
            let rp_h = 46.0f32;
            let rp_x = (avatar_x - 16) as f32 - rp_w;
            let rp_y = nav_cy - rp_h * 0.5;
            let focused = self.focus == FocusArea::TopBar(3);
            let hovered = self.hover_target == Some(HitTarget::RemotePlay);

            draw_soft_shadow_rounded_rect(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                rp_x,
                rp_y + 3.0,
                rp_w,
                rp_h,
                23.0,
                10.0,
                110,
            );
            if focused || hovered {
                fill_pill_gradient_aa(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    23.0,
                    GREEN_BRIGHT,
                    XBOX_GREEN,
                );
                stroke_rounded_rect_aa(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    23.0,
                    if focused { 2.0 } else { 1.3 },
                    [255, 255, 255, if focused { 235 } else { 140 }],
                );
            } else {
                fill_rounded_rect_aa(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    23.0,
                    [26, 31, 40, 215],
                );
                stroke_rounded_rect_aa(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    23.0,
                    1.2,
                    [255, 255, 255, 38],
                );
            }

            draw_remote_play_icon_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, rp_x + 23.0, nav_cy, WHITE);

            if t > 0.15 {
                let text_alpha = (((t - 0.15) / 0.85).clamp(0.0, 1.0) * 255.0).round() as u8;
                self.font.draw_vcenter(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    (rp_x + 48.0).round() as i32,
                    nav_cy,
                    rp_label,
                    17,
                    FontWeight::SemiBold,
                    [255, 255, 255, text_alpha],
                );
            }

            self.hit_rects.push(HitRect {
                x: rp_x.floor() as i32 - 2,
                y: rp_y.floor() as i32 - 2,
                w: rp_w.ceil() as i32 + 4,
                h: rp_h.ceil() as i32 + 4,
                target: HitTarget::RemotePlay,
            });
        }
    }

    fn draw_bumper_badge(&mut self, x: i32, y: i32, w: i32, h: i32, label: &str) {
        fill_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            x as f32,
            y as f32,
            w as f32,
            h as f32,
            9.0,
            [30, 35, 44, 208],
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            x as f32,
            y as f32,
            w as f32,
            h as f32,
            9.0,
            1.2,
            [255, 255, 255, 58],
        );
        self.font.draw_center_xy(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            x as f32 + w as f32 * 0.5,
            y as f32 + h as f32 * 0.5,
            label,
            14,
            FontWeight::Bold,
            [222, 230, 240, 240],
        );
    }

    fn ensure_hero_backdrop_cache(&mut self, pid_key: &str) {
        if self.hero_cache_key == pid_key && self.hero_cache.len() == (HERO_W * HERO_H * 4) as usize {
            return;
        }
        let mut buf = self.bg_cache[..(HERO_W * HERO_H * 4) as usize].to_vec();
        if let Some(art) = self.art.get(&format!("hero_{pid_key}")) {
            blit_rect(&mut buf, HERO_W, HERO_H, 0, 0, art);
        } else {
            draw_radial_glow(&mut buf, HERO_W, HERO_H, 1420.0, 200.0, 760.0, [24, 132, 48, 72]);
        }

        // Cinematic left-to-right cubic-ease vignette
        for y in 0..HERO_H as i32 {
            let row_off = (y as u32 * HERO_W) as usize;
            for x in 0..1240i32 {
                let u = 1.0 - (x as f32 / 1240.0);
                let ease = u * u * (3.0 - 2.0 * u);
                let a = (ease * 238.0).round() as u8;
                let idx = (row_off + x as usize) * 4;
                blend_pixel(&mut buf[idx..idx + 4], 14, 17, 22, a);
            }
        }
        // Smooth bottom-to-top merge into the main obsidian canvas
        let fade_start = 260i32;
        for y in fade_start..HERO_H as i32 {
            let v = (y - fade_start) as f32 / (HERO_H as i32 - fade_start) as f32;
            let ease = v * v;
            let a = (ease * 255.0).round() as u8;
            blend_rect(&mut buf, HERO_W, HERO_H, 0, y, HERO_W as i32, 1, [16, 19, 24, a]);
        }

        self.hero_cache = buf;
        self.hero_cache_key = pid_key.to_string();
    }

    fn render_hero_banner(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const MUTED: [u8; 4] = [194, 204, 216, 255];

        let sel = self.selected_game();
        let pid_key = sel
            .as_ref()
            .map(|g| g.product_id.as_str())
            .unwrap_or("_default");
        self.ensure_hero_backdrop_cache(pid_key);

        // Single fast memcpy for composited hero art + vignettes!
        let copy_bytes = (HERO_W * HERO_H * 4) as usize;
        self.rgba[..copy_bytes].copy_from_slice(&self.hero_cache);

        let Some(game) = sel else {
            self.font.draw(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                MARGIN_X,
                210,
                "Xbox Cloud Gaming",
                54,
                FontWeight::Bold,
                WHITE,
            );
            return;
        };

        // Sleek compact status pill above title (optically vertically centered!)
        let can_launch = game.playable && !game.title_id.is_empty();
        let (badge_txt, badge_bg, badge_border): (String, [u8; 4], [u8; 4]) =
            if game.is_free_to_play && can_launch {
                let s = match game.max_session_minutes {
                    Some(m) => format!("FREE TO PLAY  •  {m} MIN / SESSION"),
                    None => "FREE TO PLAY  •  CLOUD STREAM".into(),
                };
                (s, [16, 124, 24, 215], [74, 222, 128, 120])
            } else if game.playable && self.catalog.has_gamepass_sub {
                let s = match game.max_session_minutes {
                    Some(m) => format!("GAME PASS  •  {m} MIN / SESSION"),
                    None => "GAME PASS  •  CLOUD STREAM".into(),
                };
                (s, [16, 124, 24, 215], [74, 222, 128, 120])
            } else if game.playable {
                let s = match game.max_session_minutes {
                    Some(m) => format!("OWNED  •  {m} MIN / SESSION"),
                    None => "OWNED  •  CLOUD STREAM".into(),
                };
                (s, [16, 124, 24, 215], [74, 222, 128, 120])
            } else if game.is_free_to_play {
                ("FREE ON XBOX.COM  •  CLAIM TO PLAY".into(), [34, 40, 50, 215], [255, 255, 255, 48])
            } else {
                ("GAME PASS OR OWNERSHIP REQUIRED".into(), [34, 40, 50, 215], [255, 255, 255, 48])
            };

        let bw = self.font.measure(&badge_txt, 14, FontWeight::Bold) + 28;
        let pill_y = 148.0f32;
        let pill_h = 30.0f32;
        fill_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            MARGIN_X as f32,
            pill_y,
            bw as f32,
            pill_h,
            15.0,
            badge_bg,
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            MARGIN_X as f32,
            pill_y,
            bw as f32,
            pill_h,
            15.0,
            1.1,
            badge_border,
        );
        self.font.draw_vcenter(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            MARGIN_X + 14,
            pill_y + pill_h * 0.5,
            &badge_txt,
            14,
            FontWeight::Bold,
            WHITE,
        );

        // Large bold title with soft shadow
        self.font.draw_ellipsized(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            MARGIN_X + 2,
            198,
            920,
            &game.title,
            56,
            FontWeight::Bold,
            [0, 0, 0, 140],
        );
        self.font.draw_ellipsized(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            MARGIN_X,
            196,
            920,
            &game.title,
            56,
            FontWeight::Bold,
            WHITE,
        );

        let mut meta_parts = Vec::new();
        if !game.publisher.is_empty() {
            meta_parts.push(game.publisher.clone());
        }
        if let Some(cat) = game.categories.first() {
            meta_parts.push(cat.clone());
        }
        if let Some(mins) = game.max_session_minutes
            && game.playable
        {
            meta_parts.push(format!("{mins}m / session"));
        }
        meta_parts.push(format!("Azure {}", self.catalog.region_name));
        let subtitle = meta_parts.join("   •   ");
        self.font.draw_ellipsized(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            MARGIN_X,
            266,
            880,
            &subtitle,
            19,
            FontWeight::SemiBold,
            MUTED,
        );

        if !game.description.is_empty() {
            self.font.draw_wrapped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                MARGIN_X,
                308,
                760,
                3,
                &game.description,
                19,
                FontWeight::Regular,
                [178, 188, 200, 245],
            );
        }
    }

    fn render_home_carousels(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];

        if self.rows.is_empty() {
            return;
        }
        let row_count = self.rows.len();
        let scroll_y = self.home_row_scroll_y;
        let step_x = (CARD_W as i32 + CARD_GAP) as f32;

        // Render all rows intersecting the carousel viewport so vertical transitions glide smoothly!
        for r_idx in 0..row_count {
            let row_top = HOME_VIEW_TOP as f32 + 12.0 + (r_idx as f32) * HOME_ROW_STRIDE - scroll_y;
            let row_bottom = row_top + HOME_ROW_STRIDE;
            if row_bottom < HOME_VIEW_TOP as f32 - 20.0 || row_top > HOME_VIEW_BOTTOM as f32 + 20.0 {
                continue;
            }

            let heading_y = row_top.round() as i32;
            let cards_y = heading_y + 50;
            let heading = self.rows[r_idx].heading.clone();
            let games = self.rows[r_idx].games.clone();
            let sel_col = self.sel_col_per_row.get(r_idx).copied().unwrap_or(0);
            let col_scroll_px = self.home_col_scroll_x.get(r_idx).copied().unwrap_or(0.0);

            self.font.draw_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                MARGIN_X,
                heading_y,
                &heading,
                25,
                FontWeight::Bold,
                WHITE,
                HOME_VIEW_TOP,
                HOME_VIEW_BOTTOM,
            );

            for (col, game) in games.iter().enumerate() {
                let cx = (MARGIN_X as f32 + (col as f32) * step_x - col_scroll_px).round() as i32;
                if cx + (CARD_W as i32) < MARGIN_X - 20 || cx > (RIGHT_RAIL_X as i32 - 44) {
                    continue;
                }
                let focused = self.focus == FocusArea::Content && r_idx == self.sel_row && col == sel_col;
                let hovered = self.hover_target == Some(HitTarget::HomeCard { row: r_idx, col });
                self.draw_game_card(cx, cards_y, game, focused, hovered, HOME_VIEW_TOP, HOME_VIEW_BOTTOM);

                if cards_y < HOME_VIEW_BOTTOM && (cards_y + CARD_H as i32) > HOME_VIEW_TOP {
                    self.hit_rects.push(HitRect {
                        x: cx,
                        y: (cards_y - 10).max(HOME_VIEW_TOP),
                        w: CARD_W as i32,
                        h: (cards_y + CARD_H as i32).min(HOME_VIEW_BOTTOM) - (cards_y - 10).max(HOME_VIEW_TOP),
                        target: HitTarget::HomeCard { row: r_idx, col },
                    });
                }
            }
        }

        // Clean vertical row indicator dots on the right gutter (no `1 / 4` text!)
        if row_count > 1 {
            let active_h = 26.0f32;
            let dot_d = 8.0f32;
            let gap = 14.0f32;
            let total_h = active_h + (row_count as f32 - 1.0) * dot_d + (row_count as f32 - 1.0) * gap;
            let mut y = ((HOME_VIEW_TOP + HOME_VIEW_BOTTOM) as f32 - total_h) * 0.5;
            for i in 0..row_count {
                if i == self.sel_row {
                    fill_rounded_rect_aa(
                        &mut self.rgba,
                        CLOUD_UI_W,
                        CLOUD_UI_H,
                        RIGHT_RAIL_X - 4.0,
                        y,
                        8.0,
                        active_h,
                        4.0,
                        [46, 213, 95, 255],
                    );
                    y += active_h + gap;
                } else {
                    fill_circle_aa(
                        &mut self.rgba,
                        CLOUD_UI_W,
                        CLOUD_UI_H,
                        RIGHT_RAIL_X,
                        y + dot_d * 0.5,
                        dot_d * 0.5,
                        [255, 255, 255, 82],
                    );
                    y += dot_d + gap;
                }
            }
        }
    }

    fn render_grid_view(&mut self, is_your_games: bool) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const MUTED: [u8; 4] = [152, 162, 176, 255];
        const GREEN_BRIGHT: [u8; 4] = [46, 213, 95, 255];

        let games: Vec<CloudGame> = self.filtered_grid_games().into_iter().cloned().collect();

        // Horizontally centered selectable Search input field (present on BOTH Your Games & All Games!)
        let sw = 720.0f32;
        let sh = 52.0f32;
        let sx = (CLOUD_UI_W as f32 - sw) * 0.5;
        let sy = 104.0f32;
        let scy = sy + sh * 0.5;
        let search_focused = self.focus == FocusArea::SearchBar;
        let search_hovered = self.hover_target == Some(HitTarget::SearchBar);

        draw_soft_shadow_rounded_rect(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            sx,
            sy + 4.0,
            sw,
            sh,
            26.0,
            14.0,
            115,
        );
        if self.search_active {
            draw_glow_rounded_rect_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                sx,
                sy,
                sw,
                sh,
                26.0,
                12.0,
                [46, 213, 95, 72],
                0,
                CLOUD_UI_H as i32,
            );
        }
        fill_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            sx,
            sy,
            sw,
            sh,
            26.0,
            if self.search_active || search_focused {
                [28, 34, 44, 246]
            } else if search_hovered {
                [26, 31, 40, 238]
            } else {
                [21, 25, 33, 224]
            },
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            sx,
            sy,
            sw,
            sh,
            26.0,
            if self.search_active || search_focused { 2.0 } else { 1.2 },
            if self.search_active {
                GREEN_BRIGHT
            } else if search_focused {
                WHITE
            } else if search_hovered {
                [255, 255, 255, 95]
            } else {
                [255, 255, 255, 38]
            },
        );
        draw_search_icon_aa(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            sx + 28.0,
            scy,
            if self.search_active { GREEN_BRIGHT } else { [168, 178, 192, 255] },
        );

        let placeholder = if is_your_games {
            format!("Search your {} playable games...", self.your_games_alpha.len())
        } else {
            format!("Search all {} cloud games...", self.all_games_alpha.len())
        };
        let text_x = sx.round() as i32 + 54;
        if self.search_query.is_empty() {
            self.font.draw_vcenter(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                text_x,
                scy,
                &placeholder,
                19,
                FontWeight::Regular,
                MUTED,
            );
        } else {
            self.font.draw_vcenter(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                text_x,
                scy,
                &self.search_query,
                20,
                FontWeight::SemiBold,
                WHITE,
            );
        }
        if self.search_active {
            let qw = if self.search_query.is_empty() {
                0
            } else {
                self.font.measure(&self.search_query, 20, FontWeight::SemiBold) + 4
            };
            fill_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                (text_x + qw) as f32,
                scy - 12.0,
                2.5,
                24.0,
                1.2,
                GREEN_BRIGHT,
            );
        } else if search_focused {
            let hint = "Press A / Enter to type";
            let hw = self.font.measure(hint, 13, FontWeight::SemiBold) + 20;
            let hx = (sx + sw - hw as f32 - 12.0).round();
            fill_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                hx,
                scy - 13.0,
                hw as f32,
                26.0,
                13.0,
                [42, 50, 64, 230],
            );
            self.font.draw_center_xy(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                hx + hw as f32 * 0.5,
                scy,
                hint,
                13,
                FontWeight::SemiBold,
                [216, 224, 236, 255],
            );
        }

        self.hit_rects.push(HitRect {
            x: sx.floor() as i32,
            y: sy.floor() as i32,
            w: sw.ceil() as i32,
            h: sh.ceil() as i32,
            target: HitTarget::SearchBar,
        });

        // Draw vertical A-Z index rail on the right side!
        let mut present_letters = [false; 27];
        for g in &games {
            present_letters[title_alpha_index(&g.title)] = true;
        }
        let active_letter = games
            .get(self.grid_sel)
            .or_else(|| games.first())
            .map(|g| title_alpha_index(&g.title));
        self.render_alpha_rail(&present_letters, active_letter);

        if games.is_empty() {
            let empty_msg = if !self.search_query.is_empty() {
                "No matching games found."
            } else if is_your_games {
                "No directly playable cloud games on this account yet."
            } else {
                "No cloud games available."
            };
            self.font.draw_center_xy(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                CLOUD_UI_W as f32 * 0.5,
                (GRID_TOP + 160) as f32,
                empty_msg,
                22,
                FontWeight::Regular,
                MUTED,
            );
            return;
        }

        const COLS: usize = 6;
        let step_x = CARD_W as i32 + CARD_GAP;
        let scroll_y = self.grid_scroll_y;
        let clip_top = GRID_TOP - 14;
        let total_rows = games.len().div_ceil(COLS);

        let first_vis_row = ((scroll_y - GRID_ROW_STRIDE) / GRID_ROW_STRIDE).floor().max(0.0) as usize;
        let last_vis_row =
            (((scroll_y + (GRID_VIEW_BOTTOM - GRID_TOP) as f32) / GRID_ROW_STRIDE).ceil() as usize + 1)
                .min(total_rows);

        for r in first_vis_row..last_vis_row {
            let cy = (GRID_TOP as f32 + (r as f32) * GRID_ROW_STRIDE - scroll_y).round() as i32;
            if (cy + CARD_H as i32) < clip_top || cy > GRID_VIEW_BOTTOM + 16 {
                continue;
            }
            for c in 0..COLS {
                let idx = r * COLS + c;
                let Some(game) = games.get(idx) else {
                    break;
                };
                let cx = MARGIN_X + (c as i32) * step_x;
                let focused = self.focus == FocusArea::Content && idx == self.grid_sel;
                let hovered = self.hover_target == Some(HitTarget::GridCard { index: idx });
                self.draw_game_card(cx, cy, game, focused, hovered, clip_top, GRID_VIEW_BOTTOM);

                if cy < GRID_VIEW_BOTTOM && (cy + CARD_H as i32) > clip_top {
                    self.hit_rects.push(HitRect {
                        x: cx,
                        y: (cy - 10).max(clip_top),
                        w: CARD_W as i32,
                        h: (cy + CARD_H as i32).min(GRID_VIEW_BOTTOM) - (cy - 10).max(clip_top),
                        target: HitTarget::GridCard { index: idx },
                    });
                }
            }
        }
    }

    /// Renders the vertical `# A..Z` index rail on the right edge of Your Games & All Games.
    fn render_alpha_rail(&mut self, present: &[bool; 27], active: Option<usize>) {
        let rail_top = 188.0f32;
        let rail_bottom = 924.0f32;
        let step = (rail_bottom - rail_top) / 26.0;

        for (idx, &lbl) in ALPHA_LABELS.iter().enumerate() {
            let cy = rail_top + (idx as f32) * step;
            let is_active = active == Some(idx);
            let is_hovered = self.hover_target == Some(HitTarget::AlphaLetter(idx));
            let has_games = present[idx];

            if is_active {
                fill_circle_aa(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    RIGHT_RAIL_X,
                    cy,
                    12.5,
                    [46, 213, 95, 255],
                );
                self.font.draw_center_xy(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    RIGHT_RAIL_X,
                    cy,
                    lbl,
                    14,
                    FontWeight::Bold,
                    [12, 16, 20, 255],
                );
            } else {
                if is_hovered && has_games {
                    fill_circle_aa(
                        &mut self.rgba,
                        CLOUD_UI_W,
                        CLOUD_UI_H,
                        RIGHT_RAIL_X,
                        cy,
                        11.5,
                        [255, 255, 255, 34],
                    );
                }
                let col = if is_hovered && has_games {
                    [255, 255, 255, 255]
                } else if has_games {
                    [182, 192, 206, 220]
                } else {
                    [110, 118, 130, 72]
                };
                self.font.draw_center_xy(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    RIGHT_RAIL_X,
                    cy,
                    lbl,
                    13,
                    if has_games { FontWeight::SemiBold } else { FontWeight::Regular },
                    col,
                );
            }

            if has_games {
                self.hit_rects.push(HitRect {
                    x: (RIGHT_RAIL_X - 18.0) as i32,
                    y: (cy - step * 0.5).floor() as i32,
                    w: 36,
                    h: step.ceil() as i32,
                    target: HitTarget::AlphaLetter(idx),
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_game_card(
        &mut self,
        x: i32,
        y: i32,
        game: &CloudGame,
        focused: bool,
        hovered: bool,
        clip_y0: i32,
        clip_y1: i32,
    ) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const GREEN_BRIGHT: [u8; 4] = [46, 213, 95, 255];

        let lift = if focused {
            10
        } else if hovered {
            4
        } else {
            0
        };
        let cy = y - lift;
        let w = CARD_W as i32;
        let h = CARD_H as i32;
        let radius = 14.0f32;

        // Soft Gaussian drop shadow (clipped cleanly to viewport)
        draw_soft_shadow_rounded_rect_clipped(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            x as f32,
            (cy + if focused { 13 } else { 7 }) as f32,
            w as f32,
            h as f32,
            radius,
            if focused { 20.0 } else { 13.0 },
            if focused { 165 } else { 112 },
            clip_y0,
            clip_y1,
        );

        if focused {
            draw_glow_rounded_rect_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                x as f32,
                cy as f32,
                w as f32,
                h as f32,
                radius,
                14.0,
                [42, 206, 86, 82],
                clip_y0,
                clip_y1,
            );
        }

        // Cover art with true SDF sub-pixel AA corners, clipped to viewport
        let key = format!("poster_{}", game.product_id);
        if let Some(art) = self.art.get(&key) {
            blit_rounded_aa_clipped(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, x, cy, art, radius, clip_y0, clip_y1);
        } else {
            fill_pill_gradient_aa_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                x as f32,
                cy as f32,
                w as f32,
                h as f32,
                radius,
                [32, 38, 48, 255],
                [20, 24, 32, 255],
                clip_y0,
                clip_y1,
            );
            let ecx = x as f32 + w as f32 * 0.5;
            let ecy = cy as f32 + h as f32 * 0.45;
            if ecy - 32.0 >= clip_y0 as f32 && ecy + 32.0 <= clip_y1 as f32 {
                fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, ecx, ecy, 30.0, [40, 48, 60, 255]);
                fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, ecx, ecy, 19.0, [24, 112, 44, 185]);
            }
        }

        // Smooth bottom gradient scrim masked cleanly inside the AA rounded card shape
        let scrim_h = 98i32;
        let scrim_top = cy + h - scrim_h;
        let half_w = w as f32 * 0.5;
        let half_h = h as f32 * 0.5;
        let cx_f = x as f32 + half_w;
        let cy_f = cy as f32 + half_h;
        let y_min = clip_y0.max(0);
        let y_max = clip_y1.min(CLOUD_UI_H as i32);
        for dy in 0..scrim_h {
            let py = scrim_top + dy;
            if py < y_min || py >= y_max {
                continue;
            }
            let t = dy as f32 / scrim_h as f32;
            let base_a = t * t * 232.0;
            let row_off = (py as u32 * CLOUD_UI_W) as usize;
            let in_round_zone = py >= cy + h - (radius.ceil() as i32) - 2;
            for dx in 0..w {
                let px = x + dx;
                if px < 0 || px >= CLOUD_UI_W as i32 {
                    continue;
                }
                let a = if in_round_zone {
                    let d = sdf_rounded_rect(px as f32 + 0.5, py as f32 + 0.5, cx_f, cy_f, half_w, half_h, radius);
                    let cov = (0.5 - d).clamp(0.0, 1.0);
                    if cov <= 0.0 {
                        continue;
                    }
                    (base_a * cov).round() as u8
                } else {
                    base_a.round() as u8
                };
                let idx = (row_off + px as usize) * 4;
                blend_pixel(&mut self.rgba[idx..idx + 4], 10, 12, 16, a);
            }
        }

        // Minimal frosted top-left corner badge (optically vertically centered!)
        let (badge, badge_bg): (String, [u8; 4]) = if game.is_free_to_play && game.playable {
            match game.max_session_minutes {
                Some(m) => (format!("FREE • {m}M"), [16, 134, 34, 225]),
                None => ("FREE".into(), [16, 134, 34, 225]),
            }
        } else if game.playable && self.catalog.has_gamepass_sub {
            match game.max_session_minutes {
                Some(m) => (format!("CLOUD • {m}M"), [16, 124, 24, 220]),
                None => ("CLOUD".into(), [16, 124, 24, 220]),
            }
        } else if game.playable {
            match game.max_session_minutes {
                Some(m) => (format!("{m}M FREE"), [16, 124, 24, 220]),
                None => ("PLAYABLE".into(), [16, 124, 24, 220]),
            }
        } else if game.is_free_to_play {
            ("FREE".into(), [26, 31, 40, 205])
        } else {
            ("GAME PASS".into(), [20, 24, 32, 195])
        };
        let bw = self.font.measure(&badge, 12, FontWeight::Bold) + 18;
        let bx = (x + 12) as f32;
        let by = (cy + 12) as f32;
        let bh = 24.0f32;
        if by + bh > clip_y0 as f32 && by < clip_y1 as f32 {
            fill_rounded_rect_aa_clipped(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, bx, by, bw as f32, bh, 12.0, badge_bg, clip_y0, clip_y1);
            let cap = self.font.cap_height(12, FontWeight::Bold);
            let b_base = (by + bh * 0.5 + cap * 0.5).round() as i32;
            self.font.draw_at_baseline_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                x + 21,
                b_base,
                &badge,
                12,
                FontWeight::Bold,
                WHITE,
                clip_y0,
                clip_y1,
            );
        }

        // Single clean title caption at bottom of card
        self.font.draw_ellipsized_clipped(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            x + 16,
            cy + h - 34,
            w - 32,
            &game.title,
            18,
            if focused { FontWeight::Bold } else { FontWeight::SemiBold },
            WHITE,
            clip_y0,
            clip_y1,
        );

        // Vector-AA dual focus ring (clipped to viewport)
        if focused {
            stroke_rounded_rect_aa_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                x as f32 - 3.0,
                cy as f32 - 3.0,
                w as f32 + 6.0,
                h as f32 + 6.0,
                radius + 3.0,
                3.0,
                GREEN_BRIGHT,
                clip_y0,
                clip_y1,
            );
            stroke_rounded_rect_aa_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                x as f32 - 0.5,
                cy as f32 - 0.5,
                w as f32 + 1.0,
                h as f32 + 1.0,
                radius + 0.5,
                1.8,
                WHITE,
                clip_y0,
                clip_y1,
            );
        } else {
            stroke_rounded_rect_aa_clipped(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                x as f32,
                cy as f32,
                w as f32,
                h as f32,
                radius,
                1.2,
                [255, 255, 255, if hovered { 92 } else { 32 }],
                clip_y0,
                clip_y1,
            );
        }
    }

    /// Native controller-aware bottom action toolbar with exact optical vertical centering!
    fn render_bottom_action_toolbar(&mut self) {
        let on_search = self.focus == FocusArea::SearchBar;
        let sel = self.selected_game();
        let can_play = on_search
            || sel
                .as_ref()
                .is_some_and(|g| g.playable && !g.title_id.is_empty());
        let is_unclaimed_f2p = !on_search
            && sel
                .as_ref()
                .is_some_and(|g| !g.playable && g.is_free_to_play);

        let play_label = if on_search {
            if self.search_active {
                "Done Typing"
            } else {
                "Type to Search"
            }
        } else if can_play {
            "Play"
        } else if is_unclaimed_f2p {
            "Claim Free on xbox.com"
        } else {
            "Requires Game Pass / Own"
        };

        let back_label: Option<&str> = if self.search_active {
            Some("Stop Typing")
        } else if self.tab != CloudTab::Home {
            Some("Back to Home")
        } else if self.can_back_to_boot {
            Some("Back to Boot Menu")
        } else {
            None
        };

        let bar_y = 958i32;
        let btn_h = 46i32;
        let btn_cy = bar_y as f32 + btn_h as f32 * 0.5;
        let right_edge = CLOUD_UI_W as i32 - MARGIN_X;

        let play_tw = self.font.measure(play_label, 18, FontWeight::SemiBold);
        let play_w = play_tw + 66;
        let back_w = back_label.map(|l| self.font.measure(l, 18, FontWeight::SemiBold) + 66);

        let mut cursor_right = right_edge;

        // Secondary action: (B) / (○) Back to Home / Back to Boot Menu
        if let (Some(blabel), Some(bw)) = (back_label, back_w) {
            let bx = cursor_right - bw;
            let hovered = self.hover_target == Some(HitTarget::ActionBack);
            draw_soft_shadow_rounded_rect(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                bx as f32,
                (bar_y + 3) as f32,
                bw as f32,
                btn_h as f32,
                23.0,
                10.0,
                105,
            );
            fill_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                bx as f32,
                bar_y as f32,
                bw as f32,
                btn_h as f32,
                23.0,
                if hovered { [44, 52, 66, 238] } else { [26, 31, 40, 224] },
            );
            stroke_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                bx as f32,
                bar_y as f32,
                bw as f32,
                btn_h as f32,
                23.0,
                1.2,
                [255, 255, 255, if hovered { 95 } else { 42 }],
            );
            self.draw_controller_face_button(bx as f32 + 25.0, btn_cy, false);
            self.font.draw_vcenter(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                bx + 47,
                btn_cy,
                blabel,
                18,
                FontWeight::SemiBold,
                [235, 240, 246, 255],
            );
            self.hit_rects.push(HitRect {
                x: bx,
                y: bar_y,
                w: bw,
                h: btn_h,
                target: HitTarget::ActionBack,
            });
            cursor_right = bx - 16;
        }

        // Primary action: (A) / (✕) Play
        let px = cursor_right - play_w;
        let play_hovered = self.hover_target == Some(HitTarget::ActionPlay);
        draw_soft_shadow_rounded_rect(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            px as f32,
            (bar_y + 3) as f32,
            play_w as f32,
            btn_h as f32,
            23.0,
            12.0,
            if can_play { 135 } else { 90 },
        );
        if can_play {
            fill_pill_gradient_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                px as f32,
                bar_y as f32,
                play_w as f32,
                btn_h as f32,
                23.0,
                if play_hovered { [40, 192, 74, 255] } else { [24, 154, 46, 255] },
                if play_hovered { [20, 146, 40, 255] } else { [16, 118, 24, 255] },
            );
            stroke_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                px as f32,
                bar_y as f32,
                play_w as f32,
                btn_h as f32,
                23.0,
                1.3,
                [255, 255, 255, if play_hovered { 215 } else { 95 }],
            );
        } else {
            fill_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                px as f32,
                bar_y as f32,
                play_w as f32,
                btn_h as f32,
                23.0,
                [30, 35, 44, 215],
            );
            stroke_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                px as f32,
                bar_y as f32,
                play_w as f32,
                btn_h as f32,
                23.0,
                1.2,
                [255, 255, 255, 36],
            );
        }
        self.draw_controller_face_button(px as f32 + 25.0, btn_cy, true);
        self.font.draw_vcenter(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            px + 47,
            btn_cy,
            play_label,
            18,
            FontWeight::SemiBold,
            if can_play { [255, 255, 255, 255] } else { [180, 190, 204, 255] },
        );
        self.hit_rects.push(HitRect {
            x: px,
            y: bar_y,
            w: play_w,
            h: btn_h,
            target: HitTarget::ActionPlay,
        });
    }

    fn draw_controller_face_button(&mut self, cxf: f32, cyf: f32, is_confirm: bool) {
        let r = 13.0f32;
        match self.controller {
            ControllerFamily::Xbox => {
                let (bg, lbl) = if is_confirm {
                    ([38, 196, 78, 255], "A")
                } else {
                    ([224, 62, 62, 255], "B")
                };
                fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf, cyf, r, bg);
                stroke_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf, cyf, r, 1.1, [255, 255, 255, 110]);
                self.font.draw_center_xy(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    cxf,
                    cyf,
                    lbl,
                    14,
                    FontWeight::Bold,
                    [255, 255, 255, 255],
                );
            }
            ControllerFamily::PlayStation => {
                fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf, cyf, r, [26, 30, 38, 245]);
                stroke_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf, cyf, r, 1.2, [255, 255, 255, 72]);
                if is_confirm {
                    let col = [110, 178, 255, 255];
                    draw_aa_line(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf - 5.0, cyf - 5.0, cxf + 5.0, cyf + 5.0, 2.2, col);
                    draw_aa_line(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf + 5.0, cyf - 5.0, cxf - 5.0, cyf + 5.0, 2.2, col);
                } else {
                    stroke_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf, cyf, 6.0, 2.1, [255, 108, 108, 255]);
                }
            }
            ControllerFamily::Nintendo => {
                let lbl = if is_confirm { "A" } else { "B" };
                fill_circle_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, cxf, cyf, r, [238, 242, 248, 240]);
                self.font.draw_center_xy(
                    &mut self.rgba,
                    CLOUD_UI_W,
                    CLOUD_UI_H,
                    cxf,
                    cyf,
                    lbl,
                    14,
                    FontWeight::Bold,
                    [18, 22, 28, 255],
                );
            }
        }
    }

    fn render_footer_bar(&mut self) {
        let fy = CLOUD_UI_H as i32 - 54;
        let fcy = fy as f32 + 27.0;
        fill_rect(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, 0, fy, CLOUD_UI_W as i32, 54, [11, 13, 17, 248]);
        fill_rect(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, 0, fy, CLOUD_UI_W as i32, 1, [255, 255, 255, 20]);

        let mut items: Vec<(&str, &str)> = vec![
            ("D-Pad", "Navigate"),
            (self.controller.search_label(), "Search"),
        ];
        if self.has_xbox {
            items.push((self.controller.remote_label(), "Remote Play"));
        }
        items.push(("F11", "Fullscreen"));
        items.push((if cfg!(target_os = "macos") { "Cmd+Q" } else { "Ctrl+Q" }, "Quit"));

        let mut cx = MARGIN_X;
        let kh = 24.0f32;
        for (key, desc) in items {
            let kw = self.font.measure(key, 13, FontWeight::Bold) + 18;
            fill_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                cx as f32,
                fcy - kh * 0.5,
                kw as f32,
                kh,
                7.0,
                [28, 33, 42, 235],
            );
            stroke_rounded_rect_aa(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                cx as f32,
                fcy - kh * 0.5,
                kw as f32,
                kh,
                7.0,
                1.0,
                [255, 255, 255, 42],
            );
            self.font.draw_center_xy(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                cx as f32 + kw as f32 * 0.5,
                fcy,
                key,
                13,
                FontWeight::Bold,
                [214, 222, 234, 240],
            );
            cx += kw + 10;
            self.font.draw_vcenter(
                &mut self.rgba,
                CLOUD_UI_W,
                CLOUD_UI_H,
                cx,
                fcy,
                desc,
                15,
                FontWeight::Regular,
                [142, 152, 166, 255],
            );
            cx += self.font.measure(desc, 15, FontWeight::Regular) + 28;
        }
    }

    fn render_toast(&mut self) {
        let Some((ref msg, _)) = self.toast_msg else {
            return;
        };
        let msg = msg.clone();
        let tw = (self.font.measure(&msg, 18, FontWeight::SemiBold) + 56).min(CLOUD_UI_W as i32 - 160);
        let tx = (CLOUD_UI_W as i32 - tw) / 2;
        let ty = 886.0f32;
        let th = 48.0f32;
        draw_soft_shadow_rounded_rect(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, tx as f32, ty + 5.0, tw as f32, th, 24.0, 16.0, 165);
        fill_rounded_rect_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, tx as f32, ty, tw as f32, th, 24.0, [22, 27, 36, 246]);
        stroke_rounded_rect_aa(&mut self.rgba, CLOUD_UI_W, CLOUD_UI_H, tx as f32, ty, tw as f32, th, 24.0, 1.5, [46, 213, 95, 210]);
        self.font.draw_ellipsized_vcenter(
            &mut self.rgba,
            CLOUD_UI_W,
            CLOUD_UI_H,
            tx + 28,
            ty + th * 0.5,
            tw - 56,
            &msg,
            18,
            FontWeight::SemiBold,
            [245, 248, 252, 255],
        );
    }
}

// ============================================================================
// Analytical Signed Distance Field (SDF) Vector-AA Software Primitives
// ============================================================================

#[inline]
fn blend_pixel(dst: &mut [u8], r: u8, g: u8, b: u8, a: u8) {
    if a == 0 {
        return;
    }
    if a == 255 {
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = 255;
        return;
    }
    let alpha = u32::from(a);
    let inv = 255 - alpha;
    dst[0] = ((u32::from(r) * alpha + u32::from(dst[0]) * inv) / 255) as u8;
    dst[1] = ((u32::from(g) * alpha + u32::from(dst[1]) * inv) / 255) as u8;
    dst[2] = ((u32::from(b) * alpha + u32::from(dst[2]) * inv) / 255) as u8;
    dst[3] = 255;
}

#[inline]
fn sdf_rounded_rect(px: f32, py: f32, cx: f32, cy: f32, half_w: f32, half_h: f32, r: f32) -> f32 {
    let r = r.min(half_w).min(half_h).max(0.0);
    let qx = (px - cx).abs() - (half_w - r);
    let qy = (py - cy).abs() - (half_h - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

fn fill_rect(rgba: &mut [u8], bw: u32, bh: u32, x: i32, y: i32, w: i32, h: i32, c: [u8; 4]) {
    let x0 = x.max(0).min(bw as i32);
    let y0 = y.max(0).min(bh as i32);
    let x1 = (x + w).max(0).min(bw as i32);
    let y1 = (y + h).max(0).min(bh as i32);
    for py in y0..y1 {
        let row = (py as u32 * bw) as usize;
        for px in x0..x1 {
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], c[3]);
        }
    }
}

fn blend_rect(rgba: &mut [u8], bw: u32, bh: u32, x: i32, y: i32, w: i32, h: i32, c: [u8; 4]) {
    fill_rect(rgba, bw, bh, x, y, w, h, c);
}

#[allow(clippy::too_many_arguments)]
fn fill_rounded_rect_aa(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    c: [u8; 4],
) {
    fill_rounded_rect_aa_clipped(rgba, bw, bh, x, y, w, h, r, c, 0, bh as i32);
}

#[allow(clippy::too_many_arguments)]
fn fill_rounded_rect_aa_clipped(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    c: [u8; 4],
    clip_y0: i32,
    clip_y1: i32,
) {
    if w <= 0.0 || h <= 0.0 || c[3] == 0 {
        return;
    }
    let hw = w * 0.5;
    let hh = h * 0.5;
    let cx = x + hw;
    let cy = y + hh;
    let x0 = (x.floor() as i32 - 1).max(0);
    let y0 = (y.floor() as i32 - 1).max(clip_y0.max(0));
    let x1 = ((x + w).ceil() as i32 + 1).min(bw as i32);
    let y1 = ((y + h).ceil() as i32 + 1).min(clip_y1.min(bh as i32));
    let base_a = f32::from(c[3]);
    for py in y0..y1 {
        let row = (py as u32 * bw) as usize;
        let pyf = py as f32 + 0.5;
        for px in x0..x1 {
            let d = sdf_rounded_rect(px as f32 + 0.5, pyf, cx, cy, hw, hh, r);
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (base_a * cov).round() as u8;
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_pill_gradient_aa(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    top: [u8; 4],
    bot: [u8; 4],
) {
    fill_pill_gradient_aa_clipped(rgba, bw, bh, x, y, w, h, r, top, bot, 0, bh as i32);
}

#[allow(clippy::too_many_arguments)]
fn fill_pill_gradient_aa_clipped(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    top: [u8; 4],
    bot: [u8; 4],
    clip_y0: i32,
    clip_y1: i32,
) {
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let hw = w * 0.5;
    let hh = h * 0.5;
    let cx = x + hw;
    let cy = y + hh;
    let x0 = (x.floor() as i32 - 1).max(0);
    let y0 = (y.floor() as i32 - 1).max(clip_y0.max(0));
    let x1 = ((x + w).ceil() as i32 + 1).min(bw as i32);
    let y1 = ((y + h).ceil() as i32 + 1).min(clip_y1.min(bh as i32));
    for py in y0..y1 {
        let row = (py as u32 * bw) as usize;
        let pyf = py as f32 + 0.5;
        let t = ((pyf - y) / h).clamp(0.0, 1.0);
        let cr = (f32::from(top[0]) + (f32::from(bot[0]) - f32::from(top[0])) * t).round() as u8;
        let cg = (f32::from(top[1]) + (f32::from(bot[1]) - f32::from(top[1])) * t).round() as u8;
        let cb = (f32::from(top[2]) + (f32::from(bot[2]) - f32::from(top[2])) * t).round() as u8;
        let ca = f32::from(top[3]) + (f32::from(bot[3]) - f32::from(top[3])) * t;
        for px in x0..x1 {
            let d = sdf_rounded_rect(px as f32 + 0.5, pyf, cx, cy, hw, hh, r);
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (ca * cov).round() as u8;
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], cr, cg, cb, a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_rounded_rect_aa(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    thickness: f32,
    c: [u8; 4],
) {
    stroke_rounded_rect_aa_clipped(rgba, bw, bh, x, y, w, h, r, thickness, c, 0, bh as i32);
}

#[allow(clippy::too_many_arguments)]
fn stroke_rounded_rect_aa_clipped(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    thickness: f32,
    c: [u8; 4],
    clip_y0: i32,
    clip_y1: i32,
) {
    if w <= 0.0 || h <= 0.0 || thickness <= 0.0 || c[3] == 0 {
        return;
    }
    let hw = w * 0.5;
    let hh = h * 0.5;
    let cx = x + hw;
    let cy = y + hh;
    let ht = thickness * 0.5;
    let pad = thickness.ceil() as i32 + 2;
    let x0 = (x.floor() as i32 - pad).max(0);
    let y0 = (y.floor() as i32 - pad).max(clip_y0.max(0));
    let x1 = ((x + w).ceil() as i32 + pad).min(bw as i32);
    let y1 = ((y + h).ceil() as i32 + pad).min(clip_y1.min(bh as i32));
    let base_a = f32::from(c[3]);
    for py in y0..y1 {
        let row = (py as u32 * bw) as usize;
        let pyf = py as f32 + 0.5;
        let inside_y_skip = (pyf - cy).abs() < (hh - r - ht - 2.0);
        for px in x0..x1 {
            let pxf = px as f32 + 0.5;
            if inside_y_skip && (pxf - cx).abs() < (hw - ht - 2.0) {
                continue;
            }
            let d = sdf_rounded_rect(pxf, pyf, cx, cy, hw, hh, r).abs();
            let cov = (ht + 0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (base_a * cov).round() as u8;
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_soft_shadow_rounded_rect(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    blur: f32,
    max_alpha: u8,
) {
    draw_soft_shadow_rounded_rect_clipped(rgba, bw, bh, x, y, w, h, r, blur, max_alpha, 0, bh as i32);
}

#[allow(clippy::too_many_arguments)]
fn draw_soft_shadow_rounded_rect_clipped(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    blur: f32,
    max_alpha: u8,
    clip_y0: i32,
    clip_y1: i32,
) {
    if blur <= 0.5 || max_alpha == 0 {
        return;
    }
    let hw = w * 0.5;
    let hh = h * 0.5;
    let cx = x + hw;
    let cy = y + hh;
    let pad = (blur * 2.0).ceil() as i32;
    let x0 = (x.floor() as i32 - pad).max(0);
    let y0 = (y.floor() as i32 - pad).max(clip_y0.max(0));
    let x1 = ((x + w).ceil() as i32 + pad).min(bw as i32);
    let y1 = ((y + h).ceil() as i32 + pad).min(clip_y1.min(bh as i32));
    let inv_2sig2 = 1.0 / (2.0 * (blur * 0.52) * (blur * 0.52));
    let ma = f32::from(max_alpha);
    // Skip computing shadow deep inside the opaque card interior for 5x faster animation!
    let inner_hw = (hw - r - 2.0).max(0.0);
    let inner_hh = (hh - r - 2.0).max(0.0);
    for py in y0..y1 {
        let row = (py as u32 * bw) as usize;
        let pyf = py as f32 + 0.5;
        let in_inner_y = (pyf - cy).abs() < inner_hh;
        for px in x0..x1 {
            let pxf = px as f32 + 0.5;
            if in_inner_y && (pxf - cx).abs() < inner_hw {
                continue;
            }
            let d = sdf_rounded_rect(pxf, pyf, cx, cy, hw, hh, r);
            if d > blur * 2.0 {
                continue;
            }
            let falloff = if d <= 0.0 { 1.0 } else { (-d * d * inv_2sig2).exp() };
            let a = (ma * falloff).round() as u8;
            if a == 0 {
                continue;
            }
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], 0, 0, 0, a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_glow_rounded_rect_clipped(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    blur: f32,
    c: [u8; 4],
    clip_y0: i32,
    clip_y1: i32,
) {
    if blur <= 0.5 || c[3] == 0 {
        return;
    }
    let hw = w * 0.5;
    let hh = h * 0.5;
    let cx = x + hw;
    let cy = y + hh;
    let pad = (blur * 2.0).ceil() as i32;
    let x0 = (x.floor() as i32 - pad).max(0);
    let y0 = (y.floor() as i32 - pad).max(clip_y0.max(0));
    let x1 = ((x + w).ceil() as i32 + pad).min(bw as i32);
    let y1 = ((y + h).ceil() as i32 + pad).min(clip_y1.min(bh as i32));
    let inv_2sig2 = 1.0 / (2.0 * (blur * 0.5) * (blur * 0.5));
    let ma = f32::from(c[3]);
    let inner_hw = (hw - r - 2.0).max(0.0);
    let inner_hh = (hh - r - 2.0).max(0.0);
    for py in y0..y1 {
        let row = (py as u32 * bw) as usize;
        let pyf = py as f32 + 0.5;
        let in_inner_y = (pyf - cy).abs() < inner_hh;
        for px in x0..x1 {
            let pxf = px as f32 + 0.5;
            if in_inner_y && (pxf - cx).abs() < inner_hw {
                continue;
            }
            let d = sdf_rounded_rect(pxf, pyf, cx, cy, hw, hh, r);
            if d <= 0.0 || d > blur * 2.0 {
                continue;
            }
            let falloff = (-d * d * inv_2sig2).exp();
            let a = (ma * falloff).round() as u8;
            if a == 0 {
                continue;
            }
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

fn draw_radial_glow(rgba: &mut [u8], bw: u32, bh: u32, cx: f32, cy: f32, radius: f32, c: [u8; 4]) {
    let x0 = (cx - radius).floor().max(0.0) as i32;
    let y0 = (cy - radius).floor().max(0.0) as i32;
    let x1 = (cx + radius).ceil().min(bw as f32) as i32;
    let y1 = (cy + radius).ceil().min(bh as f32) as i32;
    let r2 = radius * radius;
    let ma = f32::from(c[3]);
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        let dy2 = dy * dy;
        let row = (py as u32 * bw) as usize;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let d2 = dx * dx + dy2;
            if d2 >= r2 {
                continue;
            }
            let t = 1.0 - (d2 / r2).sqrt();
            let a = (ma * t * t).round() as u8;
            if a == 0 {
                continue;
            }
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

fn fill_circle_aa(rgba: &mut [u8], bw: u32, bh: u32, cx: f32, cy: f32, r: f32, c: [u8; 4]) {
    let x0 = (cx - r - 1.0).floor().max(0.0) as i32;
    let y0 = (cy - r - 1.0).floor().max(0.0) as i32;
    let x1 = (cx + r + 2.0).ceil().min(bw as f32) as i32;
    let y1 = (cy + r + 2.0).ceil().min(bh as f32) as i32;
    let ba = f32::from(c[3]);
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        let row = (py as u32 * bw) as usize;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (ba * cov).round() as u8;
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_circle_aa(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    cx: f32,
    cy: f32,
    r: f32,
    thickness: f32,
    c: [u8; 4],
) {
    let ht = thickness * 0.5;
    let outer = r + ht + 1.5;
    let x0 = (cx - outer).floor().max(0.0) as i32;
    let y0 = (cy - outer).floor().max(0.0) as i32;
    let x1 = (cx + outer + 1.0).ceil().min(bw as f32) as i32;
    let y1 = (cy + outer + 1.0).ceil().min(bh as f32) as i32;
    let ba = f32::from(c[3]);
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        let row = (py as u32 * bw) as usize;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let d = ((dx * dx + dy * dy).sqrt() - r).abs();
            let cov = (ht + 0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (ba * cov).round() as u8;
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_aa_line(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thickness: f32,
    c: [u8; 4],
) {
    let ht = thickness * 0.5;
    let min_x = (x0.min(x1) - ht - 2.0).floor().max(0.0) as i32;
    let max_x = (x0.max(x1) + ht + 2.0).ceil().min(bw as f32) as i32;
    let min_y = (y0.min(y1) - ht - 2.0).floor().max(0.0) as i32;
    let max_y = (y0.max(y1) + ht + 2.0).ceil().min(bh as f32) as i32;
    let vx = x1 - x0;
    let vy = y1 - y0;
    let len2 = (vx * vx + vy * vy).max(1e-6);
    let ba = f32::from(c[3]);
    for py in min_y..max_y {
        let pyf = py as f32 + 0.5;
        let row = (py as u32 * bw) as usize;
        for px in min_x..max_x {
            let pxf = px as f32 + 0.5;
            let t = (((pxf - x0) * vx + (pyf - y0) * vy) / len2).clamp(0.0, 1.0);
            let dx = pxf - (x0 + t * vx);
            let dy = pyf - (y0 + t * vy);
            let d = (dx * dx + dy * dy).sqrt();
            let cov = (ht + 0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (ba * cov).round() as u8;
            let idx = (row + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], c[0], c[1], c[2], a);
        }
    }
}

fn draw_remote_play_icon_aa(rgba: &mut [u8], bw: u32, bh: u32, cx: f32, cy: f32, color: [u8; 4]) {
    let rx = cx - 9.5;
    let ry = cy - 9.0;
    stroke_rounded_rect_aa(rgba, bw, bh, rx, ry, 11.5, 18.0, 2.2, 1.7, color);
    fill_circle_aa(rgba, bw, bh, rx + 3.8, ry + 4.0, 1.3, color);
    draw_aa_line(rgba, bw, bh, rx + 8.5, ry + 11.0, rx + 8.5, ry + 15.0, 1.4, color);

    let arc_cx = cx + 2.5;
    let arc_cy = cy + 0.5;
    for &(rad, thick) in &[(5.2f32, 1.6f32), (9.2f32, 1.6f32)] {
        let outer = rad + thick + 1.5;
        let x0 = (arc_cx - 1.0).floor().max(0.0) as i32;
        let y0 = (arc_cy - outer).floor().max(0.0) as i32;
        let x1 = (arc_cx + outer + 1.0).ceil().min(bw as f32) as i32;
        let y1 = (arc_cy + outer + 1.0).ceil().min(bh as f32) as i32;
        let ba = f32::from(color[3]);
        for py in y0..y1 {
            let dy = py as f32 + 0.5 - arc_cy;
            let row = (py as u32 * bw) as usize;
            for px in x0..x1 {
                let dx = px as f32 + 0.5 - arc_cx;
                if dx < 0.0 || dy.abs() > dx * 1.1 {
                    continue;
                }
                let d = ((dx * dx + dy * dy).sqrt() - rad).abs();
                let cov = (thick * 0.5 + 0.5 - d).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let a = (ba * cov).round() as u8;
                let idx = (row + px as usize) * 4;
                blend_pixel(&mut rgba[idx..idx + 4], color[0], color[1], color[2], a);
            }
        }
    }
}

fn draw_search_icon_aa(rgba: &mut [u8], bw: u32, bh: u32, cx: f32, cy: f32, color: [u8; 4]) {
    stroke_circle_aa(rgba, bw, bh, cx - 2.0, cy - 2.0, 7.5, 2.0, color);
    draw_aa_line(rgba, bw, bh, cx + 3.6, cy + 3.6, cx + 9.2, cy + 9.2, 2.2, color);
}

fn blit_rect(dst: &mut [u8], bw: u32, bh: u32, x: i32, y: i32, src: &DecodedArt) {
    let sw = src.width as i32;
    let sh = src.height as i32;
    for sy in 0..sh {
        let dy = y + sy;
        if dy < 0 || dy >= bh as i32 {
            continue;
        }
        let dst_row = (dy as u32 * bw) as usize;
        let src_row = (sy as u32 * src.width) as usize;
        for sx in 0..sw {
            let dx = x + sx;
            if dx < 0 || dx >= bw as i32 {
                continue;
            }
            let si = (src_row + sx as usize) * 4;
            let di = (dst_row + dx as usize) * 4;
            dst[di..di + 4].copy_from_slice(&src.rgba[si..si + 4]);
        }
    }
}

fn blit_rounded_aa(dst: &mut [u8], bw: u32, bh: u32, x: i32, y: i32, src: &DecodedArt, r: f32) {
    blit_rounded_aa_clipped(dst, bw, bh, x, y, src, r, 0, bh as i32);
}

#[allow(clippy::too_many_arguments)]
fn blit_rounded_aa_clipped(
    dst: &mut [u8],
    bw: u32,
    bh: u32,
    x: i32,
    y: i32,
    src: &DecodedArt,
    r: f32,
    clip_y0: i32,
    clip_y1: i32,
) {
    let sw = src.width as i32;
    let sh = src.height as i32;
    let hw = sw as f32 * 0.5;
    let hh = sh as f32 * 0.5;
    let cx = x as f32 + hw;
    let cy = y as f32 + hh;
    let y_min = clip_y0.max(0);
    let y_max = clip_y1.min(bh as i32);
    for sy in 0..sh {
        let dy = y + sy;
        if dy < y_min || dy >= y_max {
            continue;
        }
        let dst_row = (dy as u32 * bw) as usize;
        let src_row = (sy as u32 * src.width) as usize;
        let pyf = dy as f32 + 0.5;
        let in_mid_y = (sy as f32) >= r + 1.0 && (sy as f32) <= (sh as f32 - r - 1.0);
        for sx in 0..sw {
            let dx = x + sx;
            if dx < 0 || dx >= bw as i32 {
                continue;
            }
            let si = (src_row + sx as usize) * 4;
            let di = (dst_row + dx as usize) * 4;
            let sa = src.rgba[si + 3];
            if sa == 0 {
                continue;
            }
            if in_mid_y && sa == 255 {
                dst[di..di + 4].copy_from_slice(&src.rgba[si..si + 4]);
                continue;
            }
            let d = sdf_rounded_rect(dx as f32 + 0.5, pyf, cx, cy, hw, hh, r);
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (f32::from(sa) * cov).round() as u8;
            blend_pixel(&mut dst[di..di + 4], src.rgba[si], src.rgba[si + 1], src.rgba[si + 2], a);
        }
    }
}

fn blit_circle_aa(dst: &mut [u8], bw: u32, bh: u32, cx: f32, cy: f32, r: f32, src: &DecodedArt) {
    let x0 = (cx - r - 1.0).floor().max(0.0) as i32;
    let y0 = (cy - r - 1.0).floor().max(0.0) as i32;
    let x1 = (cx + r + 2.0).ceil().min(bw as f32) as i32;
    let y1 = (cy + r + 2.0).ceil().min(bh as f32) as i32;
    let d_w = r * 2.0;
    for py in y0..y1 {
        let pyf = py as f32 + 0.5;
        let dy = pyf - cy;
        let row = (py as u32 * bw) as usize;
        let v = ((pyf - (cy - r)) / d_w).clamp(0.0, 0.9999);
        let sy = (v * src.height as f32) as u32;
        for px in x0..x1 {
            let pxf = px as f32 + 0.5;
            let dx = pxf - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let u = ((pxf - (cx - r)) / d_w).clamp(0.0, 0.9999);
            let sx = (u * src.width as f32) as u32;
            let si = ((sy * src.width + sx) * 4) as usize;
            let di = (row + px as usize) * 4;
            let a = (f32::from(src.rgba[si + 3]) * cov).round() as u8;
            blend_pixel(&mut dst[di..di + 4], src.rgba[si], src.rgba[si + 1], src.rgba[si + 2], a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_bitmap_fallback(
    rgba: &mut [u8],
    bw: u32,
    bh: u32,
    x: u32,
    y: u32,
    text: &str,
    scale: u32,
    color: [u8; 4],
) {
    let mut cx = x;
    for ch in text.chars() {
        if cx + 5 * scale >= bw {
            break;
        }
        if !ch.is_whitespace() {
            fill_rect(rgba, bw, bh, cx as i32, y as i32, (4 * scale) as i32, (6 * scale) as i32, color);
        }
        cx += 6 * scale;
    }
}

/// Sort key for alphabetical A-Z grids (ignores leading punctuation/whitespace).
fn sort_key_title(title: &str) -> (usize, String) {
    let idx = title_alpha_index(title);
    let clean: String = title
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    (idx, clean)
}

/// Maps a game title's first alphanumeric character to `0` (`#`) or `1..=26` (`A..=Z`).
fn title_alpha_index(title: &str) -> usize {
    for ch in title.chars() {
        if ch.is_ascii_alphabetic() {
            return (ch.to_ascii_uppercase() as u8 - b'A') as usize + 1;
        }
        if ch.is_ascii_digit() {
            return 0;
        }
    }
    0
}
