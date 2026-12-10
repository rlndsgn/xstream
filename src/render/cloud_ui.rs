//! Native Microsoft Xbox Cloud Gaming (`xCloud`) storefront & library UI.
//!
//! Renders a crisp, fluid vector-anti-aliased RGBA dashboard that adapts dynamically to any
//! display aspect ratio or live-resized window (Steam Deck `1280x800` 1:1 native, MacBook Pro
//! `16:10` fullscreen with zero black bars, `16:9` 1080p/4K, `21:9` ultrawide, and live macOS
//! window dragging):
//! - Analytical Signed Distance Field (SDF) sub-pixel anti-aliasing on every rounded corner,
//!   pill, circle, card mask, icon, focus halo, and Gaussian-falloff soft drop shadow
//! - Optical cap-height vertical text centering across all fonts (`Avenir Next` / `SF Pro` on
//!   macOS, `Roboto` / `Noto Sans` / `Cantarell` on Linux/SteamOS)
//! - Smooth 60 fps damped animations for the sliding tab pill, expanding Remote Play label,
//!   and vertical/horizontal card row scrolling on Home, Your Games, and All Games
//! - Pre-baked background & hero vignette caches + fast bilinear poster/hero blitting so live
//!   resizing and animations stay ultra-lightweight (~1–3 ms/frame) with zero artwork re-downloads
//!   and 0.0% idle CPU usage.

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

// Canonical artwork decode sizes (decoded once & bilinear-scaled cleanly on any window resize)
const POSTER_SRC_W: u32 = 260;
const POSTER_SRC_H: u32 = 348;
const HERO_SRC_W: u32 = 1920;
const HERO_SRC_H: u32 = 550;

/// Computes the crisp responsive UI canvas dimensions for any live window/drawable size.
///
/// - Matches the exact aspect ratio of `(win_w, win_h)` so the UI fills 100% edge-to-edge on
///   16:10 MacBook Pro, 16:10 Steam Deck (`1280x800` exact 1:1!), 16:9 displays, 21:9 ultrawides,
///   and arbitrarily resized macOS windows with ZERO black bars.
/// - Caps maximum dimensions at `1920x1080` to keep CPU rendering fast (<3ms) even on 3K/4K Retina.
/// - Enforces a legible floor (`>= 720x540` where aspect permits) and even dimensions.
pub fn compute_responsive_ui_size(win_w: u32, win_h: u32) -> (u32, u32) {
    let mut w = win_w.max(320) as f64;
    let mut h = win_h.max(240) as f64;

    if w > f64::from(CLOUD_UI_W) || h > f64::from(CLOUD_UI_H) {
        let down = (f64::from(CLOUD_UI_W) / w).min(f64::from(CLOUD_UI_H) / h);
        w *= down;
        h *= down;
    }

    const MIN_W: f64 = 720.0;
    const MIN_H: f64 = 540.0;
    if w < MIN_W || h < MIN_H {
        let up = (MIN_W / w).max(MIN_H / h);
        let max_up = (f64::from(CLOUD_UI_W) / w).min(f64::from(CLOUD_UI_H) / h);
        let factor = up.min(max_up).max(1.0);
        w *= factor;
        h *= factor;
    }

    let ui_w = ((w.round() as u32) & !1).clamp(320, CLOUD_UI_W);
    let ui_h = ((h.round() as u32) & !1).clamp(240, CLOUD_UI_H);
    (ui_w, ui_h)
}

/// Dynamic responsive layout metrics derived from the live UI canvas `(w, h)`.
#[derive(Debug, Clone, Copy)]
struct UiLayout {
    /// Unified chrome & typography scale factor (`0.68..=1.0`, `1.0` at 1080p height).
    s: f32,
    margin_x: i32,
    right_rail_x: f32,
    content_right: i32,
    nav_h: i32,
    nav_cy: f32,
    hero_h: u32,
    home_view_top: i32,
    home_view_bottom: i32,
    home_heading_gap: i32,
    home_row_stride: f32,
    search_y: f32,
    search_h: f32,
    grid_top: i32,
    grid_view_bottom: i32,
    grid_cols: usize,
    home_visible_cols: usize,
    card_w: u32,
    card_h: u32,
    card_gap: i32,
    grid_row_stride: f32,
    toolbar_y: i32,
    toolbar_h: i32,
    footer_h: i32,
}

impl UiLayout {
    fn compute(w: u32, h: u32) -> Self {
        let s = (h as f32 / 1080.0).clamp(0.68, 1.0);
        let margin_x = (w as f32 * 0.044).round().clamp(32.0, 88.0) as i32;
        let right_pad = (margin_x as f32).clamp(48.0, 92.0) as i32;
        let content_right = (w as i32 - right_pad).max(margin_x + 280);
        let right_rail_x = w as f32 - (right_pad as f32 * 0.5).clamp(24.0, 46.0);

        let footer_h = (54.0 * s).round().clamp(38.0, 54.0) as i32;
        let toolbar_h = (46.0 * s).round().clamp(34.0, 46.0) as i32;
        let toolbar_gap = (12.0 * s).round().clamp(8.0, 14.0) as i32;
        let toolbar_y = (h as i32 - footer_h - toolbar_gap - toolbar_h).max(200);
        let view_bottom = (toolbar_y - (14.0 * s).round().clamp(8.0, 16.0) as i32).max(180);

        let nav_h = (96.0 * s).round().clamp(66.0, 98.0) as i32;
        let nav_cy = (44.0 * s).clamp(30.0, 44.0);

        let search_y = (104.0 * s).round().clamp(72.0, 106.0);
        let search_h = (52.0 * s).round().clamp(38.0, 52.0);
        let grid_top = (search_y + search_h + (28.0 * s).round().clamp(16.0, 30.0)).round() as i32;
        let grid_view_bottom = view_bottom;

        // Compute responsive CSS-Grid-like column count and flush card width
        let avail_w = (content_right - margin_x).max(280) as f32;
        let card_gap = (24.0 * s).round().clamp(14.0, 26.0) as i32;
        let vis_grid_h = (grid_view_bottom - grid_top).max(240) as f32;
        let max_card_h = ((vis_grid_h - card_gap as f32 * 1.15) / 2.0).clamp(182.0, 356.0);
        let max_card_w = (max_card_h / (348.0 / 260.0)).clamp(148.0, 272.0);
        let grid_cols = ((avail_w + card_gap as f32) / (max_card_w + card_gap as f32))
            .ceil()
            .clamp(2.0, 8.0) as usize;
        let card_w = (((avail_w - (grid_cols.saturating_sub(1) as f32) * card_gap as f32)
            / grid_cols as f32)
            .floor() as u32)
            .clamp(124, 276);
        let card_h = ((card_w as f32 * (348.0 / 260.0)).round() as u32).clamp(166, 368);
        let grid_row_stride = (card_h as i32 + card_gap) as f32;

        // Hero & Home carousel geometry
        let hero_h = ((h as f32 * 0.51).round() as u32).clamp(240, h.saturating_sub(180).max(240));
        let home_heading_gap = (48.0 * s).round().clamp(34.0, 50.0) as i32;
        let home_view_top = ((h as f32 * 0.43).round() as i32)
            .min(view_bottom.saturating_sub(card_h as i32 + home_heading_gap + 12))
            .max(nav_h + 10);
        let home_view_bottom = view_bottom;
        let home_row_stride =
            (card_h as i32 + home_heading_gap + (36.0 * s).round().clamp(22.0, 40.0) as i32) as f32;

        Self {
            s,
            margin_x,
            right_rail_x,
            content_right,
            nav_h,
            nav_cy,
            hero_h,
            home_view_top,
            home_view_bottom,
            home_heading_gap,
            home_row_stride,
            search_y,
            search_h,
            grid_top,
            grid_view_bottom,
            grid_cols,
            home_visible_cols: grid_cols,
            card_w,
            card_h,
            card_gap,
            grid_row_stride,
            toolbar_y,
            toolbar_h,
            footer_h,
        }
    }

    #[inline]
    fn px(&self, base_1080: f32) -> f32 {
        base_1080 * self.s
    }

    #[inline]
    fn font_px(&self, base_1080: u16) -> u16 {
        (f32::from(base_1080) * self.s).round().max(11.0) as u16
    }

    fn visible_grid_rows(&self) -> usize {
        let vis_h = (self.grid_view_bottom - self.grid_top).max(1) as f32;
        (vis_h / self.grid_row_stride.max(1.0)).floor().max(1.0) as usize
    }
}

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

/// Tactile audio + controller haptic feedback cues emitted by `CloudUi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiFeedback {
    Move,
    Tab,
    Confirm,
    Back,
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloudTab {
    Home,
    YourGames,
    AllGames,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum GridSortOrder {
    #[default]
    AZ,
    ZA,
    Newest,
    Oldest,
}

impl GridSortOrder {
    const ALL: [Self; 4] = [Self::AZ, Self::ZA, Self::Newest, Self::Oldest];

    fn label(self) -> &'static str {
        match self {
            Self::AZ => "A to Z",
            Self::ZA => "Z to A",
            Self::Newest => "Newest to Oldest",
            Self::Oldest => "Oldest to Newest",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum GridAccessFilter {
    #[default]
    All,
    Owned,
    Free,
    GamePass,
}

impl GridAccessFilter {
    const ALL: [Self; 4] = [Self::All, Self::Owned, Self::Free, Self::GamePass];

    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Owned => "Owned",
            Self::Free => "Free",
            Self::GamePass => "Game Pass",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FocusArea {
    /// 0=Home, 1=Your Games, 2=All Games, 3=Remote Play icon
    TopBar(usize),
    /// Centered Search input capsule on Your Games & All Games (selectable with Up/Down!)
    SearchBar,
    /// Filter & Sort pill button right next to the Search input capsule
    FilterButton,
    /// Inside the open Filter & Sort popover (`section`: 0=Sort, 1=Access, 2=Category, 3=Reset/Done)
    FilterMenu { section: usize, item: usize },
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
    FilterButton,
    FilterBackdrop,
    FilterSort(GridSortOrder),
    FilterAccess(GridAccessFilter),
    FilterCategory(usize),
    FilterReset,
    FilterDone,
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
    wake_fn: Option<Arc<dyn Fn() + Send + Sync>>,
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
    fn new(wake_fn: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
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
        let wake_fn = self.wake_fn.clone();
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
        let wake_fn = self.wake_fn.clone();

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
            ("/system/fonts/Roboto-Regular.ttf", 0),
            ("/system/fonts/NotoSans-Regular.ttf", 0),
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
            ("/system/fonts/Roboto-Medium.ttf", 0),
            ("/usr/share/fonts/TTF/Roboto-Medium.ttf", 0),
            ("/usr/share/fonts/truetype/roboto/Roboto-Medium.ttf", 0),
            ("/usr/share/fonts/noto/NotoSans-SemiBold.ttf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf", 0),
            ("/usr/share/fonts/cantarell/Cantarell-Bold.otf", 0),
        ];
        let bold_candidates: &[(&str, u32)] = &[
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/system/fonts/Roboto-Bold.ttf", 0),
            ("/system/fonts/NotoSans-Bold.ttf", 0),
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

fn bake_ambient_background(w: u32, h: u32) -> Vec<u8> {
    let mut bg = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let t = y as f32 / h.max(1) as f32;
        let r = (20.0 - 7.0 * t).round() as u8;
        let g = (24.0 - 9.0 * t).round() as u8;
        let b = (30.0 - 11.0 * t).round() as u8;
        let row = (y * w) as usize;
        for x in 0..w as usize {
            let idx = (row + x) * 4;
            bg[idx] = r;
            bg[idx + 1] = g;
            bg[idx + 2] = b;
            bg[idx + 3] = 255;
        }
    }
    let glow_r = (w.max(h) as f32 * 0.42).clamp(360.0, 820.0);
    draw_radial_glow(&mut bg, w, h, w as f32 * 0.5, -glow_r * 0.1, glow_r, [20, 128, 42, 34]);
    bg
}

/// Interactive native Xbox Cloud Gaming storefront state + fluid vector-AA RGBA renderer.
pub struct CloudUi {
    pub rgba: Vec<u8>,
    width: u32,
    height: u32,
    layout: UiLayout,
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
    /// Cached filtered/sorted indices into the active grid slice (`your_games_alpha` or `all_games_alpha`),
    /// rebuilt ONLY when tab/search/filter/sort/metadata changes (eliminates 60 fps deep clones!).
    filtered_grid_indices: Vec<usize>,
    sel_row: usize,
    sel_col_per_row: Vec<usize>,
    scroll_col_per_row: Vec<usize>,
    grid_sel: usize,
    grid_scroll_row: usize,
    search_query: String,
    search_active: bool,
    pending_keyboard_req: Option<bool>,
    sort_order: GridSortOrder,
    access_filter: GridAccessFilter,
    category_filter: Option<String>,
    filter_menu_open: bool,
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
    focus_ring_x: f32,
    focus_ring_y: f32,
    focus_ring_w: f32,
    focus_ring_h: f32,
    focus_ring_alpha: f32,
    focus_ring_initialized: bool,
    pending_feedback: Vec<UiFeedback>,
    animating: bool,
}

impl CloudUi {
    pub fn new(
        catalog: CloudCatalog,
        has_xbox: bool,
        xbox_label: Option<String>,
        can_back_to_boot: bool,
        controller: ControllerFamily,
        initial_win_size: (u32, u32),
        wake_fn: Option<Arc<dyn Fn() + Send + Sync>>,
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

        let (ui_w, ui_h) = compute_responsive_ui_size(initial_win_size.0, initial_win_size.1);
        let layout = UiLayout::compute(ui_w, ui_h);
        let bg_cache = bake_ambient_background(ui_w, ui_h);
        let mut ui = Self {
            rgba: vec![0u8; (ui_w * ui_h * 4) as usize],
            width: ui_w,
            height: ui_h,
            layout,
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
            filtered_grid_indices: Vec::new(),
            sel_row: 0,
            sel_col_per_row: vec![0; row_count],
            scroll_col_per_row: vec![0; row_count],
            grid_sel: 0,
            grid_scroll_row: 0,
            search_query: String::new(),
            search_active: false,
            pending_keyboard_req: None,
            sort_order: GridSortOrder::AZ,
            access_filter: GridAccessFilter::All,
            category_filter: None,
            filter_menu_open: false,
            toast_msg: None,
            hit_rects: Vec::with_capacity(64),
            hover_target: None,
            font: UiFont::load_system(),
            app_icon: decode_embedded_app_icon(64),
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
            focus_ring_x: 0.0,
            focus_ring_y: 0.0,
            focus_ring_w: 0.0,
            focus_ring_h: 0.0,
            focus_ring_alpha: 1.0,
            focus_ring_initialized: false,
            pending_feedback: Vec::with_capacity(8),
            animating: false,
        };
        ui.rebuild_filtered_grid_indices();
        ui.prefetch_visible_art();
        ui
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Dynamically adapts the UI canvas & responsive layout to any live window/drawable resize.
    /// Returns `true` if dimensions changed and a fresh render is needed.
    pub fn resize(&mut self, win_w: u32, win_h: u32) -> bool {
        let (new_w, new_h) = compute_responsive_ui_size(win_w, win_h);
        if new_w == self.width && new_h == self.height {
            return false;
        }
        self.width = new_w;
        self.height = new_h;
        self.layout = UiLayout::compute(new_w, new_h);
        self.rgba.resize((new_w * new_h * 4) as usize, 0);
        self.bg_cache = bake_ambient_background(new_w, new_h);
        self.hero_cache_key.clear();
        self.tab_pill_initialized = false;
        self.focus_ring_initialized = false;

        // Keep glyph cache bounded across continuous live-resize drags
        if self.font.cache.len() > 4096 {
            self.font.cache.clear();
        }

        // Re-sync smooth scroll positions so the active selection stays framed after column reflow
        self.clamp_home_scroll();
        self.home_row_scroll_y = (self.sel_row as f32) * self.layout.home_row_stride;
        let step_x = (self.layout.card_w as i32 + self.layout.card_gap) as f32;
        for (i, cur_x) in self.home_col_scroll_x.iter_mut().enumerate() {
            *cur_x = self.scroll_col_per_row.get(i).copied().unwrap_or(0) as f32 * step_x;
        }
        let cols = self.layout.grid_cols.max(1);
        let vis_rows = self.layout.visible_grid_rows();
        let sel_row = self.grid_sel / cols;
        if sel_row < self.grid_scroll_row {
            self.grid_scroll_row = sel_row;
        } else if sel_row >= self.grid_scroll_row + vis_rows {
            self.grid_scroll_row = sel_row + 1 - vis_rows;
        }
        self.grid_scroll_y = (self.grid_scroll_row as f32) * self.layout.grid_row_stride;

        self.dirty = true;
        true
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

    /// Consumes pending Xbox UI sound + faint controller haptic feedback cues.
    pub fn drain_feedback(&mut self) -> Vec<UiFeedback> {
        std::mem::take(&mut self.pending_feedback)
    }

    fn emit_feedback(&mut self, fb: UiFeedback) {
        if self.pending_feedback.last().copied() != Some(fb) {
            self.pending_feedback.push(fb);
        }
    }

    /// Computes the focused game card's target `(x, content_y, w, h)` in vertical scroll-content
    /// space (so vertical row scrolling never fights the focus ring glide or causes bounce).
    fn target_card_focus_rect(&self) -> Option<(f32, f32, f32, f32)> {
        if self.focus != FocusArea::Content || self.filter_menu_open {
            return None;
        }
        let l = self.layout;
        let lift = l.px(10.0).round().max(6.0);
        let step_x = (l.card_w as i32 + l.card_gap) as f32;
        match self.tab {
            CloudTab::Home => {
                if self.rows.is_empty() || self.sel_row >= self.rows.len() {
                    return None;
                }
                if self.rows[self.sel_row].games.is_empty() {
                    return None;
                }
                let row_top_content =
                    l.home_view_top as f32 + l.px(12.0) + (self.sel_row as f32) * l.home_row_stride;
                let cards_y_content = row_top_content + l.home_heading_gap as f32 - lift;
                let sel_col = self.sel_col_per_row.get(self.sel_row).copied().unwrap_or(0);
                let col_scroll_px = self.home_col_scroll_x.get(self.sel_row).copied().unwrap_or(0.0);
                let cx = l.margin_x as f32 + (sel_col as f32) * step_x - col_scroll_px;
                Some((cx, cards_y_content, l.card_w as f32, l.card_h as f32))
            }
            CloudTab::YourGames | CloudTab::AllGames => {
                let total = self.filtered_grid_indices.len();
                if total == 0 {
                    return None;
                }
                let idx = self.grid_sel.min(total - 1);
                let cols = l.grid_cols.max(1);
                let r = idx / cols;
                let c = idx % cols;
                let cx = (l.margin_x + (c as i32) * (l.card_w as i32 + l.card_gap)) as f32;
                let cy_content = l.grid_top as f32 + (r as f32) * l.grid_row_stride - lift;
                Some((cx, cy_content, l.card_w as f32, l.card_h as f32))
            }
        }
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
        let font_sz = self.layout.font_px(19);
        let pad_x = self.layout.px(44.0).round() as i32;
        let min_w = self.layout.px(110.0).round() as i32;
        let inner_pad = self.layout.px(6.0).round().max(4.0) as i32;
        let tab_gap = self.layout.px(4.0).round().max(2.0) as i32;
        let mut widths = [0i32; 3];
        let mut total_w = inner_pad * 2 + tab_gap * 2;
        for (i, &(_, lbl)) in LABELS.iter().enumerate() {
            let w = (self.font.measure(lbl, font_sz, FontWeight::SemiBold) + pad_x).max(min_w);
            widths[i] = w;
            total_w += w;
        }
        let track_x = (self.width as i32 - total_w) / 2;
        let mut cx = track_x + inner_pad;
        let mut out = [
            (CloudTab::Home, "Home", 0, 0),
            (CloudTab::YourGames, "Your Games", 0, 0),
            (CloudTab::AllGames, "All Games", 0, 0),
        ];
        for i in 0..3 {
            out[i] = (LABELS[i].0, LABELS[i].1, cx, widths[i]);
            cx += widths[i] + tab_gap;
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
                        g.release_date = meta.release_date.clone();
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
            self.rebuild_filtered_grid_indices();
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
        let target_home_y = (self.sel_row as f32) * self.layout.home_row_stride;
        if (self.home_row_scroll_y - target_home_y).abs() > 0.5 {
            self.home_row_scroll_y += (target_home_y - self.home_row_scroll_y) * smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.home_row_scroll_y = target_home_y;
        }

        // 4. Smooth horizontal carousel gliding on Home
        let step_x = (self.layout.card_w as i32 + self.layout.card_gap) as f32;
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

        // 5. Smooth vertical grid scrolling on Your Games & All Games
        let target_grid_y = (self.grid_scroll_row as f32) * self.layout.grid_row_stride;
        if (self.grid_scroll_y - target_grid_y).abs() > 0.5 {
            self.grid_scroll_y += (target_grid_y - self.grid_scroll_y) * smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.grid_scroll_y = target_grid_y;
        }

        // 6. Crisp zero-bounce focus ring gliding cleanly from card to card in content space
        let ring_smooth = 1.0 - (-dt * 28.0).exp();
        if let Some((fx, fy, fw, fh)) = self.target_card_focus_rect() {
            if !self.focus_ring_initialized {
                self.focus_ring_x = fx;
                self.focus_ring_y = fy;
                self.focus_ring_w = fw;
                self.focus_ring_h = fh;
                self.focus_ring_alpha = 1.0;
                self.focus_ring_initialized = true;
            } else {
                let moving = (self.focus_ring_x - fx).abs() > 0.35
                    || (self.focus_ring_y - fy).abs() > 0.35
                    || (self.focus_ring_w - fw).abs() > 0.35
                    || (self.focus_ring_h - fh).abs() > 0.35;
                if moving {
                    self.focus_ring_x += (fx - self.focus_ring_x) * ring_smooth;
                    self.focus_ring_y += (fy - self.focus_ring_y) * ring_smooth;
                    self.focus_ring_w += (fw - self.focus_ring_w) * ring_smooth;
                    self.focus_ring_h += (fh - self.focus_ring_h) * ring_smooth;
                    self.dirty = true;
                    still_anim = true;
                } else {
                    self.focus_ring_x = fx;
                    self.focus_ring_y = fy;
                    self.focus_ring_w = fw;
                    self.focus_ring_h = fh;
                }
                if (self.focus_ring_alpha - 1.0).abs() > 0.01 {
                    self.focus_ring_alpha += (1.0 - self.focus_ring_alpha) * ring_smooth;
                    self.dirty = true;
                    still_anim = true;
                } else {
                    self.focus_ring_alpha = 1.0;
                }
            }
        } else if self.focus_ring_alpha > 0.01 {
            self.focus_ring_alpha += (0.0 - self.focus_ring_alpha) * ring_smooth;
            self.dirty = true;
            still_anim = true;
        } else {
            self.focus_ring_alpha = 0.0;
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

        // Handle navigation inside the open Filter & Sort popover first
        if self.filter_menu_open {
            if nav.back {
                self.close_filter_menu();
                return CloudUiAction::None;
            }
            let (mut section, mut item) = match self.focus {
                FocusArea::FilterMenu { section, item } => (section, item),
                _ => (0, 0),
            };
            let prev = (section, item);
            let cat_count = self.available_categories().len() + 1; // +1 for "All"
            let row_len = |sec: usize| -> usize {
                match sec {
                    0 => GridSortOrder::ALL.len(),
                    1 => GridAccessFilter::ALL.len(),
                    2 => cat_count,
                    _ => 2, // Reset Filters, Done
                }
            };
            if nav.up && section > 0 {
                section -= 1;
                item = item.min(row_len(section).saturating_sub(1));
            } else if nav.down && section < 3 {
                section += 1;
                item = item.min(row_len(section).saturating_sub(1));
            } else if nav.left && item > 0 {
                item -= 1;
            } else if nav.right && item + 1 < row_len(section) {
                item += 1;
            } else if nav.confirm {
                match section {
                    0 => {
                        if let Some(&ord) = GridSortOrder::ALL.get(item) {
                            self.set_sort_order(ord);
                            self.emit_feedback(UiFeedback::Confirm);
                        }
                    }
                    1 => {
                        if let Some(&acc) = GridAccessFilter::ALL.get(item) {
                            self.set_access_filter(acc);
                            self.emit_feedback(UiFeedback::Confirm);
                        }
                    }
                    2 => {
                        self.set_category_index(item);
                        self.emit_feedback(UiFeedback::Confirm);
                    }
                    _ => {
                        if item == 0 {
                            self.reset_filters();
                            self.emit_feedback(UiFeedback::Back);
                        } else {
                            self.emit_feedback(UiFeedback::Confirm);
                            self.close_filter_menu();
                            return CloudUiAction::None;
                        }
                    }
                }
            }
            if (section, item) != prev {
                self.emit_feedback(UiFeedback::Move);
            }
            self.focus = FocusArea::FilterMenu { section, item };
            self.prefetch_visible_art();
            return CloudUiAction::None;
        }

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
            self.emit_feedback(UiFeedback::Confirm);
            return CloudUiAction::LaunchRemotePlay;
        }
        if nav.y && !self.search_active {
            if self.tab == CloudTab::Home {
                self.switch_tab(CloudTab::AllGames);
            }
            self.focus = FocusArea::SearchBar;
            self.set_search_active(true);
            self.emit_feedback(UiFeedback::Tab);
            return CloudUiAction::None;
        }
        if nav.back {
            return self.handle_back_action();
        }

        let prev_focus = self.focus;
        let prev_row = self.sel_row;
        let prev_col = self.sel_col_per_row.get(self.sel_row).copied().unwrap_or(0);
        let prev_grid_sel = self.grid_sel;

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
                        3 if self.has_xbox => {
                            self.emit_feedback(UiFeedback::Confirm);
                            return CloudUiAction::LaunchRemotePlay;
                        }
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
                } else if nav.right && !self.search_active {
                    self.focus = FocusArea::FilterButton;
                } else if nav.confirm {
                    if self.search_active {
                        self.set_search_active(false);
                        self.focus = FocusArea::Content;
                        self.emit_feedback(UiFeedback::Confirm);
                    } else {
                        self.set_search_active(true);
                        self.emit_feedback(UiFeedback::Confirm);
                    }
                }
            }
            FocusArea::FilterButton => {
                if nav.up {
                    self.focus = FocusArea::TopBar(self.tab_index());
                } else if nav.down {
                    self.focus = FocusArea::Content;
                } else if nav.left {
                    self.focus = FocusArea::SearchBar;
                } else if nav.confirm {
                    self.open_filter_menu();
                }
            }
            FocusArea::FilterMenu { .. } => {}
            FocusArea::Content => match self.tab {
                CloudTab::Home => {
                    if self.rows.is_empty() {
                        if nav.up {
                            self.focus = FocusArea::TopBar(0);
                            self.emit_feedback(UiFeedback::Move);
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
                    let cols = self.layout.grid_cols.max(1);
                    let total = self.filtered_grid_indices.len();
                    if total == 0 {
                        if nav.up {
                            self.focus = FocusArea::SearchBar;
                            self.emit_feedback(UiFeedback::Move);
                        }
                        return CloudUiAction::None;
                    }
                    if self.grid_sel >= total {
                        self.grid_sel = total - 1;
                    }
                    if nav.left && self.grid_sel % cols > 0 {
                        self.grid_sel -= 1;
                    } else if nav.right && self.grid_sel + 1 < total && self.grid_sel % cols < cols - 1 {
                        self.grid_sel += 1;
                    } else if nav.up {
                        if self.grid_sel >= cols {
                            self.grid_sel -= cols;
                        } else {
                            self.focus = FocusArea::SearchBar;
                        }
                    } else if nav.down {
                        if self.grid_sel + cols < total {
                            self.grid_sel += cols;
                        } else if self.grid_sel / cols < (total - 1) / cols {
                            self.grid_sel = total - 1;
                        }
                    } else if nav.confirm {
                        return self.activate_selected_game();
                    }
                    let sel_row = self.grid_sel / cols;
                    let vis_rows = self.layout.visible_grid_rows();
                    if sel_row < self.grid_scroll_row {
                        self.grid_scroll_row = sel_row;
                    } else if sel_row >= self.grid_scroll_row + vis_rows {
                        self.grid_scroll_row = sel_row + 1 - vis_rows;
                    }
                }
            },
        }

        let new_col = self.sel_col_per_row.get(self.sel_row).copied().unwrap_or(0);
        if self.focus != prev_focus
            || self.sel_row != prev_row
            || new_col != prev_col
            || self.grid_sel != prev_grid_sel
        {
            self.emit_feedback(UiFeedback::Move);
        }

        self.prefetch_visible_art();
        CloudUiAction::None
    }

    fn open_filter_menu(&mut self) {
        self.set_search_active(false);
        self.filter_menu_open = true;
        self.focus = FocusArea::FilterMenu { section: 0, item: 0 };
        self.emit_feedback(UiFeedback::Tab);
        self.dirty = true;
    }

    fn close_filter_menu(&mut self) {
        self.filter_menu_open = false;
        self.focus = FocusArea::FilterButton;
        self.emit_feedback(UiFeedback::Back);
        self.dirty = true;
    }

    fn set_sort_order(&mut self, order: GridSortOrder) {
        if self.sort_order != order {
            self.sort_order = order;
            self.grid_sel = 0;
            self.grid_scroll_row = 0;
            self.grid_scroll_y = 0.0;
            self.focus_ring_initialized = false;
            self.dirty = true;
            self.rebuild_filtered_grid_indices();
            self.prefetch_visible_art();
        }
    }

    fn set_access_filter(&mut self, filter: GridAccessFilter) {
        if self.access_filter != filter {
            self.access_filter = filter;
            self.grid_sel = 0;
            self.grid_scroll_row = 0;
            self.grid_scroll_y = 0.0;
            self.focus_ring_initialized = false;
            self.dirty = true;
            self.rebuild_filtered_grid_indices();
            self.prefetch_visible_art();
        }
    }

    fn set_category_index(&mut self, idx: usize) {
        let cats = self.available_categories();
        let next = if idx == 0 {
            None
        } else {
            cats.get(idx - 1).cloned()
        };
        if self.category_filter != next {
            self.category_filter = next;
            self.grid_sel = 0;
            self.grid_scroll_row = 0;
            self.grid_scroll_y = 0.0;
            self.focus_ring_initialized = false;
            self.dirty = true;
            self.rebuild_filtered_grid_indices();
            self.prefetch_visible_art();
        }
    }

    fn reset_filters(&mut self) {
        self.sort_order = GridSortOrder::AZ;
        self.access_filter = GridAccessFilter::All;
        self.category_filter = None;
        self.grid_sel = 0;
        self.grid_scroll_row = 0;
        self.grid_scroll_y = 0.0;
        self.focus_ring_initialized = false;
        self.dirty = true;
        self.rebuild_filtered_grid_indices();
        self.prefetch_visible_art();
    }

    fn active_filter_count(&self) -> usize {
        let mut n = 0;
        if self.sort_order != GridSortOrder::AZ {
            n += 1;
        }
        if self.access_filter != GridAccessFilter::All {
            n += 1;
        }
        if self.category_filter.is_some() {
            n += 1;
        }
        n
    }

    /// Collects real Microsoft Store categories present in the active grid tab (with preferred
    /// popular Xbox genres surfaced cleanly first).
    fn available_categories(&self) -> Vec<String> {
        let base: &[CloudGame] = match self.tab {
            CloudTab::YourGames => &self.your_games_alpha,
            CloudTab::AllGames | CloudTab::Home => &self.all_games_alpha,
        };
        let mut counts: HashMap<String, usize> = HashMap::new();
        for g in base {
            for cat in &g.categories {
                let c = cat.trim();
                if !c.is_empty() && !c.eq_ignore_ascii_case("Games") {
                    *counts.entry(c.to_string()).or_insert(0) += 1;
                }
            }
        }
        let mut list: Vec<(String, usize)> = counts.into_iter().collect();
        list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out: Vec<String> = list.into_iter().take(11).map(|(c, _)| c).collect();
        // Ensure core Xbox categories are visible even before full catalog hydration
        if out.is_empty() {
            for fallback in [
                "Action & adventure",
                "Racing & flying",
                "Role playing",
                "Shooter",
                "Sports",
                "Strategy",
                "Simulation",
            ] {
                out.push(fallback.to_string());
            }
        }
        out
    }

    fn handle_back_action(&mut self) -> CloudUiAction {
        if self.filter_menu_open {
            self.close_filter_menu();
            return CloudUiAction::None;
        }
        if self.search_active {
            self.set_search_active(false);
            self.emit_feedback(UiFeedback::Back);
            return CloudUiAction::None;
        }
        if self.tab != CloudTab::Home {
            self.emit_feedback(UiFeedback::Back);
            self.switch_tab(CloudTab::Home);
            return CloudUiAction::None;
        }
        if !matches!(self.focus, FocusArea::Content) {
            self.focus = FocusArea::Content;
            self.emit_feedback(UiFeedback::Back);
            self.dirty = true;
            return CloudUiAction::None;
        }
        if self.can_back_to_boot {
            self.emit_feedback(UiFeedback::Back);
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
                self.rebuild_filtered_grid_indices();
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
            self.rebuild_filtered_grid_indices();
            self.prefetch_visible_art();
            return true;
        }
        false
    }

    pub fn handle_mouse_move(&mut self, ui_x: u32, ui_y: u32) {
        let px = ui_x.min(self.width) as i32;
        let py = ui_y.min(self.height) as i32;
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
                        self.emit_feedback(UiFeedback::Move);
                        self.dirty = true;
                        self.prefetch_visible_art();
                    }
                }
                HitTarget::GridCard { index } => {
                    if self.grid_sel != index || self.focus != FocusArea::Content {
                        self.grid_sel = index;
                        self.focus = FocusArea::Content;
                        self.emit_feedback(UiFeedback::Move);
                        self.dirty = true;
                        self.prefetch_visible_art();
                    }
                }
                _ => {}
            }
        }
    }

    pub fn handle_mouse_click(&mut self, ui_x: u32, ui_y: u32) -> CloudUiAction {
        let px = ui_x.min(self.width) as i32;
        let py = ui_y.min(self.height) as i32;
        for rect in self.hit_rects.iter().rev() {
            if rect.contains(px, py) {
                return match rect.target {
                    HitTarget::Tab(tab) => {
                        self.switch_tab(tab);
                        CloudUiAction::None
                    }
                    HitTarget::RemotePlay => {
                        self.set_search_active(false);
                        self.emit_feedback(UiFeedback::Confirm);
                        CloudUiAction::LaunchRemotePlay
                    }
                    HitTarget::SearchBar => {
                        self.filter_menu_open = false;
                        self.focus = FocusArea::SearchBar;
                        self.set_search_active(true);
                        self.emit_feedback(UiFeedback::Confirm);
                        CloudUiAction::None
                    }
                    HitTarget::FilterButton => {
                        if self.filter_menu_open {
                            self.close_filter_menu();
                        } else {
                            self.open_filter_menu();
                        }
                        CloudUiAction::None
                    }
                    HitTarget::FilterBackdrop | HitTarget::FilterDone => {
                        self.close_filter_menu();
                        CloudUiAction::None
                    }
                    HitTarget::FilterSort(ord) => {
                        self.set_sort_order(ord);
                        self.emit_feedback(UiFeedback::Confirm);
                        CloudUiAction::None
                    }
                    HitTarget::FilterAccess(acc) => {
                        self.set_access_filter(acc);
                        self.emit_feedback(UiFeedback::Confirm);
                        CloudUiAction::None
                    }
                    HitTarget::FilterCategory(idx) => {
                        self.set_category_index(idx);
                        self.emit_feedback(UiFeedback::Confirm);
                        CloudUiAction::None
                    }
                    HitTarget::FilterReset => {
                        self.reset_filters();
                        self.emit_feedback(UiFeedback::Back);
                        CloudUiAction::None
                    }
                    HitTarget::AlphaLetter(alpha_idx) => {
                        self.jump_to_alpha_letter(alpha_idx);
                        self.emit_feedback(UiFeedback::Tab);
                        CloudUiAction::None
                    }
                    HitTarget::ActionPlay => {
                        if self.filter_menu_open {
                            self.close_filter_menu();
                            CloudUiAction::None
                        } else if self.focus == FocusArea::FilterButton {
                            self.open_filter_menu();
                            CloudUiAction::None
                        } else if self.focus == FocusArea::SearchBar {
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
                    self.emit_feedback(UiFeedback::Move);
                    self.dirty = true;
                } else if delta_y > 0 && self.sel_row > 0 {
                    self.sel_row -= 1;
                    self.emit_feedback(UiFeedback::Move);
                    self.dirty = true;
                }
            }
            CloudTab::YourGames | CloudTab::AllGames => {
                let cols = self.layout.grid_cols.max(1);
                let total = self.filtered_grid_indices.len();
                let max_row = total.saturating_sub(1) / cols;
                let max_scroll = max_row.saturating_sub(self.layout.visible_grid_rows().saturating_sub(1));
                if delta_y < 0 && self.grid_scroll_row < max_scroll {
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
        let base = self.grid_base();
        let target_idx = self
            .filtered_grid_indices
            .iter()
            .position(|&i| base.get(i).is_some_and(|g| title_alpha_index(&g.title) == alpha_idx));
        if let Some(idx) = target_idx {
            let cols = self.layout.grid_cols.max(1);
            self.set_search_active(false);
            self.focus = FocusArea::Content;
            self.grid_sel = idx;
            self.grid_scroll_row = idx / cols;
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
            self.filter_menu_open = false;
            self.search_query.clear();
            self.sort_order = GridSortOrder::AZ;
            self.access_filter = GridAccessFilter::All;
            self.category_filter = None;
            self.grid_sel = 0;
            self.grid_scroll_row = 0;
            self.grid_scroll_y = 0.0;
            self.focus_ring_initialized = false;
            self.emit_feedback(UiFeedback::Tab);
        }
        self.tab = tab;
        self.focus = FocusArea::Content;
        self.dirty = true;
        self.rebuild_filtered_grid_indices();
        self.prefetch_visible_art();
    }

    fn clamp_home_scroll(&mut self) {
        if self.sel_row >= self.rows.len() {
            return;
        }
        let visible_cols = self.layout.home_visible_cols.max(1);
        let col = self.sel_col_per_row[self.sel_row];
        let scroll = &mut self.scroll_col_per_row[self.sel_row];
        if col < *scroll {
            *scroll = col;
        } else if col >= *scroll + visible_cols {
            *scroll = col + 1 - visible_cols;
        }
    }

    fn grid_base(&self) -> &[CloudGame] {
        match self.tab {
            CloudTab::YourGames => &self.your_games_alpha,
            CloudTab::AllGames | CloudTab::Home => &self.all_games_alpha,
        }
    }

    fn rebuild_filtered_grid_indices(&mut self) {
        let base: &[CloudGame] = match self.tab {
            CloudTab::YourGames => &self.your_games_alpha,
            CloudTab::AllGames | CloudTab::Home => &self.all_games_alpha,
        };
        let q = self.search_query.trim().to_ascii_lowercase();
        let cat_filter = self.category_filter.as_deref();
        self.filtered_grid_indices.clear();
        for (i, g) in base.iter().enumerate() {
            if !q.is_empty()
                && !g.title.to_ascii_lowercase().contains(&q)
                && !g.publisher.to_ascii_lowercase().contains(&q)
                && !g.categories.iter().any(|c| c.to_ascii_lowercase().contains(&q))
            {
                continue;
            }
            match self.access_filter {
                GridAccessFilter::All => {}
                GridAccessFilter::Owned => {
                    if !g.is_owned {
                        continue;
                    }
                }
                GridAccessFilter::Free => {
                    if !g.is_free_to_play {
                        continue;
                    }
                }
                GridAccessFilter::GamePass => {
                    if !g.is_gamepass {
                        continue;
                    }
                }
            }
            if let Some(target_cat) = cat_filter
                && !g.categories.iter().any(|c| c.eq_ignore_ascii_case(target_cat))
            {
                continue;
            }
            self.filtered_grid_indices.push(i);
        }

        match self.sort_order {
            GridSortOrder::AZ => {} // base slices are already sorted A->Z
            GridSortOrder::ZA => {
                self.filtered_grid_indices.reverse();
            }
            GridSortOrder::Newest => {
                self.filtered_grid_indices.sort_by(|&ia, &ib| {
                    let a = &base[ia];
                    let b = &base[ib];
                    match (&b.release_date, &a.release_date) {
                        (Some(db), Some(da)) => db
                            .cmp(da)
                            .then_with(|| sort_key_title(&a.title).cmp(&sort_key_title(&b.title))),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => sort_key_title(&a.title).cmp(&sort_key_title(&b.title)),
                    }
                });
            }
            GridSortOrder::Oldest => {
                self.filtered_grid_indices.sort_by(|&ia, &ib| {
                    let a = &base[ia];
                    let b = &base[ib];
                    match (&a.release_date, &b.release_date) {
                        (Some(da), Some(db)) => da
                            .cmp(db)
                            .then_with(|| sort_key_title(&a.title).cmp(&sort_key_title(&b.title))),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => sort_key_title(&a.title).cmp(&sort_key_title(&b.title)),
                    }
                });
            }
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
                let base = self.grid_base();
                self.filtered_grid_indices
                    .get(self.grid_sel)
                    .or_else(|| self.filtered_grid_indices.first())
                    .and_then(|&i| base.get(i))
                    .cloned()
            }
        }
    }

    fn activate_selected_game(&mut self) -> CloudUiAction {
        let Some(game) = self.selected_game() else {
            return CloudUiAction::None;
        };
        if game.playable && !game.title_id.is_empty() {
            self.emit_feedback(UiFeedback::Confirm);
            CloudUiAction::LaunchCloudGame(game)
        } else if game.is_free_to_play {
            self.emit_feedback(UiFeedback::Blocked);
            self.set_toast(format!(
                "Claim {} (Free) on xbox.com first to stream it, or launch a game from Your Playable Cloud Games.",
                game.title
            ));
            CloudUiAction::None
        } else if !self.catalog.playable_now.is_empty() {
            self.emit_feedback(UiFeedback::Blocked);
            self.set_toast(format!(
                "{} requires Game Pass or ownership — choose any title in Your Playable Cloud Games.",
                game.title
            ));
            CloudUiAction::None
        } else {
            self.emit_feedback(UiFeedback::Blocked);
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
                self.art.request(key, url.clone(), HERO_SRC_W, HERO_SRC_H);
            }
            self.last_hero_pid = sel.product_id.clone();
        }
        match self.tab {
            CloudTab::Home => {
                let mut missing_meta = Vec::new();
                let r_start = self.sel_row.saturating_sub(1);
                let r_end = (self.sel_row + 2).min(self.rows.len());
                let fetch_cols = self.layout.home_visible_cols + 3;
                for r_idx in r_start..r_end {
                    let start = self.scroll_col_per_row.get(r_idx).copied().unwrap_or(0);
                    let end = (start + fetch_cols).min(self.rows[r_idx].games.len());
                    for g in &self.rows[r_idx].games[start..end] {
                        if let Some(url) = &g.poster_url {
                            let key = format!("poster_{}", g.product_id);
                            self.art.request(key, url.clone(), POSTER_SRC_W, POSTER_SRC_H);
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
                let cols = self.layout.grid_cols.max(1);
                let start_row = self.grid_scroll_row.saturating_sub(1);
                let base = self.grid_base();
                let visible: Vec<(String, Option<String>)> = self
                    .filtered_grid_indices
                    .iter()
                    .skip(start_row * cols)
                    .take(cols * 5)
                    .filter_map(|&i| base.get(i))
                    .map(|g| (g.product_id.clone(), g.poster_url.clone()))
                    .collect();
                let mut missing_meta = Vec::new();
                for (pid, url) in visible {
                    if let Some(u) = url {
                        let key = format!("poster_{pid}");
                        self.art.request(key, u, POSTER_SRC_W, POSTER_SRC_H);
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

    /// Renders the complete fluid vector-AA Xbox Cloud Gaming dashboard into `self.rgba`.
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
        self.render_bottom_gradient_scrim();
        self.render_bottom_action_toolbar();
        self.render_footer_bar();
        if self.filter_menu_open {
            self.render_filter_popover();
        }
        self.render_toast();
        self.dirty = false;
    }

    fn render_top_navbar(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const MUTED: [u8; 4] = [176, 185, 196, 255];
        const XBOX_GREEN: [u8; 4] = [16, 124, 16, 255];
        const GREEN_BRIGHT: [u8; 4] = [34, 178, 66, 255];

        let l = self.layout;
        let bw = self.width;
        let bh = self.height;

        // Soft top vignette behind navbar so it blends over full-bleed hero art
        for y in 0..l.nav_h {
            let t = 1.0 - (y as f32 / l.nav_h.max(1) as f32);
            let a = (t * t * 195.0).round() as u8;
            blend_rect(&mut self.rgba, bw, bh, 0, y, bw as i32, 1, [10, 12, 16, a]);
        }

        let nav_cy = l.nav_cy;
        let (track_x, track_w, tabs) = self.compute_centered_tab_geometry();
        let track_h = l.px(48.0).round().clamp(34.0, 48.0) as i32;
        let track_y = (nav_cy - track_h as f32 * 0.5).round() as i32;
        let track_r = track_h as f32 * 0.5;

        let bump_w = l.px(46.0).round().clamp(34.0, 46.0) as i32;
        let bump_h = l.px(28.0).round().clamp(22.0, 28.0) as i32;
        let bump_gap = l.px(14.0).round().clamp(8.0, 14.0) as i32;

        // --- LEFT: Official xStream App Icon + optically vertically centered wordmark ---
        let icon_sz = l.px(42.0).round().clamp(30.0, 42.0) as i32;
        let icon_x = l.margin_x;
        let icon_y = (nav_cy - icon_sz as f32 * 0.5).round() as i32;
        let icon_r = l.px(10.0).clamp(7.0, 10.0);
        if let Some(icon) = &self.app_icon {
            blit_rounded_aa_scaled_clipped(
                &mut self.rgba,
                bw,
                bh,
                icon_x,
                icon_y,
                icon_sz,
                icon_sz,
                icon,
                icon_r,
                0,
                bh as i32,
            );
        } else {
            fill_circle_aa(&mut self.rgba, bw, bh, icon_x as f32 + icon_sz as f32 * 0.5, nav_cy, icon_sz as f32 * 0.48, XBOX_GREEN);
        }

        let brand_font = l.font_px(25);
        let brand_x = icon_x + icon_sz + l.px(14.0).round() as i32;
        let brand_w = self.font.measure("xStream", brand_font, FontWeight::Bold);
        let show_bumpers = (track_x - bump_w - bump_gap) > (icon_x + icon_sz + 14);
        let left_limit = if show_bumpers {
            track_x - bump_w - bump_gap - 14
        } else {
            track_x - 14
        };
        if brand_x + brand_w <= left_limit {
            self.font.draw_vcenter(
                &mut self.rgba,
                bw,
                bh,
                brand_x,
                nav_cy,
                "xStream",
                brand_font,
                FontWeight::Bold,
                WHITE,
            );
        }

        // --- CENTER: Always horizontally centered sleek glass tab switcher + LB/RB bumpers ---
        fill_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            track_x as f32,
            track_y as f32,
            track_w as f32,
            track_h as f32,
            track_r,
            [22, 26, 33, 218],
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            track_x as f32,
            track_y as f32,
            track_w as f32,
            track_h as f32,
            track_r,
            1.2,
            [255, 255, 255, 32],
        );

        // LB/RB (or L1/R1) bumper badges optically centered vertically with the tab bar
        if show_bumpers {
            let lb_lbl = self.controller.lb_label();
            let rb_lbl = self.controller.rb_label();
            let bump_y = (nav_cy - bump_h as f32 * 0.5).round() as i32;
            self.draw_bumper_badge(track_x - bump_w - bump_gap, bump_y, bump_w, bump_h, lb_lbl);
            self.draw_bumper_badge(track_x + track_w + bump_gap, bump_y, bump_w, bump_h, rb_lbl);
        }

        // Smoothly sliding active tab pill (vibrant neon green with crisp black label)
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
        let pill_inset = l.px(5.0).round().max(3.0);
        let pill_y = track_y as f32 + pill_inset;
        let pill_h = (track_h as f32 - pill_inset * 2.0).max(20.0);
        let topbar_on_tabs = matches!(self.focus, FocusArea::TopBar(0..=2));
        fill_pill_gradient_aa(
            &mut self.rgba,
            bw,
            bh,
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            pill_h * 0.5,
            [62, 255, 114, 255],
            [34, 232, 90, 255],
        );
        if topbar_on_tabs {
            stroke_rounded_rect_aa(
                &mut self.rgba,
                bw,
                bh,
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                pill_h * 0.5,
                1.8,
                [255, 255, 255, 235],
            );
        }

        let tab_font = l.font_px(19);
        for (idx, &(tab, label, tx, tw)) in tabs.iter().enumerate() {
            let active = self.tab == tab;
            let focused = self.focus == FocusArea::TopBar(idx);
            let hovered = self.hover_target == Some(HitTarget::Tab(tab));

            if (focused || hovered) && !active {
                fill_rounded_rect_aa(
                    &mut self.rgba,
                    bw,
                    bh,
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
                        bw,
                        bh,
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

            let weight = if active {
                FontWeight::Bold
            } else if focused {
                FontWeight::SemiBold
            } else {
                FontWeight::Regular
            };
            let col = if active {
                [10, 14, 16, 255]
            } else if focused || hovered {
                WHITE
            } else {
                MUTED
            };
            self.font.draw_center_xy(
                &mut self.rgba,
                bw,
                bh,
                tx as f32 + tw as f32 * 0.5,
                nav_cy,
                label,
                tab_font,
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

        // --- RIGHT: Circular Xbox Gamerpic ONLY + Remote Play Icon Button (flat, no shadows) ---
        let avatar_d = l.px(46.0).round().clamp(34.0, 46.0) as i32;
        let avatar_x = bw as i32 - l.margin_x - avatar_d;
        let avatar_cx = avatar_x as f32 + avatar_d as f32 * 0.5;
        let avatar_cy = nav_cy;
        let avatar_r = avatar_d as f32 * 0.5;

        if let Some(pic) = self.art.get("user_gamerpic") {
            blit_circle_aa(&mut self.rgba, bw, bh, avatar_cx, avatar_cy, avatar_r, pic);
        } else {
            fill_circle_aa(&mut self.rgba, bw, bh, avatar_cx, avatar_cy, avatar_r, XBOX_GREEN);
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
                bw,
                bh,
                avatar_cx,
                avatar_cy,
                &initial,
                l.font_px(20),
                FontWeight::Bold,
                WHITE,
            );
        }
        stroke_circle_aa(&mut self.rgba, bw, bh, avatar_cx, avatar_cy, avatar_r, 1.5, [255, 255, 255, 75]);
        let dot_off = avatar_r * 0.65;
        let dot_x = avatar_cx + dot_off;
        let dot_y = avatar_cy + dot_off;
        fill_circle_aa(&mut self.rgba, bw, bh, dot_x, dot_y, l.px(7.2).max(5.2), [14, 17, 22, 255]);
        fill_circle_aa(&mut self.rgba, bw, bh, dot_x, dot_y, l.px(5.0).max(3.6), [46, 213, 95, 255]);

        if self.has_xbox {
            let rp_label = "Remote Play";
            let rp_font = l.font_px(17);
            let label_w = self.font.measure(rp_label, rp_font, FontWeight::SemiBold);
            let collapsed_w = avatar_d as f32;
            let right_barrier = if show_bumpers {
                (track_x + track_w + bump_gap + bump_w + 14) as f32
            } else {
                (track_x + track_w + 14) as f32
            };
            let rp_gap = l.px(16.0).clamp(10.0, 16.0);
            let max_rp_w = ((avatar_x as f32 - rp_gap) - right_barrier).max(collapsed_w);
            let expanded_w = (collapsed_w + label_w as f32 + l.px(22.0)).min(max_rp_w);
            let t = self.remote_expand_t.clamp(0.0, 1.0);
            let rp_w = collapsed_w + (expanded_w - collapsed_w) * t;
            let rp_h = collapsed_w;
            let rp_r = rp_h * 0.5;
            let rp_x = (avatar_x as f32 - rp_gap) - rp_w;
            let rp_y = nav_cy - rp_h * 0.5;
            let focused = self.focus == FocusArea::TopBar(3);
            let hovered = self.hover_target == Some(HitTarget::RemotePlay);

            if focused || hovered {
                fill_pill_gradient_aa(
                    &mut self.rgba,
                    bw,
                    bh,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    rp_r,
                    GREEN_BRIGHT,
                    XBOX_GREEN,
                );
                stroke_rounded_rect_aa(
                    &mut self.rgba,
                    bw,
                    bh,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    rp_r,
                    if focused { 2.0 } else { 1.3 },
                    [255, 255, 255, if focused { 235 } else { 140 }],
                );
            } else {
                fill_rounded_rect_aa(
                    &mut self.rgba,
                    bw,
                    bh,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    rp_r,
                    [26, 31, 40, 215],
                );
                stroke_rounded_rect_aa(
                    &mut self.rgba,
                    bw,
                    bh,
                    rp_x,
                    rp_y,
                    rp_w,
                    rp_h,
                    rp_r,
                    1.2,
                    [255, 255, 255, 38],
                );
            }

            draw_remote_play_icon_aa(&mut self.rgba, bw, bh, rp_x + rp_r, nav_cy, WHITE);

            if t > 0.15 && (expanded_w - collapsed_w) > (label_w as f32 * 0.85) {
                let text_alpha = (((t - 0.15) / 0.85).clamp(0.0, 1.0) * 255.0).round() as u8;
                self.font.draw_vcenter(
                    &mut self.rgba,
                    bw,
                    bh,
                    (rp_x + collapsed_w + 2.0).round() as i32,
                    nav_cy,
                    rp_label,
                    rp_font,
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
        let bw = self.width;
        let bh = self.height;
        let r = self.layout.px(9.0).clamp(6.0, 9.0);
        fill_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            x as f32,
            y as f32,
            w as f32,
            h as f32,
            r,
            [30, 35, 44, 208],
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            x as f32,
            y as f32,
            w as f32,
            h as f32,
            r,
            1.2,
            [255, 255, 255, 58],
        );
        self.font.draw_center_xy(
            &mut self.rgba,
            bw,
            bh,
            x as f32 + w as f32 * 0.5,
            y as f32 + h as f32 * 0.5,
            label,
            self.layout.font_px(14),
            FontWeight::Bold,
            [222, 230, 240, 240],
        );
    }

    fn ensure_hero_backdrop_cache(&mut self, pid_key: &str) {
        let hw = self.width;
        let hh = self.layout.hero_h;
        let expected_len = (hw * hh * 4) as usize;
        if self.hero_cache_key == pid_key && self.hero_cache.len() == expected_len {
            return;
        }
        // Reuse hero_cache allocation in-place (0 multi-MB heap alloc per card change!)
        self.hero_cache.resize(expected_len, 0);
        self.hero_cache.copy_from_slice(&self.bg_cache[..expected_len]);
        let buf = &mut self.hero_cache;
        if let Some(art) = self.art.get(&format!("hero_{pid_key}")) {
            blit_cover_rect(buf, hw, hh, art);
        } else {
            draw_radial_glow(
                buf,
                hw,
                hh,
                hw as f32 * 0.74,
                hh as f32 * 0.36,
                (hw.max(hh) as f32 * 0.42).clamp(320.0, 760.0),
                [24, 132, 48, 72],
            );
        }

        // Cinematic left-to-right cubic-ease vignette scaled to live width
        let vig_w = ((hw as f32) * 0.65).round() as i32;
        for y in 0..hh as i32 {
            let row_off = (y as u32 * hw) as usize;
            for x in 0..vig_w.min(hw as i32) {
                let u = 1.0 - (x as f32 / vig_w.max(1) as f32);
                let ease = u * u * (3.0 - 2.0 * u);
                let a = (ease * 238.0).round() as u8;
                let idx = (row_off + x as usize) * 4;
                blend_pixel(&mut buf[idx..idx + 4], 14, 17, 22, a);
            }
        }
        // Smooth bottom-to-top merge into the main obsidian canvas
        let fade_start = ((hh as f32) * 0.47).round() as i32;
        let fade_span = (hh as i32 - fade_start).max(1) as f32;
        for y in fade_start..hh as i32 {
            let v = (y - fade_start) as f32 / fade_span;
            let ease = v * v;
            let a = (ease * 255.0).round() as u8;
            blend_rect(buf, hw, hh, 0, y, hw as i32, 1, [16, 19, 24, a]);
        }

        self.hero_cache_key.clear();
        self.hero_cache_key.push_str(pid_key);
    }

    fn render_hero_banner(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const MUTED: [u8; 4] = [194, 204, 216, 255];

        let l = self.layout;
        let bw = self.width;
        let bh = self.height;

        let sel = self.selected_game();
        let pid_key = sel
            .as_ref()
            .map(|g| g.product_id.as_str())
            .unwrap_or("_default");
        self.ensure_hero_backdrop_cache(pid_key);

        // Single fast memcpy for composited hero art + vignettes!
        let copy_bytes = (bw * l.hero_h * 4) as usize;
        self.rgba[..copy_bytes].copy_from_slice(&self.hero_cache);

        let Some(game) = sel else {
            self.font.draw(
                &mut self.rgba,
                bw,
                bh,
                l.margin_x,
                l.px(210.0).round() as i32,
                "Xbox Cloud Gaming",
                l.font_px(54),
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

        let badge_font = l.font_px(14);
        let badge_pad = l.px(14.0).round() as i32;
        let pill_w = self.font.measure(&badge_txt, badge_font, FontWeight::Bold) + badge_pad * 2;
        let pill_y = l.px(142.0).clamp(l.nav_h as f32 + 12.0, 148.0);
        let pill_h = l.px(30.0).clamp(24.0, 30.0);
        fill_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            l.margin_x as f32,
            pill_y,
            pill_w as f32,
            pill_h,
            pill_h * 0.5,
            badge_bg,
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            l.margin_x as f32,
            pill_y,
            pill_w as f32,
            pill_h,
            pill_h * 0.5,
            1.1,
            badge_border,
        );
        self.font.draw_vcenter(
            &mut self.rgba,
            bw,
            bh,
            l.margin_x + badge_pad,
            pill_y + pill_h * 0.5,
            &badge_txt,
            badge_font,
            FontWeight::Bold,
            WHITE,
        );

        let title_font = l.font_px(54);
        let title_y = (pill_y + pill_h + l.px(16.0)).round() as i32;
        let max_title_w = ((l.content_right - l.margin_x) as f32 * 0.62).clamp(320.0, 920.0) as i32;
        self.font.draw_ellipsized(
            &mut self.rgba,
            bw,
            bh,
            l.margin_x + 2,
            title_y + 2,
            max_title_w,
            &game.title,
            title_font,
            FontWeight::Bold,
            [0, 0, 0, 140],
        );
        self.font.draw_ellipsized(
            &mut self.rgba,
            bw,
            bh,
            l.margin_x,
            title_y,
            max_title_w,
            &game.title,
            title_font,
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
        let sub_font = l.font_px(19);
        let sub_y = title_y + l.px(66.0).round() as i32;
        let max_sub_w = ((l.content_right - l.margin_x) as f32 * 0.60).clamp(300.0, 880.0) as i32;
        self.font.draw_ellipsized(
            &mut self.rgba,
            bw,
            bh,
            l.margin_x,
            sub_y,
            max_sub_w,
            &subtitle,
            sub_font,
            FontWeight::SemiBold,
            MUTED,
        );

        if !game.description.is_empty() {
            let desc_y = sub_y + l.px(38.0).round() as i32;
            let desc_font = l.font_px(19);
            let line_h = (f32::from(desc_font) * 1.42).round() as i32;
            let avail_desc_h = l.home_view_top - desc_y - 10;
            let max_lines = (avail_desc_h / line_h.max(1)).clamp(0, 3) as usize;
            if max_lines > 0 {
                let max_desc_w = ((l.content_right - l.margin_x) as f32 * 0.54).clamp(280.0, 760.0) as i32;
                self.font.draw_wrapped(
                    &mut self.rgba,
                    bw,
                    bh,
                    l.margin_x,
                    desc_y,
                    max_desc_w,
                    max_lines,
                    &game.description,
                    desc_font,
                    FontWeight::Regular,
                    [178, 188, 200, 245],
                );
            }
        }
    }

    fn render_home_carousels(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];

        if self.rows.is_empty() {
            return;
        }
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let row_count = self.rows.len();
        let scroll_y = self.home_row_scroll_y;
        let step_x = (l.card_w as i32 + l.card_gap) as f32;
        let heading_font = l.font_px(25);
        let row_pad_top = l.px(12.0);

        // Render all rows intersecting the carousel viewport so vertical transitions glide smoothly!
        for r_idx in 0..row_count {
            let row_top = l.home_view_top as f32 + row_pad_top + (r_idx as f32) * l.home_row_stride - scroll_y;
            let row_bottom = row_top + l.home_row_stride;
            if row_bottom < l.home_view_top as f32 - 20.0 || row_top > l.home_view_bottom as f32 + 20.0 {
                continue;
            }

            let heading_y = row_top.round() as i32;
            let cards_y = heading_y + l.home_heading_gap;
            let sel_col = self.sel_col_per_row.get(r_idx).copied().unwrap_or(0);
            let col_scroll_px = self.home_col_scroll_x.get(r_idx).copied().unwrap_or(0.0);
            let has_gamepass_sub = self.catalog.has_gamepass_sub;

            self.font.draw_clipped(
                &mut self.rgba,
                bw,
                bh,
                l.margin_x,
                heading_y,
                &self.rows[r_idx].heading,
                heading_font,
                FontWeight::Bold,
                WHITE,
                l.home_view_top,
                l.home_view_bottom,
            );

            for (col, game) in self.rows[r_idx].games.iter().enumerate() {
                let cx = (l.margin_x as f32 + (col as f32) * step_x - col_scroll_px).round() as i32;
                if cx + (l.card_w as i32) < l.margin_x - 20 || cx > l.content_right + 12 {
                    continue;
                }
                let focused = self.focus == FocusArea::Content && r_idx == self.sel_row && col == sel_col;
                let hovered = self.hover_target == Some(HitTarget::HomeCard { row: r_idx, col });
                draw_game_card_into(
                    &mut self.rgba,
                    &mut self.font,
                    &self.art,
                    l,
                    bw,
                    bh,
                    has_gamepass_sub,
                    cx,
                    cards_y,
                    game,
                    focused,
                    hovered,
                    l.home_view_top,
                    bh as i32,
                );

                if cards_y < l.home_view_bottom && (cards_y + l.card_h as i32) > l.home_view_top {
                    self.hit_rects.push(HitRect {
                        x: cx,
                        y: (cards_y - 10).max(l.home_view_top),
                        w: l.card_w as i32,
                        h: (cards_y + l.card_h as i32).min(l.home_view_bottom) - (cards_y - 10).max(l.home_view_top),
                        target: HitTarget::HomeCard { row: r_idx, col },
                    });
                }
            }
        }

        // Smoothly gliding neon-green focus ring locked cleanly to the active card in content space!
        self.render_gliding_focus_ring(self.home_row_scroll_y, l.home_view_top, bh as i32);

        // Clean vertical row indicator dots on the right gutter (no `1 / 4` text!)
        if row_count > 1 {
            let active_h = l.px(26.0).clamp(18.0, 26.0);
            let dot_d = l.px(8.0).clamp(6.0, 8.0);
            let gap = l.px(14.0).clamp(10.0, 14.0);
            let total_h = active_h + (row_count as f32 - 1.0) * dot_d + (row_count as f32 - 1.0) * gap;
            let mut y = ((l.home_view_top + l.home_view_bottom) as f32 - total_h) * 0.5;
            for i in 0..row_count {
                if i == self.sel_row {
                    fill_rounded_rect_aa(
                        &mut self.rgba,
                        bw,
                        bh,
                        l.right_rail_x - dot_d * 0.5,
                        y,
                        dot_d,
                        active_h,
                        dot_d * 0.5,
                        [46, 213, 95, 255],
                    );
                    y += active_h + gap;
                } else {
                    fill_circle_aa(
                        &mut self.rgba,
                        bw,
                        bh,
                        l.right_rail_x,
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

        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let total_games = self.filtered_grid_indices.len();

        // Horizontally centered unified Search + Filter toolbar pair (scales cleanly on any width!)
        let active_filters = self.active_filter_count();
        let filter_label = if active_filters > 0 {
            format!("Filter  •  {active_filters}")
        } else {
            "Filter".into()
        };
        let bar_font = l.font_px(18);
        let fw = (self.font.measure(&filter_label, bar_font, FontWeight::SemiBold)
            + l.px(64.0).round() as i32)
            .max(l.px(130.0).round() as i32) as f32;
        let gap = l.px(14.0).clamp(8.0, 14.0);
        let max_bar_w = (l.content_right - l.margin_x).max(320) as f32;
        let sw = (l.px(656.0)).clamp(220.0, (max_bar_w - fw - gap).max(180.0));
        let total_bar_w = sw + gap + fw;
        let sh = l.search_h;
        let sr = sh * 0.5;
        let sx = (bw as f32 - total_bar_w) * 0.5;
        let fx = sx + sw + gap;
        let sy = l.search_y;
        let scy = sy + sh * 0.5;
        let search_focused = self.focus == FocusArea::SearchBar;
        let search_hovered = self.hover_target == Some(HitTarget::SearchBar);

        draw_soft_shadow_rounded_rect(
            &mut self.rgba,
            bw,
            bh,
            sx,
            sy + 4.0,
            sw,
            sh,
            sr,
            l.px(14.0).max(8.0),
            115,
        );
        if self.search_active {
            draw_glow_rounded_rect_clipped(
                &mut self.rgba,
                bw,
                bh,
                sx,
                sy,
                sw,
                sh,
                sr,
                l.px(12.0).max(8.0),
                [46, 213, 95, 72],
                0,
                bh as i32,
            );
        }
        fill_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            sx,
            sy,
            sw,
            sh,
            sr,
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
            bw,
            bh,
            sx,
            sy,
            sw,
            sh,
            sr,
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
            bw,
            bh,
            sx + l.px(26.0).clamp(20.0, 28.0),
            scy,
            if self.search_active { GREEN_BRIGHT } else { [168, 178, 192, 255] },
        );

        let placeholder = if is_your_games {
            format!("Search your {} playable games...", self.your_games_alpha.len())
        } else {
            format!("Search all {} cloud games...", self.all_games_alpha.len())
        };
        let text_x = sx.round() as i32 + l.px(52.0).round().clamp(40.0, 54.0) as i32;
        let show_hint = !self.search_active && search_focused && sw >= 420.0;
        let hint = "Press A / Enter to type";
        let hint_font = l.font_px(13);
        let hint_w = if show_hint {
            self.font.measure(hint, hint_font, FontWeight::SemiBold) + 20
        } else {
            0
        };
        let max_text_w = ((sx + sw) as i32 - text_x - 20 - if show_hint { hint_w + 12 } else { 0 }).max(80);
        let search_font = l.font_px(19);
        let query_font = l.font_px(20);
        if self.search_query.is_empty() {
            self.font.draw_ellipsized_vcenter(
                &mut self.rgba,
                bw,
                bh,
                text_x,
                scy,
                max_text_w,
                &placeholder,
                search_font,
                FontWeight::Regular,
                MUTED,
            );
        } else {
            self.font.draw_ellipsized_vcenter(
                &mut self.rgba,
                bw,
                bh,
                text_x,
                scy,
                max_text_w,
                &self.search_query,
                query_font,
                FontWeight::SemiBold,
                WHITE,
            );
        }
        if self.search_active {
            let qw = if self.search_query.is_empty() {
                0
            } else {
                (self.font.measure(&self.search_query, query_font, FontWeight::SemiBold) + 4).min(max_text_w)
            };
            let caret_h = l.px(24.0).clamp(16.0, 24.0);
            fill_rounded_rect_aa(
                &mut self.rgba,
                bw,
                bh,
                (text_x + qw) as f32,
                scy - caret_h * 0.5,
                2.5,
                caret_h,
                1.2,
                GREEN_BRIGHT,
            );
        } else if show_hint {
            let hx = (sx + sw - hint_w as f32 - 12.0).round();
            let hh = l.px(26.0).clamp(20.0, 26.0);
            fill_rounded_rect_aa(
                &mut self.rgba,
                bw,
                bh,
                hx,
                scy - hh * 0.5,
                hint_w as f32,
                hh,
                hh * 0.5,
                [42, 50, 64, 230],
            );
            self.font.draw_center_xy(
                &mut self.rgba,
                bw,
                bh,
                hx + hint_w as f32 * 0.5,
                scy,
                hint,
                hint_font,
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

        // Filter & Sort pill button right next to Search input
        let filter_focused = self.focus == FocusArea::FilterButton || self.filter_menu_open;
        let filter_hovered = self.hover_target == Some(HitTarget::FilterButton);
        draw_soft_shadow_rounded_rect(
            &mut self.rgba,
            bw,
            bh,
            fx,
            sy + 4.0,
            fw,
            sh,
            sr,
            l.px(14.0).max(8.0),
            115,
        );
        if active_filters > 0 || self.filter_menu_open {
            fill_pill_gradient_aa(
                &mut self.rgba,
                bw,
                bh,
                fx,
                sy,
                fw,
                sh,
                sr,
                [30, 168, 60, 245],
                [16, 122, 26, 245],
            );
        } else {
            fill_rounded_rect_aa(
                &mut self.rgba,
                bw,
                bh,
                fx,
                sy,
                fw,
                sh,
                sr,
                if filter_focused || filter_hovered {
                    [34, 41, 52, 244]
                } else {
                    [21, 25, 33, 224]
                },
            );
        }
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            fx,
            sy,
            fw,
            sh,
            sr,
            if filter_focused { 2.0 } else { 1.2 },
            if filter_focused {
                WHITE
            } else if active_filters > 0 {
                [134, 239, 172, 165]
            } else if filter_hovered {
                [255, 255, 255, 95]
            } else {
                [255, 255, 255, 38]
            },
        );
        draw_filter_icon_aa(&mut self.rgba, bw, bh, fx + l.px(26.0).clamp(20.0, 28.0), scy, WHITE);
        self.font.draw_vcenter(
            &mut self.rgba,
            bw,
            bh,
            (fx + l.px(44.0).clamp(34.0, 46.0)).round() as i32,
            scy,
            &filter_label,
            bar_font,
            FontWeight::SemiBold,
            WHITE,
        );
        self.hit_rects.push(HitRect {
            x: fx.floor() as i32,
            y: sy.floor() as i32,
            w: fw.ceil() as i32,
            h: sh.ceil() as i32,
            target: HitTarget::FilterButton,
        });

        // Draw vertical right-side rail (# A-Z for A->Z, Z-A # for Z->A, or active release year for date sort)
        match self.sort_order {
            GridSortOrder::AZ | GridSortOrder::ZA => {
                let mut present_letters = [false; 27];
                let active_letter = {
                    let base = self.grid_base();
                    for &gi in &self.filtered_grid_indices {
                        if let Some(g) = base.get(gi) {
                            present_letters[title_alpha_index(&g.title)] = true;
                        }
                    }
                    self.filtered_grid_indices
                        .get(self.grid_sel)
                        .or_else(|| self.filtered_grid_indices.first())
                        .and_then(|&gi| base.get(gi))
                        .map(|g| title_alpha_index(&g.title))
                };
                self.render_alpha_rail(
                    &present_letters,
                    active_letter,
                    self.sort_order == GridSortOrder::ZA,
                );
            }
            GridSortOrder::Newest | GridSortOrder::Oldest => {
                let year_buf: Option<[u8; 4]> = {
                    let base = self.grid_base();
                    self.filtered_grid_indices
                        .get(self.grid_sel)
                        .or_else(|| self.filtered_grid_indices.first())
                        .and_then(|&gi| base.get(gi))
                        .and_then(|g| g.release_date.as_deref())
                        .and_then(|d| d.as_bytes().get(..4))
                        .and_then(|b| <[u8; 4]>::try_from(b).ok())
                };
                if let Some(yb) = year_buf
                    && let Ok(year) = std::str::from_utf8(&yb)
                {
                    let pw = l.px(54.0).clamp(42.0, 56.0);
                    let ph = l.px(28.0).clamp(22.0, 30.0);
                    let px = (l.right_rail_x - pw * 0.5).min(bw as f32 - pw - 4.0);
                    let py = ((l.grid_top + l.grid_view_bottom) as f32 - ph) * 0.5;
                    fill_rounded_rect_aa(&mut self.rgba, bw, bh, px, py, pw, ph, ph * 0.5, [46, 213, 95, 240]);
                    self.font.draw_center_xy(
                        &mut self.rgba,
                        bw,
                        bh,
                        px + pw * 0.5,
                        py + ph * 0.5,
                        year,
                        l.font_px(14),
                        FontWeight::Bold,
                        [12, 16, 20, 255],
                    );
                }
            }
        }

        if total_games == 0 {
            let empty_msg = if !self.search_query.is_empty() {
                "No matching games found."
            } else if is_your_games {
                "No directly playable cloud games on this account yet."
            } else {
                "No cloud games available."
            };
            self.font.draw_center_xy(
                &mut self.rgba,
                bw,
                bh,
                bw as f32 * 0.5,
                (l.grid_top as f32 + (l.grid_view_bottom - l.grid_top) as f32 * 0.32).round(),
                empty_msg,
                l.font_px(22),
                FontWeight::Regular,
                MUTED,
            );
            return;
        }

        let cols = l.grid_cols.max(1);
        let step_x = l.card_w as i32 + l.card_gap;
        let scroll_y = self.grid_scroll_y;
        let clip_top = l.grid_top - l.px(14.0).round() as i32;
        let total_rows = total_games.div_ceil(cols);
        let has_gamepass_sub = self.catalog.has_gamepass_sub;

        let first_vis_row = ((scroll_y - l.grid_row_stride) / l.grid_row_stride.max(1.0))
            .floor()
            .max(0.0) as usize;
        let last_vis_row = (((scroll_y + (bh as i32 - l.grid_top) as f32)
            / l.grid_row_stride.max(1.0))
        .ceil() as usize
            + 1)
            .min(total_rows);

        let base: &[CloudGame] = match self.tab {
            CloudTab::YourGames => &self.your_games_alpha,
            CloudTab::AllGames | CloudTab::Home => &self.all_games_alpha,
        };
        for r in first_vis_row..last_vis_row {
            let cy = (l.grid_top as f32 + (r as f32) * l.grid_row_stride - scroll_y).round() as i32;
            if (cy + l.card_h as i32) < clip_top || cy > bh as i32 {
                continue;
            }
            for c in 0..cols {
                let idx = r * cols + c;
                let Some(&gi) = self.filtered_grid_indices.get(idx) else {
                    break;
                };
                let Some(game) = base.get(gi) else {
                    continue;
                };
                let cx = l.margin_x + (c as i32) * step_x;
                let focused = self.focus == FocusArea::Content && idx == self.grid_sel;
                let hovered = self.hover_target == Some(HitTarget::GridCard { index: idx });
                draw_game_card_into(
                    &mut self.rgba,
                    &mut self.font,
                    &self.art,
                    l,
                    bw,
                    bh,
                    has_gamepass_sub,
                    cx,
                    cy,
                    game,
                    focused,
                    hovered,
                    clip_top,
                    bh as i32,
                );

                if cy < l.grid_view_bottom && (cy + l.card_h as i32) > clip_top {
                    self.hit_rects.push(HitRect {
                        x: cx,
                        y: (cy - 10).max(clip_top),
                        w: l.card_w as i32,
                        h: (cy + l.card_h as i32).min(l.grid_view_bottom) - (cy - 10).max(clip_top),
                        target: HitTarget::GridCard { index: idx },
                    });
                }
            }
        }

        // Smoothly gliding neon-green focus ring locked cleanly to the active grid card!
        self.render_gliding_focus_ring(self.grid_scroll_y, clip_top, bh as i32);
    }

    /// Draws the smoothly gliding neon-green + white focus frame locked to content-space scroll.
    fn render_gliding_focus_ring(&mut self, scroll_y: f32, clip_y0: i32, clip_y1: i32) {
        if !self.focus_ring_initialized || self.focus_ring_alpha <= 0.02 || self.focus_ring_w <= 1.0 {
            return;
        }
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let alpha = self.focus_ring_alpha.clamp(0.0, 1.0);
        let x = self.focus_ring_x;
        let y = self.focus_ring_y - scroll_y;
        let w = self.focus_ring_w;
        let h = self.focus_ring_h;
        let radius = l.px(14.0).clamp(10.0, 14.0);

        let glow_a = (88.0 * alpha).round() as u8;
        let green_a = (255.0 * alpha).round() as u8;
        let white_a = (245.0 * alpha).round() as u8;

        draw_glow_rounded_rect_clipped(
            &mut self.rgba,
            bw,
            bh,
            x,
            y,
            w,
            h,
            radius,
            l.px(15.0).max(10.0),
            [46, 232, 98, glow_a],
            clip_y0,
            clip_y1,
        );
        stroke_rounded_rect_aa_clipped(
            &mut self.rgba,
            bw,
            bh,
            x - 3.0,
            y - 3.0,
            w + 6.0,
            h + 6.0,
            radius + 3.0,
            3.2,
            [58, 255, 112, green_a],
            clip_y0,
            clip_y1,
        );
        stroke_rounded_rect_aa_clipped(
            &mut self.rgba,
            bw,
            bh,
            x - 0.5,
            y - 0.5,
            w + 1.0,
            h + 1.0,
            radius + 0.5,
            1.8,
            [255, 255, 255, white_a],
            clip_y0,
            clip_y1,
        );
    }

    /// Renders the vertical `# A..Z` (or `Z..A #`) index rail on the right edge of Your Games & All Games.
    fn render_alpha_rail(&mut self, present: &[bool; 27], active: Option<usize>, reversed: bool) {
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let rail_top = l.grid_top as f32 + 4.0;
        let rail_bottom = (l.grid_view_bottom as f32 - 14.0).max(rail_top + 260.0);
        let step = (rail_bottom - rail_top) / 26.0;
        let active_r = (step * 0.44).clamp(8.5, 12.5);
        let hover_r = (step * 0.40).clamp(8.0, 11.5);
        let font_active = ((step * 0.52).round() as u16).clamp(10, 14);
        let font_idle = ((step * 0.48).round() as u16).clamp(10, 13);

        for slot in 0..27 {
            let idx = if reversed { 26 - slot } else { slot };
            let lbl = ALPHA_LABELS[idx];
            let cy = rail_top + (slot as f32) * step;
            let is_active = active == Some(idx);
            let is_hovered = self.hover_target == Some(HitTarget::AlphaLetter(idx));
            let has_games = present[idx];

            if is_active {
                fill_circle_aa(&mut self.rgba, bw, bh, l.right_rail_x, cy, active_r, [46, 213, 95, 255]);
                self.font.draw_center_xy(
                    &mut self.rgba,
                    bw,
                    bh,
                    l.right_rail_x,
                    cy,
                    lbl,
                    font_active,
                    FontWeight::Bold,
                    [12, 16, 20, 255],
                );
            } else {
                if is_hovered && has_games {
                    fill_circle_aa(&mut self.rgba, bw, bh, l.right_rail_x, cy, hover_r, [255, 255, 255, 34]);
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
                    bw,
                    bh,
                    l.right_rail_x,
                    cy,
                    lbl,
                    font_idle,
                    if has_games { FontWeight::SemiBold } else { FontWeight::Regular },
                    col,
                );
            }

            if has_games {
                self.hit_rects.push(HitRect {
                    x: (l.right_rail_x - 18.0) as i32,
                    y: (cy - step * 0.5).floor() as i32,
                    w: 36,
                    h: step.ceil().max(12.0) as i32,
                    target: HitTarget::AlphaLetter(idx),
                });
            }
        }
    }

    /// Renders the modern frosted-glass Sort & Filter popover overlay (mouse + controller, fluid!).
    fn render_filter_popover(&mut self) {
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        const MUTED: [u8; 4] = [148, 158, 174, 255];

        let l = self.layout;
        let bw = self.width;
        let bh = self.height;

        // Subtle dark backdrop scrim (clicking outside closes the popover)
        blend_rect(&mut self.rgba, bw, bh, 0, 0, bw as i32, bh as i32, [6, 8, 12, 148]);
        self.hit_rects.clear();
        self.hit_rects.push(HitRect {
            x: 0,
            y: 0,
            w: bw as i32,
            h: bh as i32,
            target: HitTarget::FilterBackdrop,
        });

        let cats = self.available_categories();
        let panel_w = l.px(940.0).clamp(520.0, (bw as f32 - 48.0).max(360.0));
        let panel_h = l.px(540.0).clamp(390.0, (bh as f32 - 80.0).max(320.0));
        let px = (bw as f32 - panel_w) * 0.5;
        let py = ((bh as f32 - panel_h) * 0.44).max(l.nav_h as f32 * 0.65);
        let pr = l.px(24.0).clamp(16.0, 24.0);

        draw_soft_shadow_rounded_rect(&mut self.rgba, bw, bh, px, py + 10.0, panel_w, panel_h, pr, l.px(26.0).max(16.0), 210);
        fill_rounded_rect_aa(&mut self.rgba, bw, bh, px, py, panel_w, panel_h, pr, [20, 24, 32, 248]);
        stroke_rounded_rect_aa(&mut self.rgba, bw, bh, px, py, panel_w, panel_h, pr, 1.4, [255, 255, 255, 44]);

        let pad = l.px(36.0).clamp(20.0, 36.0);
        let inner_x = px + pad;
        let inner_max_x = px + panel_w - pad;

        // Popover header
        self.font.draw_vcenter(
            &mut self.rgba,
            bw,
            bh,
            inner_x as i32,
            py + l.px(36.0).clamp(26.0, 38.0),
            "Sort & Filter",
            l.font_px(24),
            FontWeight::Bold,
            WHITE,
        );
        fill_rect(
            &mut self.rgba,
            bw,
            bh,
            inner_x as i32,
            (py + l.px(64.0).clamp(48.0, 66.0)) as i32,
            (panel_w - pad * 2.0) as i32,
            1,
            [255, 255, 255, 20],
        );

        let focus_pos = match self.focus {
            FocusArea::FilterMenu { section, item } => Some((section, item)),
            _ => None,
        };

        let sec_font = l.font_px(13);
        let chip_font = l.font_px(16);
        let cat_font = l.font_px(15);
        let chip_h = l.px(38.0).clamp(30.0, 38.0);
        let cat_h = l.px(36.0).clamp(28.0, 36.0);
        let chip_gap = l.px(10.0).clamp(7.0, 12.0);
        let row_advance = chip_h + l.px(10.0).clamp(6.0, 10.0);
        let sec_label_gap = l.px(32.0).clamp(24.0, 34.0);
        let sec_gap = l.px(52.0).clamp(36.0, 56.0);
        let foot_h = l.px(42.0).clamp(34.0, 42.0);
        let foot_y = py + panel_h - foot_h - l.px(24.0).clamp(16.0, 26.0);

        // --- Section 0: SORT BY ---
        let mut cy = py + l.px(90.0).clamp(68.0, 94.0);
        self.font.draw_vcenter(&mut self.rgba, bw, bh, inner_x as i32, cy, "SORT BY", sec_font, FontWeight::Bold, MUTED);
        cy += sec_label_gap;
        let mut cx = inner_x;
        for (i, &ord) in GridSortOrder::ALL.iter().enumerate() {
            let lbl = ord.label();
            let cw = (self.font.measure(lbl, chip_font, FontWeight::SemiBold) + l.px(32.0).round() as i32) as f32;
            if cx + cw > inner_max_x && cx > inner_x {
                cx = inner_x;
                cy += row_advance;
            }
            let selected = self.sort_order == ord;
            let focused = focus_pos == Some((0, i));
            let hovered = self.hover_target == Some(HitTarget::FilterSort(ord));
            self.draw_filter_chip(cx, cy - chip_h * 0.5, cw, chip_h, lbl, selected, focused, hovered);
            self.hit_rects.push(HitRect {
                x: cx.floor() as i32,
                y: (cy - chip_h * 0.5).floor() as i32,
                w: cw.ceil() as i32,
                h: chip_h.ceil() as i32,
                target: HitTarget::FilterSort(ord),
            });
            cx += cw + chip_gap;
        }

        // --- Section 1: ACCESS / AVAILABILITY ---
        cy += sec_gap;
        self.font.draw_vcenter(&mut self.rgba, bw, bh, inner_x as i32, cy, "ACCESS", sec_font, FontWeight::Bold, MUTED);
        cy += sec_label_gap;
        cx = inner_x;
        for (i, &acc) in GridAccessFilter::ALL.iter().enumerate() {
            let lbl = acc.label();
            let cw = (self.font.measure(lbl, chip_font, FontWeight::SemiBold) + l.px(34.0).round() as i32)
                .max(l.px(92.0).round() as i32) as f32;
            if cx + cw > inner_max_x && cx > inner_x {
                cx = inner_x;
                cy += row_advance;
            }
            let selected = self.access_filter == acc;
            let focused = focus_pos == Some((1, i));
            let hovered = self.hover_target == Some(HitTarget::FilterAccess(acc));
            self.draw_filter_chip(cx, cy - chip_h * 0.5, cw, chip_h, lbl, selected, focused, hovered);
            self.hit_rects.push(HitRect {
                x: cx.floor() as i32,
                y: (cy - chip_h * 0.5).floor() as i32,
                w: cw.ceil() as i32,
                h: chip_h.ceil() as i32,
                target: HitTarget::FilterAccess(acc),
            });
            cx += cw + chip_gap;
        }

        // --- Section 2: CATEGORY (Microsoft Store Genres, auto-wrapping cleanly!) ---
        cy += sec_gap;
        self.font.draw_vcenter(&mut self.rgba, bw, bh, inner_x as i32, cy, "CATEGORY", sec_font, FontWeight::Bold, MUTED);
        cy += sec_label_gap;
        cx = inner_x;
        let all_cat_items: Vec<(usize, String)> = std::iter::once((0usize, "All Categories".to_string()))
            .chain(cats.iter().enumerate().map(|(i, c)| (i + 1, c.clone())))
            .collect();
        let cat_row_advance = cat_h + l.px(9.0).clamp(6.0, 10.0);
        for (idx, lbl) in &all_cat_items {
            let cw = (self.font.measure(lbl, cat_font, FontWeight::SemiBold) + l.px(28.0).round() as i32) as f32;
            if cx + cw > inner_max_x && cx > inner_x {
                cx = inner_x;
                cy += cat_row_advance;
            }
            if cy + cat_h * 0.5 > foot_y - 22.0 {
                break;
            }
            let selected = if *idx == 0 {
                self.category_filter.is_none()
            } else {
                self.category_filter.as_deref() == Some(lbl.as_str())
            };
            let focused = focus_pos == Some((2, *idx));
            let hovered = self.hover_target == Some(HitTarget::FilterCategory(*idx));
            self.draw_filter_chip(cx, cy - cat_h * 0.5, cw, cat_h, lbl, selected, focused, hovered);
            self.hit_rects.push(HitRect {
                x: cx.floor() as i32,
                y: (cy - cat_h * 0.5).floor() as i32,
                w: cw.ceil() as i32,
                h: cat_h.ceil() as i32,
                target: HitTarget::FilterCategory(*idx),
            });
            cx += cw + chip_gap;
        }

        // --- Section 3: Footer buttons (Reset Filters + Done) ---
        fill_rect(
            &mut self.rgba,
            bw,
            bh,
            inner_x as i32,
            (foot_y - 14.0) as i32,
            (panel_w - pad * 2.0) as i32,
            1,
            [255, 255, 255, 20],
        );

        let reset_w = l.px(164.0).clamp(126.0, 166.0);
        let done_w = l.px(132.0).clamp(100.0, 136.0);
        let btn_r = foot_h * 0.5;
        let done_x = inner_max_x - done_w;
        let reset_x = done_x - reset_w - l.px(14.0).clamp(8.0, 14.0);
        let reset_focused = focus_pos == Some((3, 0));
        let reset_hovered = self.hover_target == Some(HitTarget::FilterReset);
        let done_focused = focus_pos == Some((3, 1));
        let done_hovered = self.hover_target == Some(HitTarget::FilterDone);

        // Reset button
        fill_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            reset_x,
            foot_y,
            reset_w,
            foot_h,
            btn_r,
            if reset_focused || reset_hovered { [46, 54, 68, 245] } else { [32, 38, 48, 235] },
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            reset_x,
            foot_y,
            reset_w,
            foot_h,
            btn_r,
            if reset_focused { 2.0 } else { 1.2 },
            if reset_focused { WHITE } else { [255, 255, 255, 48] },
        );
        self.font.draw_center_xy(
            &mut self.rgba,
            bw,
            bh,
            reset_x + reset_w * 0.5,
            foot_y + foot_h * 0.5,
            "Reset Filters",
            l.font_px(16),
            FontWeight::SemiBold,
            [225, 232, 242, 255],
        );
        self.hit_rects.push(HitRect {
            x: reset_x.floor() as i32,
            y: foot_y.floor() as i32,
            w: reset_w.ceil() as i32,
            h: foot_h.ceil() as i32,
            target: HitTarget::FilterReset,
        });

        // Done button
        fill_pill_gradient_aa(
            &mut self.rgba,
            bw,
            bh,
            done_x,
            foot_y,
            done_w,
            foot_h,
            btn_r,
            if done_focused || done_hovered { [40, 192, 74, 255] } else { [24, 154, 46, 255] },
            if done_focused || done_hovered { [20, 146, 40, 255] } else { [16, 118, 24, 255] },
        );
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            done_x,
            foot_y,
            done_w,
            foot_h,
            btn_r,
            if done_focused { 2.0 } else { 1.2 },
            if done_focused { WHITE } else { [134, 239, 172, 130] },
        );
        self.font.draw_center_xy(
            &mut self.rgba,
            bw,
            bh,
            done_x + done_w * 0.5,
            foot_y + foot_h * 0.5,
            "Done",
            l.font_px(17),
            FontWeight::Bold,
            WHITE,
        );
        self.hit_rects.push(HitRect {
            x: done_x.floor() as i32,
            y: foot_y.floor() as i32,
            w: done_w.ceil() as i32,
            h: foot_h.ceil() as i32,
            target: HitTarget::FilterDone,
        });

        // Hint text on bottom-left of popover if room permits
        let hint_txt = "D-Pad to choose  •  A to apply  •  B / Esc to close";
        let hint_max_w = (reset_x - inner_x - 16.0) as i32;
        if hint_max_w >= 140 {
            self.font.draw_ellipsized_vcenter(
                &mut self.rgba,
                bw,
                bh,
                inner_x as i32,
                foot_y + foot_h * 0.5,
                hint_max_w,
                hint_txt,
                l.font_px(14),
                FontWeight::Regular,
                MUTED,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_filter_chip(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        label: &str,
        selected: bool,
        focused: bool,
        hovered: bool,
    ) {
        let bw = self.width;
        let bh = self.height;
        let r = h * 0.5;
        if selected {
            fill_pill_gradient_aa(
                &mut self.rgba,
                bw,
                bh,
                x,
                y,
                w,
                h,
                r,
                [32, 174, 64, 255],
                [16, 124, 26, 255],
            );
        } else {
            fill_rounded_rect_aa(
                &mut self.rgba,
                bw,
                bh,
                x,
                y,
                w,
                h,
                r,
                if focused || hovered { [44, 52, 66, 242] } else { [30, 36, 46, 232] },
            );
        }
        stroke_rounded_rect_aa(
            &mut self.rgba,
            bw,
            bh,
            x,
            y,
            w,
            h,
            r,
            if focused { 2.0 } else { 1.1 },
            if focused {
                [255, 255, 255, 245]
            } else if selected {
                [134, 239, 172, 155]
            } else if hovered {
                [255, 255, 255, 95]
            } else {
                [255, 255, 255, 34]
            },
        );
        self.font.draw_center_xy(
            &mut self.rgba,
            bw,
            bh,
            x + w * 0.5,
            y + h * 0.5,
            label,
            self.layout.font_px(15),
            if selected || focused { FontWeight::Bold } else { FontWeight::SemiBold },
            if selected || focused || hovered { [255, 255, 255, 255] } else { [196, 206, 220, 255] },
        );
    }

    /// Smooth full-black-to-transparent bottom gradient scrim behind the action prompts and keybinds.
    fn render_bottom_gradient_scrim(&mut self) {
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let grad_top = ((l.toolbar_y as f32) - l.px(96.0)).round().max(0.0) as i32;
        let span = (bh as i32 - grad_top).max(1) as f32;
        for y in grad_top..bh as i32 {
            let t = ((y - grad_top) as f32 / span).clamp(0.0, 1.0);
            // Smooth ease from 0% alpha (transparent) to 100% solid black at the bottom edge
            let ease = t * t * (1.85 - 0.85 * t);
            let a = (ease * 255.0).round().clamp(0.0, 255.0) as u8;
            if a > 0 {
                blend_rect(&mut self.rgba, bw, bh, 0, y, bw as i32, 1, [0, 0, 0, a]);
            }
        }
    }

    /// Native controller-aware bottom action prompts (clean, background-free over the bottom gradient).
    fn render_bottom_action_toolbar(&mut self) {
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;

        let on_search = self.focus == FocusArea::SearchBar;
        let on_filter = self.focus == FocusArea::FilterButton;
        let sel = self.selected_game();
        let can_play = on_search
            || on_filter
            || sel
                .as_ref()
                .is_some_and(|g| g.playable && !g.title_id.is_empty());
        let is_unclaimed_f2p = !on_search
            && !on_filter
            && sel
                .as_ref()
                .is_some_and(|g| !g.playable && g.is_free_to_play);

        let play_label = if on_filter {
            "Open Filter"
        } else if on_search {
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

        let bar_y = l.toolbar_y;
        let btn_h = l.toolbar_h;
        let btn_cy = bar_y as f32 + btn_h as f32 * 0.5;
        let right_edge = l.content_right;
        let btn_font = l.font_px(18);
        let face_r = l.px(13.0).clamp(10.0, 13.0);
        let face_x_off = face_r + 2.0;
        let text_x_off = (face_r * 2.0 + l.px(12.0).clamp(8.0, 12.0)).round() as i32;
        let item_gap = l.px(32.0).round().clamp(18.0, 34.0) as i32;

        let play_tw = self.font.measure(play_label, btn_font, FontWeight::SemiBold);
        let play_w = text_x_off + play_tw;
        let back_w = back_label.map(|lbl| text_x_off + self.font.measure(lbl, btn_font, FontWeight::SemiBold));

        let mut cursor_right = right_edge;

        // Secondary action: (B) / (○) Back to Home / Back to Boot Menu (no pill background)
        if let (Some(blabel), Some(back_btn_w)) = (back_label, back_w) {
            let bx = cursor_right - back_btn_w;
            let hovered = self.hover_target == Some(HitTarget::ActionBack);
            self.draw_controller_face_button(bx as f32 + face_x_off, btn_cy, false);
            self.font.draw_vcenter(
                &mut self.rgba,
                bw,
                bh,
                bx + text_x_off,
                btn_cy,
                blabel,
                btn_font,
                if hovered { FontWeight::Bold } else { FontWeight::SemiBold },
                if hovered { [255, 255, 255, 255] } else { [224, 232, 242, 240] },
            );
            self.hit_rects.push(HitRect {
                x: bx - 6,
                y: bar_y,
                w: back_btn_w + 12,
                h: btn_h,
                target: HitTarget::ActionBack,
            });
            cursor_right = bx - item_gap;
        }

        // Primary action: (A) / (✕) Play (no pill background)
        let px = cursor_right - play_w;
        let play_hovered = self.hover_target == Some(HitTarget::ActionPlay);
        self.draw_controller_face_button(px as f32 + face_x_off, btn_cy, true);
        self.font.draw_vcenter(
            &mut self.rgba,
            bw,
            bh,
            px + text_x_off,
            btn_cy,
            play_label,
            btn_font,
            if can_play || play_hovered { FontWeight::Bold } else { FontWeight::SemiBold },
            if can_play && play_hovered {
                [62, 255, 114, 255]
            } else if can_play {
                [255, 255, 255, 255]
            } else {
                [172, 182, 196, 230]
            },
        );
        self.hit_rects.push(HitRect {
            x: px - 6,
            y: bar_y,
            w: play_w + 12,
            h: btn_h,
            target: HitTarget::ActionPlay,
        });
    }

    fn draw_controller_face_button(&mut self, cxf: f32, cyf: f32, is_confirm: bool) {
        let bw = self.width;
        let bh = self.height;
        let r = self.layout.px(13.0).clamp(10.0, 13.0);
        let lbl_font = self.layout.font_px(14);
        match self.controller {
            ControllerFamily::Xbox => {
                let (bg, lbl) = if is_confirm {
                    ([38, 196, 78, 255], "A")
                } else {
                    ([224, 62, 62, 255], "B")
                };
                fill_circle_aa(&mut self.rgba, bw, bh, cxf, cyf, r, bg);
                stroke_circle_aa(&mut self.rgba, bw, bh, cxf, cyf, r, 1.1, [255, 255, 255, 110]);
                self.font.draw_center_xy(
                    &mut self.rgba,
                    bw,
                    bh,
                    cxf,
                    cyf,
                    lbl,
                    lbl_font,
                    FontWeight::Bold,
                    [255, 255, 255, 255],
                );
            }
            ControllerFamily::PlayStation => {
                fill_circle_aa(&mut self.rgba, bw, bh, cxf, cyf, r, [26, 30, 38, 245]);
                stroke_circle_aa(&mut self.rgba, bw, bh, cxf, cyf, r, 1.2, [255, 255, 255, 72]);
                let arm = r * 0.38;
                if is_confirm {
                    let col = [110, 178, 255, 255];
                    draw_aa_line(&mut self.rgba, bw, bh, cxf - arm, cyf - arm, cxf + arm, cyf + arm, 2.0, col);
                    draw_aa_line(&mut self.rgba, bw, bh, cxf + arm, cyf - arm, cxf - arm, cyf + arm, 2.0, col);
                } else {
                    stroke_circle_aa(&mut self.rgba, bw, bh, cxf, cyf, r * 0.46, 2.0, [255, 108, 108, 255]);
                }
            }
            ControllerFamily::Nintendo => {
                let lbl = if is_confirm { "A" } else { "B" };
                fill_circle_aa(&mut self.rgba, bw, bh, cxf, cyf, r, [238, 242, 248, 240]);
                self.font.draw_center_xy(
                    &mut self.rgba,
                    bw,
                    bh,
                    cxf,
                    cyf,
                    lbl,
                    lbl_font,
                    FontWeight::Bold,
                    [18, 22, 28, 255],
                );
            }
        }
    }

    fn render_footer_bar(&mut self) {
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let fy = bh as i32 - l.footer_h;
        let fcy = fy as f32 + l.footer_h as f32 * 0.5;

        let mut items: Vec<(&str, &str)> = vec![
            ("D-Pad", "Navigate"),
            (self.controller.search_label(), "Search"),
        ];
        if self.has_xbox {
            items.push((self.controller.remote_label(), "Remote Play"));
        }
        items.push(("F11", "Fullscreen"));
        items.push((if cfg!(target_os = "macos") { "Cmd+Q" } else { "Ctrl+Q" }, "Quit"));

        let mut cx = l.margin_x;
        let max_x = bw as i32 - l.margin_x;
        let key_font = l.font_px(14);
        let desc_font = l.font_px(14);
        let gap_inner = l.px(8.0).round().clamp(5.0, 9.0) as i32;
        let gap_outer = l.px(28.0).round().clamp(16.0, 30.0) as i32;
        for (key, desc) in items {
            let kw = self.font.measure(key, key_font, FontWeight::Bold);
            let dw = self.font.measure(desc, desc_font, FontWeight::Regular);
            if cx + kw + gap_inner + dw > max_x {
                break;
            }
            self.font.draw_vcenter(
                &mut self.rgba,
                bw,
                bh,
                cx,
                fcy,
                key,
                key_font,
                FontWeight::Bold,
                [230, 236, 244, 235],
            );
            cx += kw + gap_inner;
            self.font.draw_vcenter(
                &mut self.rgba,
                bw,
                bh,
                cx,
                fcy,
                desc,
                desc_font,
                FontWeight::Regular,
                [146, 156, 170, 225],
            );
            cx += dw + gap_outer;
        }
    }

    fn render_toast(&mut self) {
        let Some((ref msg, _)) = self.toast_msg else {
            return;
        };
        let l = self.layout;
        let bw = self.width;
        let bh = self.height;
        let msg = msg.clone();
        let toast_font = l.font_px(18);
        let tw = (self.font.measure(&msg, toast_font, FontWeight::SemiBold) + 56).min(bw as i32 - l.margin_x * 2);
        let tx = (bw as i32 - tw) / 2;
        let th = l.px(48.0).clamp(36.0, 48.0);
        let ty = (l.toolbar_y as f32 - th - l.px(18.0).clamp(10.0, 18.0)).max(l.nav_h as f32);
        draw_soft_shadow_rounded_rect(&mut self.rgba, bw, bh, tx as f32, ty + 5.0, tw as f32, th, th * 0.5, l.px(16.0).max(10.0), 165);
        fill_rounded_rect_aa(&mut self.rgba, bw, bh, tx as f32, ty, tw as f32, th, th * 0.5, [22, 27, 36, 246]);
        stroke_rounded_rect_aa(&mut self.rgba, bw, bh, tx as f32, ty, tw as f32, th, th * 0.5, 1.5, [46, 213, 95, 210]);
        self.font.draw_ellipsized_vcenter(
            &mut self.rgba,
            bw,
            bh,
            tx + 28,
            ty + th * 0.5,
            (tw - 56).max(60),
            &msg,
            toast_font,
            FontWeight::SemiBold,
            [245, 248, 252, 255],
        );
    }
}

// ============================================================================
// Analytical Signed Distance Field (SDF) Vector-AA Software Primitives
// ============================================================================

#[inline]
#[allow(clippy::too_many_arguments)]
fn draw_game_card_into(
    rgba: &mut [u8],
    font: &mut UiFont,
    art_mgr: &ArtManager,
    l: UiLayout,
    bw: u32,
    bh: u32,
    has_gamepass_sub: bool,
    x: i32,
    y: i32,
    game: &CloudGame,
    focused: bool,
    hovered: bool,
    clip_y0: i32,
    clip_y1: i32,
) {
    const WHITE: [u8; 4] = [255, 255, 255, 255];

    let lift = if focused {
        l.px(10.0).round().max(6.0) as i32
    } else if hovered {
        l.px(4.0).round().max(3.0) as i32
    } else {
        0
    };
    let cy = y - lift;
    let w = l.card_w as i32;
    let h = l.card_h as i32;
    let radius = l.px(14.0).clamp(10.0, 14.0);

    // Soft Gaussian drop shadow (clipped cleanly to viewport)
    draw_soft_shadow_rounded_rect_clipped(
        rgba,
        bw,
        bh,
        x as f32,
        (cy + if focused { l.px(13.0).round() as i32 } else { l.px(7.0).round() as i32 }) as f32,
        w as f32,
        h as f32,
        radius,
        if focused { l.px(20.0).max(12.0) } else { l.px(13.0).max(8.0) },
        if focused { 165 } else { 112 },
        clip_y0,
        clip_y1,
    );

    // Cover art with true SDF sub-pixel AA corners & smooth bilinear scaling, clipped to viewport
    let key = format!("poster_{}", game.product_id);
    if let Some(art) = art_mgr.get(&key) {
        blit_rounded_aa_scaled_clipped(
            rgba,
            bw,
            bh,
            x,
            cy,
            w,
            h,
            art,
            radius,
            clip_y0,
            clip_y1,
        );
    } else {
        fill_pill_gradient_aa_clipped(
            rgba,
            bw,
            bh,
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
        let r_outer = (w as f32 * 0.115).clamp(18.0, 30.0);
        if ecy - r_outer >= clip_y0 as f32 && ecy + r_outer <= clip_y1 as f32 {
            fill_circle_aa(rgba, bw, bh, ecx, ecy, r_outer, [40, 48, 60, 255]);
            fill_circle_aa(rgba, bw, bh, ecx, ecy, r_outer * 0.63, [24, 112, 44, 185]);
        }
    }

    // Smooth bottom gradient scrim masked cleanly inside the AA rounded card shape
    let scrim_h = ((h as f32) * 0.28).round().clamp(58.0, 102.0) as i32;
    let scrim_top = cy + h - scrim_h;
    let half_w = w as f32 * 0.5;
    let half_h = h as f32 * 0.5;
    let cx_f = x as f32 + half_w;
    let cy_f = cy as f32 + half_h;
    let y_min = clip_y0.max(0);
    let y_max = clip_y1.min(bh as i32);
    for dy in 0..scrim_h {
        let py = scrim_top + dy;
        if py < y_min || py >= y_max {
            continue;
        }
        let t = dy as f32 / scrim_h.max(1) as f32;
        let base_a = t * t * 232.0;
        let row_off = (py as u32 * bw) as usize;
        let in_round_zone = py >= cy + h - (radius.ceil() as i32) - 2;
        for dx in 0..w {
            let px = x + dx;
            if px < 0 || px >= bw as i32 {
                continue;
            }
            let a = if in_round_zone {
                let d = sdf_rounded_rect(
                    px as f32 + 0.5,
                    py as f32 + 0.5,
                    cx_f,
                    cy_f,
                    half_w,
                    half_h,
                    radius,
                );
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                (base_a * cov).round() as u8
            } else {
                base_a.round() as u8
            };
            let idx = (row_off + px as usize) * 4;
            blend_pixel(&mut rgba[idx..idx + 4], 10, 12, 16, a);
        }
    }

    // Minimal frosted top-left corner badge (optically vertically centered!)
    let (badge, badge_bg): (String, [u8; 4]) = if game.is_free_to_play && game.playable {
        match game.max_session_minutes {
            Some(m) => (format!("FREE • {m}M"), [16, 134, 34, 225]),
            None => ("FREE".into(), [16, 134, 34, 225]),
        }
    } else if game.playable && has_gamepass_sub {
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
    let badge_font = l.font_px(12).clamp(10, 12);
    let b_pad = l.px(9.0).round().clamp(6.0, 9.0) as i32;
    let b_inset = l.px(12.0).round().clamp(8.0, 12.0) as i32;
    let badge_w =
        (font.measure(&badge, badge_font, FontWeight::Bold) + b_pad * 2).min(w - b_inset * 2);
    let bx = (x + b_inset) as f32;
    let by = (cy + b_inset) as f32;
    let badge_h = l.px(24.0).clamp(19.0, 24.0);
    if by + badge_h > clip_y0 as f32 && by < clip_y1 as f32 && badge_w > 16 {
        fill_rounded_rect_aa_clipped(
            rgba,
            bw,
            bh,
            bx,
            by,
            badge_w as f32,
            badge_h,
            badge_h * 0.5,
            badge_bg,
            clip_y0,
            clip_y1,
        );
        let cap = font.cap_height(badge_font, FontWeight::Bold);
        let b_base = (by + badge_h * 0.5 + cap * 0.5).round() as i32;
        font.draw_at_baseline_clipped(
            rgba,
            bw,
            bh,
            x + b_inset + b_pad,
            b_base,
            &badge,
            badge_font,
            FontWeight::Bold,
            WHITE,
            clip_y0,
            clip_y1,
        );
    }

    // Single clean title caption at bottom of card
    let title_font = ((f32::from(w as u16) / 260.0) * 18.0).round().clamp(13.0, 18.0) as u16;
    let title_pad = l.px(15.0).round().clamp(10.0, 16.0) as i32;
    let title_bottom = l.px(32.0).round().clamp(22.0, 34.0) as i32;
    font.draw_ellipsized_clipped(
        rgba,
        bw,
        bh,
        x + title_pad,
        cy + h - title_bottom,
        (w - title_pad * 2).max(40),
        &game.title,
        title_font,
        if focused {
            FontWeight::Bold
        } else {
            FontWeight::SemiBold
        },
        WHITE,
        clip_y0,
        clip_y1,
    );

    // Subtle glass border on all cards (the animated jumping neon focus frame renders on top!)
    stroke_rounded_rect_aa_clipped(
        rgba,
        bw,
        bh,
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

/// Crisp vector-AA 3-bar filter/sliders icon for the Filter pill button.
fn draw_filter_icon_aa(rgba: &mut [u8], bw: u32, bh: u32, cx: f32, cy: f32, color: [u8; 4]) {
    draw_aa_line(rgba, bw, bh, cx - 8.5, cy - 5.5, cx + 8.5, cy - 5.5, 2.0, color);
    draw_aa_line(rgba, bw, bh, cx - 5.5, cy, cx + 5.5, cy, 2.0, color);
    draw_aa_line(rgba, bw, bh, cx - 2.5, cy + 5.5, cx + 2.5, cy + 5.5, 2.0, color);
}

/// Fast bilinear sample of a `DecodedArt` image at 16.16 fixed-point coordinates `(fx, fy)`.
#[inline]
fn sample_bilinear_rgba(src: &DecodedArt, fx: u32, fy: u32) -> [u8; 4] {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let x0 = ((fx >> 16) as usize).min(sw - 1);
    let y0 = ((fy >> 16) as usize).min(sh - 1);
    let x1 = (x0 + 1).min(sw - 1);
    let y1 = (y0 + 1).min(sh - 1);
    let wx = (fx & 0xFFFF) >> 8; // 0..255
    let wy = (fy & 0xFFFF) >> 8; // 0..255
    let iwx = 256 - wx;
    let iwy = 256 - wy;

    let w00 = iwx * iwy;
    let w10 = wx * iwy;
    let w01 = iwx * wy;
    let w11 = wx * wy;

    let p00 = (y0 * sw + x0) * 4;
    let p10 = (y0 * sw + x1) * 4;
    let p01 = (y1 * sw + x0) * 4;
    let p11 = (y1 * sw + x1) * 4;
    let s = &src.rgba;

    let r = (u32::from(s[p00]) * w00
        + u32::from(s[p10]) * w10
        + u32::from(s[p01]) * w01
        + u32::from(s[p11]) * w11)
        >> 16;
    let g = (u32::from(s[p00 + 1]) * w00
        + u32::from(s[p10 + 1]) * w10
        + u32::from(s[p01 + 1]) * w01
        + u32::from(s[p11 + 1]) * w11)
        >> 16;
    let b = (u32::from(s[p00 + 2]) * w00
        + u32::from(s[p10 + 2]) * w10
        + u32::from(s[p01 + 2]) * w01
        + u32::from(s[p11 + 2]) * w11)
        >> 16;
    let a = (u32::from(s[p00 + 3]) * w00
        + u32::from(s[p10 + 3]) * w10
        + u32::from(s[p01 + 3]) * w01
        + u32::from(s[p11 + 3]) * w11)
        >> 16;
    [r as u8, g as u8, b as u8, a as u8]
}

/// Aspect-preserving `object-fit: cover` bilinear blit for full-bleed hero art at any window aspect.
fn blit_cover_rect(dst: &mut [u8], dst_w: u32, dst_h: u32, src: &DecodedArt) {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    if src.width == dst_w && src.height == dst_h {
        dst[..(dst_w * dst_h * 4) as usize].copy_from_slice(&src.rgba[..(dst_w * dst_h * 4) as usize]);
        return;
    }
    let src_aspect = src.width as f64 / src.height as f64;
    let dst_aspect = dst_w as f64 / dst_h as f64;
    let (crop_x, crop_y, crop_w, crop_h) = if src_aspect > dst_aspect {
        let cw = (src.height as f64 * dst_aspect).min(src.width as f64);
        ((src.width as f64 - cw) * 0.5, 0.0, cw, src.height as f64)
    } else {
        let ch = (src.width as f64 / dst_aspect).min(src.height as f64);
        (0.0, (src.height as f64 - ch) * 0.32, src.width as f64, ch)
    };
    let step_x = ((crop_w / dst_w as f64) * 65536.0) as u32;
    let step_y = ((crop_h / dst_h as f64) * 65536.0) as u32;
    let base_fx = (crop_x * 65536.0) as u32;
    let base_fy = (crop_y * 65536.0) as u32;

    for dy in 0..dst_h {
        let fy = base_fy + dy * step_y;
        let dst_row = (dy * dst_w) as usize;
        let mut fx = base_fx;
        for dx in 0..dst_w as usize {
            let px = sample_bilinear_rgba(src, fx, fy);
            let di = (dst_row + dx) * 4;
            dst[di..di + 4].copy_from_slice(&px);
            fx += step_x;
        }
    }
}

/// Fast bilinear-scaled + SDF sub-pixel AA rounded-rect blit (1:1 fast path when sizes match).
#[allow(clippy::too_many_arguments)]
fn blit_rounded_aa_scaled_clipped(
    dst: &mut [u8],
    bw: u32,
    bh: u32,
    x: i32,
    y: i32,
    dst_w: i32,
    dst_h: i32,
    src: &DecodedArt,
    r: f32,
    clip_y0: i32,
    clip_y1: i32,
) {
    if dst_w <= 0 || dst_h <= 0 || src.width == 0 || src.height == 0 {
        return;
    }
    let exact = dst_w as u32 == src.width && dst_h as u32 == src.height;
    let hw = dst_w as f32 * 0.5;
    let hh = dst_h as f32 * 0.5;
    let cx = x as f32 + hw;
    let cy = y as f32 + hh;
    let y_min = clip_y0.max(0);
    let y_max = clip_y1.min(bh as i32);
    let step_x = if exact {
        65536u32
    } else {
        (((src.width as f64) / (dst_w as f64)) * 65536.0) as u32
    };
    let step_y = if exact {
        65536u32
    } else {
        (((src.height as f64) / (dst_h as f64)) * 65536.0) as u32
    };

    for sy in 0..dst_h {
        let dy = y + sy;
        if dy < y_min || dy >= y_max {
            continue;
        }
        let dst_row = (dy as u32 * bw) as usize;
        let pyf = dy as f32 + 0.5;
        let in_mid_y = (sy as f32) >= r + 1.0 && (sy as f32) <= (dst_h as f32 - r - 1.0);
        let fy = (sy as u32) * step_y;
        let exact_src_row = if exact { (sy as u32 * src.width) as usize } else { 0 };
        let mut fx = 0u32;
        for sx in 0..dst_w {
            let dx = x + sx;
            if dx < 0 || dx >= bw as i32 {
                fx += step_x;
                continue;
            }
            let px_rgba = if exact {
                let si = (exact_src_row + sx as usize) * 4;
                [src.rgba[si], src.rgba[si + 1], src.rgba[si + 2], src.rgba[si + 3]]
            } else {
                sample_bilinear_rgba(src, fx, fy)
            };
            fx += step_x;
            let sa = px_rgba[3];
            if sa == 0 {
                continue;
            }
            let di = (dst_row + dx as usize) * 4;
            if in_mid_y && sa == 255 {
                dst[di..di + 4].copy_from_slice(&px_rgba);
                continue;
            }
            let d = sdf_rounded_rect(dx as f32 + 0.5, pyf, cx, cy, hw, hh, r);
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let a = (f32::from(sa) * cov).round() as u8;
            blend_pixel(&mut dst[di..di + 4], px_rgba[0], px_rgba[1], px_rgba[2], a);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responsive_ui_size_matches_steam_deck_1_to_1() {
        assert_eq!(compute_responsive_ui_size(1280, 800), (1280, 800));
    }

    #[test]
    fn responsive_ui_size_matches_macbook_16_10_aspect_without_black_bars() {
        let (w, h) = compute_responsive_ui_size(2880, 1800);
        assert_eq!((w, h), (1728, 1080));
        let (w14, h14) = compute_responsive_ui_size(3024, 1964);
        assert_eq!(h14, 1080);
        assert!((w14 as f64 / h14 as f64 - 3024.0 / 1964.0).abs() < 0.005);
    }

    #[test]
    fn responsive_ui_size_handles_16_9_and_ultrawide_and_narrow_windows() {
        assert_eq!(compute_responsive_ui_size(3840, 2160), (1920, 1080));
        let (uw, uh) = compute_responsive_ui_size(3440, 1440);
        assert_eq!(uw, 1920);
        assert!((uw as f64 / uh as f64 - 3440.0 / 1440.0).abs() < 0.01);

        let (nw, nh) = compute_responsive_ui_size(900, 700);
        assert_eq!((nw, nh), (900, 700));
        let layout_narrow = UiLayout::compute(nw, nh);
        let layout_wide = UiLayout::compute(uw, uh);
        assert!(layout_narrow.grid_cols < layout_wide.grid_cols);
        assert!(layout_narrow.grid_cols >= 3);
        assert!(layout_wide.grid_cols >= 7);
    }

    #[test]
    fn cloud_ui_renders_cleanly_across_live_resizes_and_tabs() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let catalog = CloudCatalog {
            tier: XCloudTier::FreeToPlay,
            region_name: "WESTEUROPE".into(),
            gamertag: None,
            gamerpic_url: None,
            market: "US".into(),
            locale: "en-US".into(),
            has_gamepass_sub: false,
            playable_now: vec![CloudGame {
                product_id: "9P1234567890".into(),
                title_id: "12345678".into(),
                title: "Test Racing Game".into(),
                publisher: "Xbox Game Studios".into(),
                description: "Fluid responsive layout verification.".into(),
                categories: vec!["Racing & flying".into()],
                release_date: Some("2025-05-01".into()),
                poster_url: None,
                hero_url: None,
                is_free_to_play: true,
                is_owned: false,
                is_gamepass: true,
                is_recent: false,
                use_f2p_offering: false,
                playable: true,
                max_session_minutes: Some(30),
            }],
            jump_back_in: Vec::new(),
            recently_added: Vec::new(),
            popular_gamepass: Vec::new(),
            all_games: Vec::new(),
        };
        let mut ui = CloudUi::new(catalog, true, Some("Xbox".into()), true, ControllerFamily::Xbox, (1280, 800), None);
        for &(w, h) in &[(1280, 800), (3024, 1964), (820, 640), (3440, 1440), (1920, 1080)] {
            ui.resize(w, h);
            ui.tab = CloudTab::Home;
            ui.render();
            ui.tab = CloudTab::YourGames;
            ui.filter_menu_open = true;
            ui.render();
            ui.filter_menu_open = false;
            ui.tab = CloudTab::AllGames;
            ui.render();
            assert_eq!(ui.rgba.len(), (ui.width() * ui.height() * 4) as usize);
        }
    }
}
