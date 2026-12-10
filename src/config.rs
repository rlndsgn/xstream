use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static ANDROID_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static ANDROID_APK_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Registers Android's app-private `filesDir` (and optional APK path for install fingerprinting)
/// before any config, token, or cover-art cache path is resolved.
pub fn set_android_paths(data_dir: PathBuf, apk_path: Option<PathBuf>) {
    let _ = ANDROID_DATA_DIR.set(data_dir);
    if let Some(apk) = apk_path {
        let _ = ANDROID_APK_PATH.set(apk);
    }
}

fn platform_config_base() -> Result<PathBuf> {
    if let Some(dir) = ANDROID_DATA_DIR.get() {
        return Ok(dir.clone());
    }
    dirs::config_dir().context("Could not determine OS config directory")
}

fn platform_cache_base() -> Result<PathBuf> {
    if let Some(dir) = ANDROID_DATA_DIR.get() {
        return Ok(dir.join("cache"));
    }
    dirs::cache_dir()
        .or_else(dirs::config_dir)
        .context("Could not determine OS cache directory")
}

/// Persistent user preferences stored in `~/.config/xstream/config.json` so launching
/// `xstream` (or the Steam Deck AppImage) with zero CLI arguments uses your preferred setup.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppConfig {
    pub console: Option<String>,
    pub resolution: String,
    pub bitrate_kbps: u32,
    pub strict_lan: bool,
    pub bind_ip: Option<Ipv4Addr>,
    pub wake_ip: Option<Ipv4Addr>,
    pub locale: String,
    pub present_mode: String,
    pub fullscreen: bool,
    pub show_hud: bool,
    pub enable_audio: bool,
    pub audio_gain: f32,
    pub deadzone: f32,
    pub rumble_gain: f32,
    pub drm_node: Option<String>,
    /// macOS only: automatically suppress `awdl0` (AirDrop/AirPlay scanning) while xStream's
    /// window is focused to eliminate periodic Wi-Fi hitches, restoring it on unfocus/exit.
    pub suppress_awdl: bool,
    /// macOS only: set to true if the user clicked "Don't Ask Again" on the one-time AWDL setup dialog.
    pub awdl_prompt_dismissed: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            console: None,
            resolution: "1440p".to_string(),
            bitrate_kbps: 30_000,
            strict_lan: true,
            bind_ip: None,
            wake_ip: None,
            locale: "en-US".to_string(),
            present_mode: "mailbox".to_string(),
            fullscreen: cfg!(any(target_os = "linux", target_os = "android")),
            show_hud: false,
            enable_audio: true,
            // Boost Xbox Remote Play broadcast-level audio (~+4.9 dB with soft-knee limiter) on Steam Deck
            audio_gain: if cfg!(target_os = "linux") { 1.75 } else { 1.0 },
            deadzone: 0.08,
            // Boost Steam Deck OLED LRA haptics by default (2.2x with steeper LRA curve + cross-mix); 1.0x on standard ERM pads
            rumble_gain: if cfg!(target_os = "linux") { 2.2 } else { 1.0 },
            drm_node: None,
            suppress_awdl: cfg!(target_os = "macos"),
            awdl_prompt_dismissed: false,
        }
    }
}

/// Regional xHome endpoint returned by `/v2/login/user`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoginRegion {
    pub name: String,
    #[serde(rename = "baseUri")]
    pub base_uri: String,
    #[serde(rename = "isDefault", default)]
    pub is_default: bool,
}

/// Persisted authentication tokens stored locally with `0600` permissions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenStore {
    pub msa_access_token: String,
    pub msa_refresh_token: String,
    pub msa_expires_at: DateTime<Utc>,
    #[serde(default)]
    pub xhome_gs_token: Option<String>,
    #[serde(default)]
    pub xhome_expires_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub xhome_regions: Vec<LoginRegion>,
    #[serde(default)]
    pub uhs: Option<String>,
    #[serde(default)]
    pub market: Option<String>,
    #[serde(default)]
    pub xcloud_gs_token: Option<String>,
    #[serde(default)]
    pub xcloud_expires_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub xcloud_regions: Vec<LoginRegion>,
    /// `"xgpuweb"` (paid Game Pass Cloud) or `"xgpuwebf2p"` (free-to-play cloud).
    #[serde(default)]
    pub xcloud_offering: Option<String>,
    #[serde(default)]
    pub xcloud_f2p_gs_token: Option<String>,
    #[serde(default)]
    pub xcloud_f2p_expires_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub xcloud_f2p_regions: Vec<LoginRegion>,
    #[serde(default)]
    pub gamertag: Option<String>,
    #[serde(default)]
    pub gamerpic_url: Option<String>,
}

impl TokenStore {
    /// Returns true if the cached MSA access token has at least 2 minutes of lifetime left.
    pub fn is_msa_valid(&self) -> bool {
        !self.msa_access_token.is_empty()
            && self.msa_expires_at > Utc::now() + Duration::minutes(2)
    }

    /// Returns true if the cached xHome gsToken is present, has regions, and has >5 minutes left.
    pub fn is_xhome_valid(&self) -> bool {
        let Some(token) = &self.xhome_gs_token else {
            return false;
        };
        let Some(expires_at) = self.xhome_expires_at else {
            return false;
        };
        !token.is_empty()
            && !self.xhome_regions.is_empty()
            && expires_at > Utc::now() + Duration::minutes(5)
    }

    /// Returns true if the cached xCloud gsToken is present, has regions, and has >5 minutes left.
    pub fn is_xcloud_valid(&self) -> bool {
        let Some(token) = &self.xcloud_gs_token else {
            return false;
        };
        let Some(expires_at) = self.xcloud_expires_at else {
            return false;
        };
        !token.is_empty()
            && !self.xcloud_regions.is_empty()
            && expires_at > Utc::now() + Duration::minutes(5)
    }

    /// Returns true if the cached xCloud F2P (`xgpuwebf2p`) gsToken is valid.
    pub fn is_xcloud_f2p_valid(&self) -> bool {
        let Some(token) = &self.xcloud_f2p_gs_token else {
            return false;
        };
        let Some(expires_at) = self.xcloud_f2p_expires_at else {
            return false;
        };
        !token.is_empty()
            && !self.xcloud_f2p_regions.is_empty()
            && expires_at > Utc::now() + Duration::minutes(5)
    }

    /// Picks the preferred xHome region (`preference` match -> `is_default` -> first region).
    pub fn select_region(&self, preference: Option<&str>) -> Option<&LoginRegion> {
        select_region_from(&self.xhome_regions, preference)
    }

    /// Picks the preferred xCloud region (`preference` match -> `is_default` -> first region).
    pub fn select_xcloud_region(&self, preference: Option<&str>) -> Option<&LoginRegion> {
        select_region_from(&self.xcloud_regions, preference)
    }

    /// Picks the preferred xCloud F2P region.
    pub fn select_xcloud_f2p_region(&self, preference: Option<&str>) -> Option<&LoginRegion> {
        select_region_from(&self.xcloud_f2p_regions, preference)
    }
}

fn select_region_from<'a>(
    regions: &'a [LoginRegion],
    preference: Option<&str>,
) -> Option<&'a LoginRegion> {
    if let Some(pref) = preference.filter(|s| !s.trim().is_empty())
        && let Some(found) = regions.iter().find(|r| r.name.eq_ignore_ascii_case(pref))
    {
        return Some(found);
    }
    regions
        .iter()
        .find(|r| r.is_default)
        .or_else(|| regions.first())
}

/// Returns the default token file path (`~/.config/xstream/tokens.json` on Linux/SteamOS,
/// platform config dir on macOS, or app-private `filesDir` on Android/Quest).
pub fn default_token_path() -> Result<PathBuf> {
    let base = platform_config_base()?;
    Ok(base.join("xstream").join("tokens.json"))
}

/// Returns the default user preferences file (`~/.config/xstream/config.json`).
pub fn default_config_path() -> Result<PathBuf> {
    let base = platform_config_base()?;
    Ok(base.join("xstream").join("config.json"))
}

/// Returns the path where the automatic post-session diagnostic report is saved.
pub fn default_report_path() -> Result<PathBuf> {
    let base = platform_config_base()?;
    Ok(base.join("xstream").join("last_session_report.txt"))
}

/// Returns the OS cache directory for downloaded xCloud cover-art images.
pub fn default_art_cache_dir() -> Result<PathBuf> {
    let base = platform_cache_base()?;
    Ok(base.join("xstream").join("art"))
}

/// Returns the cache path for the install-fingerprinted "Always Remote" boot stamp.
/// Stored outside `config.json` and keyed to the installed app bundle/AppImage/APK identity so
/// deleting and redownloading/reinstalling the app automatically asks the user again.
pub fn default_boot_stamp_path() -> Result<PathBuf> {
    let base = platform_cache_base()?;
    Ok(base.join("xstream").join("install_boot_stamp.json"))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct InstallBootStamp {
    always_remote: bool,
    install_fingerprint: String,
}

/// Computes a filesystem fingerprint for the currently installed app binary/bundle.
///
/// - macOS `.app` bundle: bundle directory `(dev, ino, created/mtime)` + executable `(ino, size, mtime)`
/// - Linux `.AppImage`: `$APPIMAGE` file `(dev, ino, size, mtime)`
/// - Fallback (dev/CLI binary): `current_exe()` `(dev, ino, size, mtime)`
///
/// Deleting and redownloading the app produces a new inode and creation/modification timestamp,
/// automatically invalidating any "Always Remote" stamp without touching `config.json` or
/// breaking macOS code signatures / read-only AppImages.
pub fn compute_install_fingerprint_for(
    appimage_env: Option<&std::ffi::OsStr>,
    current_exe: Option<&Path>,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();

    if let Some(appimage) = appimage_env.filter(|s| !s.is_empty()) {
        let p = Path::new(appimage);
        if let Some(meta_sig) = path_fingerprint(p) {
            parts.push(format!("appimage:{}:{meta_sig}", p.display()));
        }
    }

    if let Some(exe) = current_exe {
        // On macOS, detect enclosing `*.app` bundle (`.../xStream.app/Contents/MacOS/xstream`).
        if let Some(bundle_dir) = find_enclosing_macos_app_bundle(exe)
            && let Some(meta_sig) = path_fingerprint(bundle_dir)
        {
            parts.push(format!("bundle:{}:{meta_sig}", bundle_dir.display()));
        }
        if let Some(meta_sig) = path_fingerprint(exe) {
            parts.push(format!("exe:{}:{meta_sig}", exe.display()));
        }
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("|"))
    }
}

fn find_enclosing_macos_app_bundle(exe: &Path) -> Option<&Path> {
    let macos_dir = exe.parent()?;
    if macos_dir.file_name().and_then(|s| s.to_str()) != Some("MacOS") {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name().and_then(|s| s.to_str()) != Some("Contents") {
        return None;
    }
    let app_dir = contents_dir.parent()?;
    if app_dir.extension().and_then(|s| s.to_str()) == Some("app") {
        Some(app_dir)
    } else {
        None
    }
}

fn path_fingerprint(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let ctime_ns = meta
        .created()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(format!(
            "dev={}:ino={}:sz={}:c={ctime_ns}:m={mtime_ns}",
            meta.dev(),
            meta.ino(),
            meta.len()
        ))
    }
    #[cfg(not(unix))]
    {
        Some(format!("sz={}:c={ctime_ns}:m={mtime_ns}", meta.len()))
    }
}

pub fn current_install_fingerprint() -> Option<String> {
    if let Some(apk) = ANDROID_APK_PATH.get()
        && let Some(meta_sig) = path_fingerprint(apk)
    {
        return Some(format!("apk:{}:{meta_sig}", apk.display()));
    }
    let appimage = std::env::var_os("APPIMAGE");
    let exe = std::env::current_exe().ok();
    compute_install_fingerprint_for(appimage.as_deref(), exe.as_deref())
}

/// Returns `true` only if the user chose "Always Remote" for THIS exact app installation.
pub fn is_always_remote_stamped() -> bool {
    let Ok(path) = default_boot_stamp_path() else {
        return false;
    };
    let Some(cur_fp) = current_install_fingerprint() else {
        return false;
    };
    is_always_remote_stamped_at(&path, &cur_fp)
}

fn is_always_remote_stamped_at(path: &Path, current_fp: &str) -> bool {
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(stamp) = serde_json::from_str::<InstallBootStamp>(&raw) else {
        return false;
    };
    stamp.always_remote && stamp.install_fingerprint == current_fp
}

/// Stamps "Always Remote" for the current app installation (reset automatically on reinstall).
pub fn save_always_remote_stamp() -> Result<()> {
    let path = default_boot_stamp_path()?;
    let fp = current_install_fingerprint()
        .context("Could not compute install fingerprint for current binary")?;
    save_always_remote_stamp_at(&path, fp)
}

fn save_always_remote_stamp_at(path: &Path, install_fingerprint: String) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create cache directory {}", parent.display()))?;
    }
    let stamp = InstallBootStamp {
        always_remote: true,
        install_fingerprint,
    };
    let json = serde_json::to_string_pretty(&stamp)?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, json.as_bytes())?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Clears any saved "Always Remote" stamp.
pub fn clear_always_remote_stamp() -> Result<()> {
    let path = default_boot_stamp_path()?;
    if path.exists() {
        fs::remove_file(&path)?;
    }
    Ok(())
}

/// Resolves the preferred session flight-recorder log path:
/// 1. Same directory as the `.AppImage` file (via the AppImage runtime's `APPIMAGE` env var),
///    so on Steam Deck it lands right next to `xstream-x86_64.AppImage` in your Applications folder.
/// 2. Otherwise the executable's directory (when not inside a read-only `/tmp/.mount_*` AppImage mount).
/// 3. Fallback: `~/.config/xstream/xstream_session_latest.log`.
pub fn resolve_session_log_path(
    appimage_env: Option<&std::ffi::OsStr>,
    current_exe: Option<&Path>,
) -> PathBuf {
    const LOG_FILENAME: &str = "xstream_session_latest.log";

    if let Some(appimage) = appimage_env
        && !appimage.is_empty()
        && let Some(parent) = Path::new(appimage).parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.join(LOG_FILENAME);
    }

    if let Some(exe) = current_exe
        && let Some(parent) = exe.parent()
        && !parent.as_os_str().is_empty()
        && !parent.to_string_lossy().starts_with("/tmp/.mount_")
    {
        return parent.join(LOG_FILENAME);
    }

    default_report_path()
        .map(|p| p.with_file_name(LOG_FILENAME))
        .unwrap_or_else(|_| PathBuf::from(LOG_FILENAME))
}

/// Returns the default flight-recorder log path for the current process.
pub fn default_session_log_path() -> PathBuf {
    if let Some(dir) = ANDROID_DATA_DIR.get() {
        return dir.join("xstream").join("xstream_session_latest.log");
    }
    let appimage = std::env::var_os("APPIMAGE");
    let exe = std::env::current_exe().ok();
    resolve_session_log_path(appimage.as_deref(), exe.as_deref())
}

/// Loads `AppConfig`, returning sensible defaults if no file exists yet.
pub fn load_app_config(path: &Path) -> Result<AppConfig> {
    if !path.exists() {
        return Ok(AppConfig::default());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read config file {}", path.display()))?;
    let cfg: AppConfig = serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse config file {}", path.display()))?;
    Ok(cfg)
}

/// Atomically saves `AppConfig` to disk.
pub fn save_app_config(path: &Path, cfg: &AppConfig) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create config directory {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(cfg).context("Failed to serialize AppConfig")?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, json.as_bytes())
        .with_context(|| format!("Failed to write temporary config {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("Failed to commit config {}", path.display()))?;
    Ok(())
}

/// Loads `TokenStore` from disk, returning `Ok(None)` if the file does not exist yet.
pub fn load_tokens(path: &Path) -> Result<Option<TokenStore>> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read token file {}", path.display()))?;
    let store: TokenStore = serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse token file {}", path.display()))?;
    Ok(Some(store))
}

/// Saves `TokenStore` atomically to disk and restricts permissions to `0600` on Unix.
pub fn save_tokens(path: &Path, store: &TokenStore) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create config directory {}", parent.display()))?;
    }

    let json = serde_json::to_string_pretty(store).context("Failed to serialize token store")?;
    let tmp_path = path.with_extension("json.tmp");
    fs::write(&tmp_path, json.as_bytes())
        .with_context(|| format!("Failed to write temporary token file {}", tmp_path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).with_context(|| {
            format!(
                "Failed to set 0600 permissions on {}",
                tmp_path.display()
            )
        })?;
    }

    fs::rename(&tmp_path, path)
        .with_context(|| format!("Failed to commit token file {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_region_prefers_named_then_default() {
        let store = TokenStore {
            msa_access_token: "a".into(),
            msa_refresh_token: "r".into(),
            msa_expires_at: Utc::now() + Duration::hours(1),
            xhome_gs_token: Some("gs".into()),
            xhome_expires_at: Some(Utc::now() + Duration::hours(4)),
            xhome_regions: vec![
                LoginRegion {
                    name: "WestUS2".into(),
                    base_uri: "https://wus2.core.gssv-play-prodxhome.xboxlive.com".into(),
                    is_default: false,
                },
                LoginRegion {
                    name: "UkSouth".into(),
                    base_uri: "https://uks.core.gssv-play-prodxhome.xboxlive.com".into(),
                    is_default: true,
                },
            ],
            uhs: None,
            market: Some("US".into()),
            xcloud_gs_token: None,
            xcloud_expires_at: None,
            xcloud_regions: Vec::new(),
            xcloud_offering: None,
            xcloud_f2p_gs_token: None,
            xcloud_f2p_expires_at: None,
            xcloud_f2p_regions: Vec::new(),
            gamertag: None,
            gamerpic_url: None,
        };

        assert_eq!(store.select_region(None).unwrap().name, "UkSouth");
        assert_eq!(store.select_region(Some("westus2")).unwrap().name, "WestUS2");
        assert_eq!(store.select_region(Some("nonexistent")).unwrap().name, "UkSouth");
    }

    #[test]
    fn install_boot_stamp_resets_when_fingerprint_changes() {
        let dir = std::env::temp_dir().join(format!("xstream_stamp_test_{}", std::process::id()));
        let stamp_path = dir.join("install_boot_stamp.json");
        let _ = fs::remove_dir_all(&dir);

        assert!(!is_always_remote_stamped_at(&stamp_path, "fp-install-1"));
        save_always_remote_stamp_at(&stamp_path, "fp-install-1".into()).unwrap();
        assert!(is_always_remote_stamped_at(&stamp_path, "fp-install-1"));
        // Simulates deleting & redownloading the app (new inode / creation timestamp):
        assert!(!is_always_remote_stamped_at(&stamp_path, "fp-install-2"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_session_log_next_to_appimage() {
        let p = resolve_session_log_path(
            Some(std::ffi::OsStr::new(
                "/home/deck/Applications/xstream-x86_64.AppImage",
            )),
            Some(Path::new("/tmp/.mount_xbox123/usr/bin/xstream")),
        );
        assert_eq!(
            p,
            PathBuf::from("/home/deck/Applications/xstream_session_latest.log")
        );
    }
}
