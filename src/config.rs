use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};

/// Persistent user preferences stored in `~/.config/xboxstream/config.json` so launching
/// `xboxstream` (or the Steam Deck AppImage) with zero CLI arguments uses your preferred setup.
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
    /// macOS only: automatically suppress `awdl0` (AirDrop/AirPlay scanning) while XboxStream's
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
            fullscreen: cfg!(target_os = "linux"),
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

    /// Picks the preferred region (`preference` match -> `is_default` -> first region).
    pub fn select_region(&self, preference: Option<&str>) -> Option<&LoginRegion> {
        if let Some(pref) = preference.filter(|s| !s.trim().is_empty())
            && let Some(found) = self
                .xhome_regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case(pref))
        {
            return Some(found);
        }
        self.xhome_regions
            .iter()
            .find(|r| r.is_default)
            .or_else(|| self.xhome_regions.first())
    }
}

/// Returns the default token file path (`~/.config/xboxstream/tokens.json` on Linux/SteamOS,
/// or platform config dir on macOS).
pub fn default_token_path() -> Result<PathBuf> {
    let base = dirs::config_dir().context("Could not determine OS config directory")?;
    Ok(base.join("xboxstream").join("tokens.json"))
}

/// Returns the default user preferences file (`~/.config/xboxstream/config.json`).
pub fn default_config_path() -> Result<PathBuf> {
    let base = dirs::config_dir().context("Could not determine OS config directory")?;
    Ok(base.join("xboxstream").join("config.json"))
}

/// Returns the path where the automatic post-session diagnostic report is saved.
pub fn default_report_path() -> Result<PathBuf> {
    let base = dirs::config_dir().context("Could not determine OS config directory")?;
    Ok(base.join("xboxstream").join("last_session_report.txt"))
}

/// Resolves the preferred session flight-recorder log path:
/// 1. Same directory as the `.AppImage` file (via the AppImage runtime's `APPIMAGE` env var),
///    so on Steam Deck it lands right next to `xboxstream-x86_64.AppImage` in your Applications folder.
/// 2. Otherwise the executable's directory (when not inside a read-only `/tmp/.mount_*` AppImage mount).
/// 3. Fallback: `~/.config/xboxstream/xboxstream_session_latest.log`.
pub fn resolve_session_log_path(
    appimage_env: Option<&std::ffi::OsStr>,
    current_exe: Option<&Path>,
) -> PathBuf {
    const LOG_FILENAME: &str = "xboxstream_session_latest.log";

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
        };

        assert_eq!(store.select_region(None).unwrap().name, "UkSouth");
        assert_eq!(store.select_region(Some("westus2")).unwrap().name, "WestUS2");
        assert_eq!(store.select_region(Some("nonexistent")).unwrap().name, "UkSouth");
    }

    #[test]
    fn resolves_session_log_next_to_appimage() {
        let p = resolve_session_log_path(
            Some(std::ffi::OsStr::new(
                "/home/deck/Applications/xboxstream-x86_64.AppImage",
            )),
            Some(Path::new("/tmp/.mount_xbox123/usr/bin/xboxstream")),
        );
        assert_eq!(
            p,
            PathBuf::from("/home/deck/Applications/xboxstream_session_latest.log")
        );
    }
}
