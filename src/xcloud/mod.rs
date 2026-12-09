//! Xbox Cloud Gaming (`xCloud`) catalog, recently-played, and Microsoft Store cover-art hydration.
//!
//! Talks directly to Microsoft's regional GSSV endpoints (`/v2/titles`, `/v2/titles/mru`) using
//! the single `gsToken` minted by `AuthClient` (`xgpuweb` for Game Pass Cloud or `xgpuwebf2p` for
//! Free-to-Play Cloud) and hydrates official box art & hero art from `displaycatalog.mp.microsoft.com`.

use crate::auth::{XCloudCredentials, XCloudTier};
use anyhow::{Context, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tracing::{debug, info, warn};

/// Official Microsoft Game Pass Cloud SIGL ("All Cloud Games" / Popular Cloud showcase).
const GAMEPASS_CLOUD_POPULAR_SIGL: &str = "29a81209-df6f-41fd-a528-2ae6b91f719c";
const GAMEPASS_CLOUD_RECENTLY_ADDED_SIGL: &str = "f13cf6b4-57e6-4459-89df-6aec18cf0538";
const DISPLAY_CATALOG_URL: &str = "https://displaycatalog.mp.microsoft.com/v7.0/products";

#[derive(Debug, Clone)]
pub struct CloudGame {
    /// Exact GSSV `titleId` slug passed to `POST /v5/sessions/cloud/play` (empty if locked/browse-only).
    pub title_id: String,
    /// 12-character Microsoft Store Product BigId (e.g. `BT5P2X999VH2` for Fortnite).
    pub product_id: String,
    pub title: String,
    pub publisher: String,
    pub description: String,
    pub categories: Vec<String>,
    /// Vertical 2:3 box/poster artwork URL (`store-images.s-microsoft.com`).
    pub poster_url: Option<String>,
    /// Widescreen 16:9 hero backdrop artwork URL (`store-images.s-microsoft.com`).
    pub hero_url: Option<String>,
    /// True if directly streamable right now under the active account's `XCloudCredentials`.
    pub playable: bool,
    pub is_free_to_play: bool,
    /// True if the user owns/is entitled to stream this game via Buy-Your-Own-Game / FERDINAND.
    pub is_owned: bool,
    /// True if this title is part of the Xbox Game Pass Cloud catalog.
    pub is_gamepass: bool,
    /// ISO-8601 release date (`YYYY-MM-DD`) hydrated from Microsoft DisplayCatalog when available.
    pub release_date: Option<String>,
    /// True if launching this title should authenticate with the dedicated `xgpuwebf2p`
    /// offering token (Free-to-Play cloud access without Game Pass).
    pub use_f2p_offering: bool,
    pub is_recent: bool,
    /// Per-session duration cap in minutes reported by Microsoft (`maxSessionLengthInSeconds`),
    /// e.g. `Some(30)` on the free/ad-supported `FERDINAND` tier, or `None` when uncapped.
    pub max_session_minutes: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct CloudCatalog {
    pub tier: XCloudTier,
    pub has_gamepass_sub: bool,
    pub region_name: String,
    pub market: String,
    pub locale: String,
    pub gamertag: Option<String>,
    pub gamerpic_url: Option<String>,
    pub jump_back_in: Vec<CloudGame>,
    pub playable_now: Vec<CloudGame>,
    pub recently_added: Vec<CloudGame>,
    pub popular_gamepass: Vec<CloudGame>,
    pub all_games: Vec<CloudGame>,
}

#[derive(Debug, Clone)]
struct GssvTitleEntry {
    title_id: String,
    product_id: String,
    programs: Vec<String>,
    user_programs: Vec<String>,
    has_entitlement: bool,
    is_free_in_store: bool,
    has_user_subscription: bool,
    max_session_length_secs: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct HydratedProduct {
    pub title: String,
    pub publisher: String,
    pub description: String,
    pub categories: Vec<String>,
    pub release_date: Option<String>,
    pub poster_url: Option<String>,
    pub hero_url: Option<String>,
}

pub struct XCloudCatalogClient {
    http: Client,
}

impl XCloudCatalogClient {
    pub fn new() -> Result<Self> {
        let http = Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .timeout(Duration::from_secs(12))
            .build()
            .context("Failed to construct xCloud catalog HTTP client")?;
        Ok(Self { http })
    }

    /// Fetches playable titles + recently played from Microsoft GSSV and hydrates official
    /// cover art & hero art from the Microsoft Store display catalog.
    pub async fn fetch_catalog(
        &self,
        creds: &XCloudCredentials,
        locale: &str,
    ) -> Result<CloudCatalog> {
        let base = creds.base_uri.trim_end_matches('/');
        let market = if creds.market.trim().is_empty() {
            "US"
        } else {
            creds.market.as_str()
        };

        let f2p_pair = match (&creds.f2p_base_uri, &creds.f2p_gs_token) {
            (Some(u), Some(t)) => Some((u.trim_end_matches('/'), t.as_str())),
            _ => None,
        };

        // Run GSSV playable titles, F2P (`xgpuwebf2p`) titles, MRU, and SIGL showcase lists concurrently.
        let (playable_res, f2p_res, mru_res, popular_sigl_res, recent_add_sigl_res) = tokio::join!(
            self.fetch_gssv_titles(base, &creds.gs_token, "/v2/titles?items=500"),
            async {
                if let Some((f2p_base, f2p_tok)) = f2p_pair {
                    self.fetch_gssv_titles(f2p_base, f2p_tok, "/v2/titles?items=500").await
                } else {
                    Ok(Vec::new())
                }
            },
            self.fetch_gssv_titles(base, &creds.gs_token, "/v2/titles/mru?items=25"),
            self.fetch_sigl_product_ids(GAMEPASS_CLOUD_POPULAR_SIGL, market, locale),
            self.fetch_sigl_product_ids(GAMEPASS_CLOUD_RECENTLY_ADDED_SIGL, market, locale),
        );

        let playable_entries = playable_res.unwrap_or_else(|e| {
            warn!("Failed fetching xCloud /v2/titles: {e:#}");
            Vec::new()
        });
        let f2p_entries = f2p_res.unwrap_or_else(|e| {
            debug!("Failed fetching xgpuwebf2p /v2/titles: {e:#}");
            Vec::new()
        });
        let mru_entries = mru_res.unwrap_or_else(|e| {
            debug!("Failed fetching xCloud /v2/titles/mru: {e:#}");
            Vec::new()
        });
        let popular_sigl_ids = popular_sigl_res.unwrap_or_default();
        let recent_add_sigl_ids = recent_add_sigl_res.unwrap_or_default();

        // Map productId -> F2P entry from `xgpuwebf2p` so F2P games without Game Pass work seamlessly!
        let mut f2p_entitled_by_pid: HashMap<String, GssvTitleEntry> = HashMap::new();
        for e in &f2p_entries {
            if e.has_entitlement && !e.product_id.is_empty() {
                f2p_entitled_by_pid.insert(e.product_id.to_ascii_uppercase(), e.clone());
            }
        }
        debug!(
            "xgpuwebf2p titles: total={} entitled={}",
            f2p_entries.len(),
            f2p_entitled_by_pid.len()
        );

        info!(
            "xCloud catalog probe ({}): {} total catalog, {} F2P entitled, {} recent, {} showcase IDs",
            creds.tier.label(),
            playable_entries.len(),
            f2p_entitled_by_pid.len(),
            mru_entries.len(),
            popular_sigl_ids.len()
        );

        // Map productId -> GSSV title entry for fast lookup, and split actually entitled games!
        let mut playable_by_pid: HashMap<String, GssvTitleEntry> = HashMap::new();
        for entry in &playable_entries {
            if !entry.product_id.is_empty() {
                playable_by_pid.insert(entry.product_id.to_ascii_uppercase(), entry.clone());
            }
        }
        for (pid_up, f2p_e) in &f2p_entitled_by_pid {
            playable_by_pid.entry(pid_up.clone()).or_insert_with(|| f2p_e.clone());
        }
        let mut entitled_entries: Vec<GssvTitleEntry> = Vec::new();
        let mut seen_entitled_pids: HashSet<String> = HashSet::new();
        for f2p_e in f2p_entitled_by_pid.values() {
            let pid_up = f2p_e.product_id.to_ascii_uppercase();
            if seen_entitled_pids.insert(pid_up) {
                entitled_entries.push(f2p_e.clone());
            }
        }
        for e in &playable_entries {
            if e.has_entitlement {
                let pid_up = e.product_id.to_ascii_uppercase();
                if seen_entitled_pids.insert(pid_up) {
                    entitled_entries.push(e.clone());
                }
            }
        }
        let has_gamepass_sub = playable_entries.iter().any(|e| e.has_user_subscription);
        debug!(
            "xCloud titles breakdown: total_catalog={} hasEntitlement=true({}) mru={} gamepass_sub={}",
            playable_entries.len(),
            entitled_entries.len(),
            mru_entries.len(),
            has_gamepass_sub
        );
        let mru_title_ids: HashSet<String> = mru_entries
            .iter()
            .map(|e| e.title_id.to_ascii_lowercase())
            .collect();

        // Collect unique product IDs in visual priority order:
        // 1. Entitled now + MRU, 2. Recently Added, 3. Popular Showcase, 4. Remaining catalog.
        let mut ordered_pids: Vec<String> = Vec::new();
        let mut seen_pids: HashSet<String> = HashSet::new();
        let mut push_pid = |pid: &str| {
            let up = pid.trim().to_ascii_uppercase();
            if up.len() == 12 && seen_pids.insert(up.clone()) {
                ordered_pids.push(up);
            }
        };

        for e in &mru_entries {
            push_pid(&e.product_id);
        }
        for e in &entitled_entries {
            push_pid(&e.product_id);
        }
        for pid in recent_add_sigl_ids.iter().take(24) {
            push_pid(pid);
        }
        for pid in popular_sigl_ids.iter().take(60) {
            push_pid(pid);
        }
        for e in &playable_entries {
            push_pid(&e.product_id);
        }

        // Hydrate top 180 titles in parallel batches of 20 (~400ms total).
        let hydrate_limit = ordered_pids.len().min(180);
        let hydrated = self
            .hydrate_products(&ordered_pids[..hydrate_limit], market, locale)
            .await
            .unwrap_or_else(|e| {
                warn!("DisplayCatalog hydration failed: {e:#}");
                HashMap::new()
            });

        let sigl_gamepass_pids: HashSet<String> = popular_sigl_ids
            .iter()
            .chain(recent_add_sigl_ids.iter())
            .map(|p| p.to_ascii_uppercase())
            .collect();

        let build_game = |entry: Option<&GssvTitleEntry>, pid: &str| -> CloudGame {
            let pid_up = pid.to_ascii_uppercase();
            let f2p_match = f2p_entitled_by_pid.get(&pid_up);
            let eff_entry = entry.or(f2p_match);
            let title_id = eff_entry.map(|e| e.title_id.clone()).unwrap_or_default();
            let main_entitled = entry.is_some_and(|e| e.has_entitlement);
            let f2p_entitled = f2p_match.is_some();
            let playable = main_entitled || f2p_entitled;
            let use_f2p_offering = f2p_entitled && (!main_entitled || !has_gamepass_sub);
            let is_f2p = (creds.tier == XCloudTier::FreeToPlay && playable)
                || f2p_entitled
                || title_id.eq_ignore_ascii_case("FORTNITE")
                || eff_entry.is_some_and(|e| {
                    e.is_free_in_store
                        || e.programs
                            .iter()
                            .any(|p| p.eq_ignore_ascii_case("F2P") || p.to_ascii_lowercase().contains("free"))
                });
            let is_owned = eff_entry.is_some_and(|e| {
                e.has_entitlement
                    && (!e.has_user_subscription
                        || e.user_programs.iter().any(|p| {
                            p.eq_ignore_ascii_case("FERDINAND")
                                || p.eq_ignore_ascii_case("BYOG")
                        }))
            });
            let is_gamepass = sigl_gamepass_pids.contains(&pid_up)
                || eff_entry.is_some_and(|e| {
                    e.programs.iter().any(|p| {
                        p.eq_ignore_ascii_case("GPULTIMATE")
                            || p.to_ascii_uppercase().contains("GAMEPASS")
                    })
                });
            let is_recent = !title_id.is_empty()
                && mru_title_ids.contains(&title_id.to_ascii_lowercase());
            let max_session_minutes = eff_entry
                .and_then(|e| e.max_session_length_secs)
                .filter(|&s| s > 0)
                .map(|s| ((s + 59) / 60) as u32);

            if let Some(meta) = hydrated.get(&pid_up) {
                CloudGame {
                    title_id,
                    product_id: pid_up,
                    title: meta.title.clone(),
                    publisher: meta.publisher.clone(),
                    description: meta.description.clone(),
                    categories: meta.categories.clone(),
                    release_date: meta.release_date.clone(),
                    poster_url: meta.poster_url.clone(),
                    hero_url: meta.hero_url.clone(),
                    playable,
                    is_free_to_play: is_f2p,
                    is_owned,
                    is_gamepass,
                    use_f2p_offering,
                    is_recent,
                    max_session_minutes,
                }
            } else {
                let fallback_title = if !title_id.is_empty() {
                    prettify_title_slug(&title_id)
                } else {
                    pid_up.clone()
                };
                CloudGame {
                    title_id,
                    product_id: pid_up,
                    title: fallback_title,
                    publisher: "Xbox Cloud Gaming".into(),
                    description: String::new(),
                    categories: Vec::new(),
                    release_date: None,
                    poster_url: None,
                    hero_url: None,
                    playable,
                    is_free_to_play: is_f2p,
                    is_owned,
                    is_gamepass,
                    use_f2p_offering,
                    is_recent,
                    max_session_minutes,
                }
            }
        };

        // 1. Actually entitled & playable right now (Game Pass / Owned / Free-to-Play)
        let mut playable_now: Vec<CloudGame> = entitled_entries
            .iter()
            .map(|e| build_game(Some(e), &e.product_id))
            .collect();
        playable_now.sort_by(|a, b| {
            b.is_recent
                .cmp(&a.is_recent)
                .then_with(|| b.poster_url.is_some().cmp(&a.poster_url.is_some()))
                .then_with(|| a.title.to_ascii_lowercase().cmp(&b.title.to_ascii_lowercase()))
        });

        // 2. Jump Back In (MRU first; if user has no recent cloud history yet, populate with top entitled titles)
        let mut jump_back_in: Vec<CloudGame> = Vec::new();
        let mut seen_jbi: HashSet<String> = HashSet::new();
        for e in &mru_entries {
            let key = e.title_id.to_ascii_lowercase();
            if seen_jbi.insert(key) {
                jump_back_in.push(build_game(Some(e), &e.product_id));
            }
        }
        if jump_back_in.is_empty() {
            for g in playable_now.iter().take(12) {
                if seen_jbi.insert(g.title_id.to_ascii_lowercase()) {
                    jump_back_in.push(g.clone());
                }
            }
        }

        // 3. Recently Added to Cloud
        let recently_added: Vec<CloudGame> = recent_add_sigl_ids
            .iter()
            .take(24)
            .filter_map(|pid| {
                let pid_up = pid.to_ascii_uppercase();
                let entry = playable_by_pid.get(&pid_up);
                if entry.is_none() && !hydrated.contains_key(&pid_up) {
                    return None;
                }
                Some(build_game(entry, &pid_up))
            })
            .collect();

        // 4. Popular on Game Pass Cloud
        let popular_gamepass: Vec<CloudGame> = popular_sigl_ids
            .iter()
            .take(48)
            .filter_map(|pid| {
                let pid_up = pid.to_ascii_uppercase();
                let entry = playable_by_pid.get(&pid_up);
                if entry.is_none() && !hydrated.contains_key(&pid_up) {
                    return None;
                }
                Some(build_game(entry, &pid_up))
            })
            .collect();

        // 5. Deduplicated union for All Games & Search (playable/entitled + recent + popular first)
        let mut all_games: Vec<CloudGame> = Vec::new();
        let mut seen_all: HashSet<String> = HashSet::new();
        for g in playable_now
            .iter()
            .chain(jump_back_in.iter())
            .chain(recently_added.iter())
            .chain(popular_gamepass.iter())
        {
            let key = if !g.product_id.is_empty() {
                g.product_id.clone()
            } else {
                g.title_id.to_ascii_lowercase()
            };
            if seen_all.insert(key) {
                all_games.push(g.clone());
            }
        }
        for e in &playable_entries {
            let pid_up = e.product_id.to_ascii_uppercase();
            if seen_all.insert(pid_up.clone()) {
                all_games.push(build_game(Some(e), &pid_up));
            }
        }

        Ok(CloudCatalog {
            tier: creds.tier,
            has_gamepass_sub,
            region_name: creds.region_name.clone(),
            market: market.to_string(),
            locale: locale.to_string(),
            gamertag: creds.gamertag.clone(),
            gamerpic_url: creds.gamerpic_url.clone(),
            jump_back_in,
            playable_now,
            recently_added,
            popular_gamepass,
            all_games,
        })
    }

    /// Downloads an image URL to the local disk cache (if not cached already) and returns its bytes.
    pub async fn fetch_cached_image_bytes(
        &self,
        cache_dir: &Path,
        cache_key: &str,
        url: &str,
    ) -> Result<Vec<u8>> {
        let safe_name: String = cache_key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let path: PathBuf = cache_dir.join(format!("{safe_name}.img"));

        let path_read = path.clone();
        if let Ok(Ok(bytes)) =
            tokio::task::spawn_blocking(move || std::fs::read(&path_read)).await
            && !bytes.is_empty()
        {
            return Ok(bytes);
        }

        let resp = self
            .http
            .get(url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .with_context(|| format!("Failed downloading artwork {url}"))?;
        if !resp.status().is_success() {
            anyhow::bail!("Artwork HTTP {}", resp.status());
        }
        let bytes = resp.bytes().await?.to_vec();
        if !bytes.is_empty() {
            let dir_write = cache_dir.to_path_buf();
            let path_write = path.clone();
            let bytes_write = bytes.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = std::fs::create_dir_all(&dir_write);
                let tmp = path_write.with_extension("img.tmp");
                if std::fs::write(&tmp, &bytes_write).is_ok() {
                    let _ = std::fs::rename(&tmp, &path_write);
                }
            })
            .await;
        }
        Ok(bytes)
    }

    async fn fetch_gssv_titles(
        &self,
        base_uri: &str,
        gs_token: &str,
        path: &str,
    ) -> Result<Vec<GssvTitleEntry>> {
        let url = format!("{base_uri}{path}");
        let resp = self
            .http
            .get(&url)
            .header("Accept", "application/json")
            .header("X-Gssv-Client", "XboxComBrowser")
            .header("Authorization", format!("Bearer {gs_token}"))
            .send()
            .await
            .with_context(|| format!("GET {url} failed"))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            anyhow::bail!("GET {path} failed (HTTP {status}): {}", truncate_err(&body));
        }

        let val: Value = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse GSSV titles JSON from {path}"))?;
        Ok(parse_gssv_titles_value(&val))
    }

    async fn fetch_sigl_product_ids(
        &self,
        sigl_id: &str,
        market: &str,
        locale: &str,
    ) -> Result<Vec<String>> {
        let url = format!(
            "https://catalog.gamepass.com/sigls/v2?id={sigl_id}&language={locale}&market={market}"
        );
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(6))
            .send()
            .await?;
        if !resp.status().is_success() {
            return Ok(Vec::new());
        }
        let items: Vec<SiglItem> = resp.json().await.unwrap_or_default();
        Ok(items
            .into_iter()
            .filter_map(|i| i.id)
            .filter(|id| id.len() == 12)
            .collect())
    }

    pub async fn hydrate_products(
        &self,
        product_ids: &[String],
        market: &str,
        locale: &str,
    ) -> Result<HashMap<String, HydratedProduct>> {
        let mut out = HashMap::new();
        if product_ids.is_empty() {
            return Ok(out);
        }

        let mut join_set = tokio::task::JoinSet::new();
        for chunk in product_ids.chunks(20) {
            let big_ids = chunk.join(",");
            let url = format!(
                "{DISPLAY_CATALOG_URL}?bigIds={big_ids}&market={market}&languages={locale}&MS-CV=DGU1mcuYo0WMMp+F.1"
            );
            let http = self.http.clone();
            join_set.spawn(async move {
                let mut batch = Vec::new();
                let resp = match http.get(&url).timeout(Duration::from_secs(8)).send().await {
                    Ok(r) if r.status().is_success() => r,
                    Ok(r) => {
                        debug!("DisplayCatalog chunk returned HTTP {}", r.status());
                        return batch;
                    }
                    Err(e) => {
                        debug!("DisplayCatalog chunk failed: {e}");
                        return batch;
                    }
                };
                if let Ok(val) = resp.json::<Value>().await
                    && let Some(products) = val.get("Products").and_then(|v| v.as_array())
                {
                    for prod in products {
                        if let Some(pair) = parse_display_catalog_product(prod) {
                            batch.push(pair);
                        }
                    }
                }
                batch
            });
        }

        while let Some(res) = join_set.join_next().await {
            if let Ok(batch) = res {
                for (pid, meta) in batch {
                    out.insert(pid, meta);
                }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Deserialize)]
struct SiglItem {
    #[serde(default)]
    id: Option<String>,
}

fn parse_gssv_titles_value(val: &Value) -> Vec<GssvTitleEntry> {
    let arr = val
        .get("results")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array());
    let Some(items) = arr else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(title_id) = item
            .get("titleId")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let product_id = item
            .pointer("/details/productId")
            .or_else(|| item.get("productId"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let programs = item
            .pointer("/details/programs")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let user_programs = item
            .pointer("/details/userPrograms")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let has_entitlement = item
            .pointer("/details/hasEntitlement")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let is_free_in_store = item
            .pointer("/details/isFreeInStore")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let has_user_subscription = item
            .pointer("/details/userSubscriptions")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty());
        let max_session_length_secs = item
            .pointer("/details/maxSessionLengthInSeconds")
            .and_then(|v| v.as_u64());

        out.push(GssvTitleEntry {
            title_id: title_id.to_string(),
            product_id,
            programs,
            user_programs,
            has_entitlement,
            is_free_in_store,
            has_user_subscription,
            max_session_length_secs,
        });
    }
    out
}

fn parse_display_catalog_product(prod: &Value) -> Option<(String, HydratedProduct)> {
    let pid = prod.get("ProductId")?.as_str()?.to_ascii_uppercase();
    let loc = prod.get("LocalizedProperties")?.as_array()?.first()?;

    let title = loc
        .get("ProductTitle")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&pid)
        .to_string();
    let publisher = loc
        .get("PublisherName")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let description = loc
        .get("ShortDescription")
        .or_else(|| loc.get("ProductDescription"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();

    let mut categories = Vec::new();
    if let Some(cat) = prod.pointer("/Properties/Category").and_then(|v| v.as_str())
        && !cat.is_empty()
    {
        categories.push(cat.to_string());
    }
    if let Some(cats) = prod
        .pointer("/Properties/Categories")
        .and_then(|v| v.as_array())
    {
        for c in cats {
            if let Some(s) = c.as_str()
                && !categories.iter().any(|existing| existing.eq_ignore_ascii_case(s))
            {
                categories.push(s.to_string());
            }
        }
    }

    let release_date = prod
        .pointer("/MarketProperties/0/OriginalReleaseDate")
        .or_else(|| prod.pointer("/Properties/OriginalReleaseDate"))
        .or_else(|| prod.pointer("/DisplaySkuAvailabilities/0/Sku/MarketProperties/0/FirstAvailableDate"))
        .and_then(|v| v.as_str())
        .and_then(|s| s.get(..10))
        .filter(|s| s.len() == 10 && !s.starts_with("9999") && !s.starts_with("0001"))
        .map(String::from);

    let images = loc.get("Images").and_then(|v| v.as_array());
    let poster_url = images.and_then(|imgs| {
        pick_best_image(
            imgs,
            &["Poster", "BoxArt", "BrandedKeyArt", "FeaturePromotionalSquareArt"],
            300,
            450,
        )
    });
    let hero_url = images.and_then(|imgs| {
        pick_best_image(
            imgs,
            &[
                "SuperHeroArt",
                "TitledHeroArt",
                "BrandedKeyArt",
                "Screenshot",
                "Poster",
            ],
            1280,
            720,
        )
    });

    Some((
        pid,
        HydratedProduct {
            title,
            publisher,
            description,
            categories,
            release_date,
            poster_url,
            hero_url,
        },
    ))
}

fn pick_best_image(
    imgs: &[Value],
    purposes: &[&str],
    target_w: u32,
    target_h: u32,
) -> Option<String> {
    for purpose in purposes {
        for img in imgs {
            let p = img.get("ImagePurpose").and_then(|v| v.as_str()).unwrap_or("");
            if p.eq_ignore_ascii_case(purpose)
                && let Some(raw_uri) = img.get("Uri").and_then(|v| v.as_str())
                && !raw_uri.is_empty()
            {
                return Some(normalize_ms_image_url(raw_uri, target_w, target_h));
            }
        }
    }
    None
}

fn normalize_ms_image_url(raw: &str, w: u32, h: u32) -> String {
    let base = if raw.starts_with("//") {
        format!("https:{raw}")
    } else if raw.starts_with("http://") {
        raw.replacen("http://", "https://", 1)
    } else {
        raw.to_string()
    };
    let sep = if base.contains('?') { '&' } else { '?' };
    format!("{base}{sep}w={w}&h={h}&q=85&mode=scale")
}

fn prettify_title_slug(slug: &str) -> String {
    let mut out = String::new();
    let mut prev_lower = false;
    for ch in slug.chars() {
        if ch == '_' || ch == '-' {
            out.push(' ');
            prev_lower = false;
            continue;
        }
        if prev_lower && ch.is_ascii_uppercase() {
            out.push(' ');
        }
        out.push(ch);
        prev_lower = ch.is_ascii_lowercase();
    }
    out.trim().to_string()
}

fn truncate_err(s: &str) -> String {
    s.chars().take(240).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gssv_titles_payload() {
        let json = serde_json::json!({
            "results": [
                {
                    "titleId": "Fortnite",
                    "details": {
                        "productId": "BT5P2X999VH2",
                        "programs": ["F2P"]
                    }
                }
            ]
        });
        let entries = parse_gssv_titles_value(&json);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].title_id, "Fortnite");
        assert_eq!(entries[0].product_id, "BT5P2X999VH2");
    }

    #[test]
    fn normalizes_protocol_relative_ms_image_urls() {
        let u = normalize_ms_image_url(
            "//store-images.s-microsoft.com/image/apps.12345.jpg",
            300,
            450,
        );
        assert!(u.starts_with("https://store-images.s-microsoft.com/"));
        assert!(u.contains("w=300&h=450"));
    }

    #[test]
    fn prettifies_camel_case_title_slug() {
        assert_eq!(prettify_title_slug("ForzaHorizon5"), "Forza Horizon5");
        assert_eq!(prettify_title_slug("halo_infinite"), "halo infinite");
    }
}
