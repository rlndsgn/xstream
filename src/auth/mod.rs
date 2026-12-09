use crate::config::{LoginRegion, TokenStore, load_tokens, save_tokens};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{Duration, Utc};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::Path;
use tokio::time::sleep;
use tracing::{debug, info};

/// Microsoft Xbox TV/console public OAuth client ID used for Device Code login.
pub const XBOX_OAUTH_CLIENT_ID: &str = "1f907974-e22b-4810-a9de-d9647380c97e";
pub const XBOX_OAUTH_SCOPE: &str = "xboxlive.signin openid profile offline_access";

const DEVICE_CODE_URL: &str =
    "https://login.microsoftonline.com/consumers/oauth2/v2.0/devicecode";
const OAUTH_TOKEN_URL: &str = "https://login.microsoftonline.com/consumers/oauth2/v2.0/token";
const LIVE_OAUTH_TOKEN_URL: &str = "https://login.live.com/oauth20_token.srf";
const XCLOUD_TRANSFER_SCOPE: &str =
    "service::http://Passport.NET/purpose::PURPOSE_XBOX_CLOUD_CONSOLE_TRANSFER_TOKEN";
const XBL_USER_AUTH_URL: &str = "https://user.auth.xboxlive.com/user/authenticate";
const XSTS_AUTH_URL: &str = "https://xsts.auth.xboxlive.com/xsts/authorize";
const XHOME_LOGIN_URL: &str = "https://xhome.gssv-play-prod.xboxlive.com/v2/login/user";
const XCLOUD_GPU_LOGIN_URL: &str = "https://xgpuweb.gssv-play-prod.xboxlive.com/v2/login/user";
const XCLOUD_F2P_LOGIN_URL: &str = "https://xgpuwebf2p.gssv-play-prod.xboxlive.com/v2/login/user";

#[derive(Debug, Clone, Deserialize)]
pub struct DeviceCodeResponse {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    #[serde(default)]
    pub verification_uri_complete: Option<String>,
    pub expires_in: u64,
    #[serde(default = "default_poll_interval")]
    pub interval: u64,
    #[serde(default)]
    pub message: Option<String>,
}

fn default_poll_interval() -> u64 {
    5
}

#[derive(Debug, Deserialize)]
struct OAuthTokenSuccess {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    expires_in: i64,
}

#[derive(Debug, Deserialize)]
struct OAuthTokenError {
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

#[derive(Debug, Serialize)]
struct XblAuthRequest<'a> {
    #[serde(rename = "Properties")]
    properties: XblAuthProperties<'a>,
    #[serde(rename = "RelyingParty")]
    relying_party: &'a str,
    #[serde(rename = "TokenType")]
    token_type: &'a str,
}

#[derive(Debug, Serialize)]
struct XblAuthProperties<'a> {
    #[serde(rename = "AuthMethod")]
    auth_method: &'a str,
    #[serde(rename = "SiteName")]
    site_name: &'a str,
    #[serde(rename = "RpsTicket")]
    rps_ticket: String,
}

#[derive(Debug, Serialize)]
struct XstsRequest<'a> {
    #[serde(rename = "Properties")]
    properties: XstsProperties<'a>,
    #[serde(rename = "RelyingParty")]
    relying_party: &'a str,
    #[serde(rename = "TokenType")]
    token_type: &'a str,
}

#[derive(Debug, Serialize)]
struct XstsProperties<'a> {
    #[serde(rename = "SandboxId")]
    sandbox_id: &'a str,
    #[serde(rename = "UserTokens")]
    user_tokens: [&'a str; 1],
}

#[derive(Debug, Deserialize)]
struct XboxTokenResponse {
    #[serde(rename = "Token")]
    token: String,
    #[serde(rename = "DisplayClaims")]
    display_claims: Option<DisplayClaims>,
}

#[derive(Debug, Deserialize)]
struct DisplayClaims {
    #[serde(default)]
    xui: Vec<XuiClaim>,
}

#[derive(Debug, Deserialize)]
struct XuiClaim {
    uhs: Option<String>,
    #[serde(default)]
    gtg: Option<String>,
}

#[derive(Debug, Deserialize)]
struct XstsErrorResponse {
    #[serde(rename = "XErr")]
    xerr: Option<u64>,
    #[serde(rename = "Message")]
    message: Option<String>,
}

#[derive(Debug, Serialize)]
struct GssvLoginRequest<'a> {
    #[serde(rename = "offeringId")]
    offering_id: &'a str,
    token: &'a str,
}

#[derive(Debug, Deserialize)]
struct GssvLoginResponse {
    #[serde(rename = "gsToken")]
    gs_token: String,
    #[serde(rename = "durationInSeconds")]
    duration_in_seconds: i64,
    #[serde(default)]
    market: Option<String>,
    #[serde(rename = "offeringSettings")]
    offering_settings: OfferingSettings,
}

#[derive(Debug, Deserialize)]
struct OfferingSettings {
    #[serde(default)]
    regions: Vec<LoginRegion>,
}

/// Ready-to-use authenticated credentials for xHome signaling.
#[derive(Debug, Clone)]
pub struct XHomeCredentials {
    pub gs_token: String,
    pub base_uri: String,
    pub region_name: String,
    pub store: TokenStore,
}

/// Xbox Cloud Gaming entitlement tier detected for the signed-in Microsoft account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XCloudTier {
    /// Paid Xbox Game Pass Cloud Gaming (`xgpuweb` — full Game Pass cloud library).
    GamePass,
    /// Free-to-Play Xbox Cloud Gaming (`xgpuwebf2p` — free cloud titles such as Fortnite).
    FreeToPlay,
}

impl XCloudTier {
    pub fn offering_id(self) -> &'static str {
        match self {
            Self::GamePass => "xgpuweb",
            Self::FreeToPlay => "xgpuwebf2p",
        }
    }

    pub fn from_offering_id(id: &str) -> Self {
        if id.eq_ignore_ascii_case("xgpuweb") {
            Self::GamePass
        } else {
            Self::FreeToPlay
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::GamePass => "Game Pass Cloud",
            Self::FreeToPlay => "Free-to-Play Cloud",
        }
    }
}

/// Ready-to-use authenticated credentials for Xbox Cloud Gaming (`xCloud`).
#[derive(Debug, Clone)]
pub struct XCloudCredentials {
    pub gs_token: String,
    pub base_uri: String,
    pub region_name: String,
    pub fallback_regions: Vec<String>,
    pub tier: XCloudTier,
    /// Dedicated Free-to-Play (`xgpuwebf2p`) token + regional endpoint when available (used for
    /// F2P cloud games like Fortnite without an active Game Pass subscription).
    pub f2p_gs_token: Option<String>,
    pub f2p_base_uri: Option<String>,
    pub market: String,
    pub gamertag: Option<String>,
    /// Official Xbox Live Gamerpic URL (`GameDisplayPicRaw`) for the signed-in user.
    pub gamerpic_url: Option<String>,
    /// Saved MSA refresh token used to mint a short-lived MSAL console transfer token
    /// (`PURPOSE_XBOX_CLOUD_CONSOLE_TRANSFER_TOKEN`) when an xCloud blade enters `ReadyToConnect`.
    pub msa_refresh_token: Option<String>,
}

/// Combined boot-time capabilities discovered from a single Microsoft login.
#[derive(Debug, Clone)]
pub struct BootCapabilities {
    pub xhome: Option<XHomeCredentials>,
    pub xcloud: Option<XCloudCredentials>,
    pub gamertag: Option<String>,
    pub gamerpic_url: Option<String>,
    pub market: String,
}

/// Public Microsoft Device Code prompt displayed to the user (CLI or graphical Steam Deck screen).
#[derive(Debug, Clone)]
pub struct DeviceLoginPrompt {
    pub user_code: String,
    pub verification_uri: String,
    pub verification_uri_complete: Option<String>,
    pub message: Option<String>,
    pub expires_in: u64,
    inner: DeviceCodeResponse,
}

pub struct AuthClient {
    http: Client,
}

impl AuthClient {
    pub fn new() -> Result<Self> {
        let http = Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .build()
            .context("Failed to construct HTTP client")?;
        Ok(Self { http })
    }

    /// Step 1 of Device Code sign-in: requests a short user code + verification URL from Microsoft.
    pub async fn start_device_login(&self) -> Result<DeviceLoginPrompt> {
        let dc = self.request_device_code().await?;
        Ok(DeviceLoginPrompt {
            user_code: dc.user_code.clone(),
            verification_uri: dc.verification_uri.clone(),
            verification_uri_complete: dc.verification_uri_complete.clone(),
            message: dc.message.clone(),
            expires_in: dc.expires_in,
            inner: dc,
        })
    }

    /// Step 2 of Device Code sign-in: polls Microsoft until approved, exchanges XSTS/xHome tokens, and saves them.
    pub async fn finish_device_login(
        &self,
        prompt: &DeviceLoginPrompt,
        token_path: &Path,
    ) -> Result<TokenStore> {
        let msa = self.poll_device_code(&prompt.inner).await?;
        let refresh_token = msa
            .refresh_token
            .ok_or_else(|| anyhow!("OAuth response did not include a refresh_token"))?;

        let mut store = TokenStore {
            msa_access_token: msa.access_token,
            msa_refresh_token: refresh_token,
            msa_expires_at: Utc::now() + Duration::seconds(msa.expires_in),
            xhome_gs_token: None,
            xhome_expires_at: None,
            xhome_regions: Vec::new(),
            uhs: None,
            market: None,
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

        self.populate_all_gssv_tokens(&mut store).await?;
        save_tokens(token_path, &store)?;
        info!("Saved Xbox streaming tokens to {}", token_path.display());
        Ok(store)
    }

    /// Runs interactive Microsoft Device Code OAuth login (terminal mode) and exchanges tokens for xHome.
    pub async fn interactive_device_login(&self, token_path: &Path) -> Result<TokenStore> {
        let prompt = self.start_device_login().await?;

        println!();
        println!("=== Microsoft / Xbox Sign-In (Device Code) ===");
        if let Some(msg) = &prompt.message {
            println!("{msg}");
        } else {
            println!("1. Open:  {}", prompt.verification_uri);
            println!("2. Enter: {}", prompt.user_code);
        }
        if let Some(complete) = &prompt.verification_uri_complete {
            println!("Direct URL: {complete}");
        }
        println!("Waiting for sign-in (expires in {}s)...", prompt.expires_in);
        println!();

        self.finish_device_login(&prompt, token_path).await
    }

    /// Ensures valid xHome credentials using tiered silent re-authentication.
    pub async fn ensure_xhome_credentials(
        &self,
        token_path: &Path,
        preferred_region: Option<&str>,
    ) -> Result<XHomeCredentials> {
        let mut store = load_tokens(token_path)?.ok_or_else(|| {
            anyhow!(
                "No saved tokens at {}. Run `xstream login` first.",
                token_path.display()
            )
        })?;

        if !store.is_xhome_valid() {
            if !store.is_msa_valid() {
                info!("MSA access token expired; refreshing silently using refresh_token...");
                self.refresh_msa_token(&mut store).await?;
                save_tokens(token_path, &store)?;
            }
            info!("Exchanging Xbox Live / XSTS token for fresh xHome gsToken...");
            self.populate_xhome_tokens(&mut store).await?;
            save_tokens(token_path, &store)?;
        } else {
            debug!("Using cached xHome gsToken");
        }

        let region = store
            .select_region(preferred_region)
            .cloned()
            .ok_or_else(|| anyhow!("No xHome regions returned by Microsoft login endpoint"))?;

        let gs_token = store
            .xhome_gs_token
            .clone()
            .ok_or_else(|| anyhow!("Missing xhome_gs_token after token exchange"))?;

        Ok(XHomeCredentials {
            gs_token,
            base_uri: region.base_uri.trim_end_matches('/').to_string(),
            region_name: region.name,
            store,
        })
    }

    /// Ensures valid xCloud credentials (`xgpuweb` if entitled, otherwise `xgpuwebf2p`).
    pub async fn ensure_xcloud_credentials(
        &self,
        token_path: &Path,
        preferred_region: Option<&str>,
    ) -> Result<XCloudCredentials> {
        let caps = self
            .probe_boot_capabilities(token_path, preferred_region, true)
            .await?;
        caps.xcloud.ok_or_else(|| {
            anyhow!("Xbox Cloud Gaming is not available on this Microsoft account or region.")
        })
    }

    /// Probes both xHome (Remote Play) and xCloud (Game Pass / Free-to-Play) from the single
    /// saved Microsoft login. When `refresh_xcloud` is true, always validates/refreshes xCloud
    /// entitlement so subscription upgrades or cancellations take effect on every boot.
    pub async fn probe_boot_capabilities(
        &self,
        token_path: &Path,
        preferred_region: Option<&str>,
        refresh_xcloud: bool,
    ) -> Result<BootCapabilities> {
        let mut store = load_tokens(token_path)?.ok_or_else(|| {
            anyhow!(
                "No saved tokens at {}. Run `xstream login` first.",
                token_path.display()
            )
        })?;

        let need_xhome = !store.is_xhome_valid();
        let need_xcloud = refresh_xcloud || !store.is_xcloud_valid();
        let need_profile = store.gamertag.is_none() || store.gamerpic_url.is_none();

        if need_xhome || need_xcloud || need_profile {
            if !store.is_msa_valid() {
                info!("MSA access token expired; refreshing silently using refresh_token...");
                self.refresh_msa_token(&mut store).await?;
                save_tokens(token_path, &store)?;
            }

            let xbl = self.fetch_xbl_user_token(&mut store).await?;

            // Best-effort Gamertag + Xbox Gamerpic lookup via standard XSTS relying party so the
            // Cloud UI can render the user's real Xbox profile avatar without extra sign-in prompts.
            if need_profile
                && let Ok((gtg, pic)) = self.try_fetch_xbox_profile(&xbl.token).await
            {
                if gtg.is_some() {
                    store.gamertag = gtg;
                }
                if pic.is_some() {
                    store.gamerpic_url = pic;
                }
            }

            let xsts_token = self.fetch_gssv_xsts_token(&xbl.token).await?;

            if need_xhome {
                if let Err(err) = self.exchange_xhome_token(&xsts_token, &mut store).await {
                    debug!("xHome token exchange unavailable: {err:#}");
                }
            }
            if need_xcloud {
                match self.exchange_xcloud_token(&xsts_token, &mut store).await {
                    Ok(Some(tier)) => {
                        debug!("xCloud entitlement active: {}", tier.label());
                    }
                    Ok(None) => {
                        store.xcloud_gs_token = None;
                        store.xcloud_expires_at = None;
                        store.xcloud_regions.clear();
                        store.xcloud_offering = None;
                    }
                    Err(err) => {
                        debug!("xCloud probe error (non-fatal): {err:#}");
                    }
                }
            }

            save_tokens(token_path, &store)?;
        }

        let market = store
            .market
            .clone()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| "US".into());
        let gamertag = store.gamertag.clone();
        let gamerpic_url = store.gamerpic_url.clone();

        let xhome = if store.is_xhome_valid() {
            store.select_region(preferred_region).cloned().and_then(|region| {
                store.xhome_gs_token.clone().map(|gs_token| XHomeCredentials {
                    gs_token,
                    base_uri: region.base_uri.trim_end_matches('/').to_string(),
                    region_name: region.name,
                    store: store.clone(),
                })
            })
        } else {
            None
        };

        let xcloud = if store.is_xcloud_valid() || store.is_xcloud_f2p_valid() {
            let f2p_region = store.select_xcloud_f2p_region(preferred_region).cloned();
            let f2p_gs_token = store.xcloud_f2p_gs_token.clone();
            let f2p_base_uri = f2p_region
                .as_ref()
                .map(|r| r.base_uri.trim_end_matches('/').to_string());

            if store.is_xcloud_valid() {
                store
                    .select_xcloud_region(preferred_region)
                    .cloned()
                    .and_then(|region| {
                        let gs_token = store.xcloud_gs_token.clone()?;
                        let offering = store
                            .xcloud_offering
                            .as_deref()
                            .unwrap_or("xgpuwebf2p");
                        let fallback_regions: Vec<String> = store
                            .xcloud_regions
                            .iter()
                            .filter(|r| !r.name.eq_ignore_ascii_case(&region.name))
                            .map(|r| r.name.clone())
                            .collect();
                        Some(XCloudCredentials {
                            gs_token,
                            base_uri: region.base_uri.trim_end_matches('/').to_string(),
                            region_name: region.name,
                            fallback_regions,
                            tier: XCloudTier::from_offering_id(offering),
                            f2p_gs_token,
                            f2p_base_uri,
                            market: market.clone(),
                            gamertag: gamertag.clone(),
                            gamerpic_url: gamerpic_url.clone(),
                            msa_refresh_token: Some(store.msa_refresh_token.clone()),
                        })
                    })
            } else {
                f2p_region.and_then(|region| {
                    let gs_token = f2p_gs_token?;
                    let fallback_regions: Vec<String> = store
                        .xcloud_f2p_regions
                        .iter()
                        .filter(|r| !r.name.eq_ignore_ascii_case(&region.name))
                        .map(|r| r.name.clone())
                        .collect();
                    Some(XCloudCredentials {
                        gs_token,
                        base_uri: region.base_uri.trim_end_matches('/').to_string(),
                        region_name: region.name,
                        fallback_regions,
                        tier: XCloudTier::FreeToPlay,
                        f2p_gs_token: None,
                        f2p_base_uri: None,
                        market: market.clone(),
                        gamertag: gamertag.clone(),
                        gamerpic_url: gamerpic_url.clone(),
                        msa_refresh_token: Some(store.msa_refresh_token.clone()),
                    })
                })
            }
        } else {
            None
        };

        if xhome.is_none() && xcloud.is_none() {
            bail!(
                "Could not authenticate either Xbox Remote Play (xHome) or Xbox Cloud Gaming (xCloud) for this account."
            );
        }

        Ok(BootCapabilities {
            xhome,
            xcloud,
            gamertag,
            gamerpic_url,
            market,
        })
    }

    async fn request_device_code(&self) -> Result<DeviceCodeResponse> {
        let resp = self
            .http
            .post(DEVICE_CODE_URL)
            .form(&[
                ("client_id", XBOX_OAUTH_CLIENT_ID),
                ("scope", XBOX_OAUTH_SCOPE),
            ])
            .send()
            .await
            .context("Failed to request Microsoft device code")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("Device code request failed (HTTP {status}): {body}");
        }

        resp.json::<DeviceCodeResponse>()
            .await
            .context("Failed to decode device code response")
    }

    async fn poll_device_code(&self, dc: &DeviceCodeResponse) -> Result<OAuthTokenSuccess> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(dc.expires_in);
        let mut interval_secs = dc.interval.max(2);

        loop {
            if std::time::Instant::now() >= deadline {
                bail!("Device code expired before sign-in completed. Run `xstream login` again.");
            }

            sleep(std::time::Duration::from_secs(interval_secs)).await;

            let resp = self
                .http
                .post(OAUTH_TOKEN_URL)
                .form(&[
                    (
                        "grant_type",
                        "urn:ietf:params:oauth:grant-type:device_code",
                    ),
                    ("device_code", dc.device_code.as_str()),
                    ("client_id", XBOX_OAUTH_CLIENT_ID),
                ])
                .send()
                .await
                .context("Failed while polling Microsoft OAuth token endpoint")?;

            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();

            if status.is_success() {
                return serde_json::from_str::<OAuthTokenSuccess>(&body)
                    .with_context(|| format!("Failed to parse OAuth token response: {body}"));
            }

            if let Ok(err) = serde_json::from_str::<OAuthTokenError>(&body) {
                match err.error.as_str() {
                    "authorization_pending" => {
                        debug!("Waiting for user authorization...");
                        continue;
                    }
                    "slow_down" => {
                        interval_secs = (interval_secs + 5).min(30);
                        debug!("Server requested slow_down; poll interval now {interval_secs}s");
                        continue;
                    }
                    "expired_token" => {
                        bail!("Device code expired. Please run `xstream login` again.");
                    }
                    "authorization_declined" => {
                        bail!("Sign-in was declined by user.");
                    }
                    other => {
                        bail!(
                            "Microsoft OAuth error `{other}`: {}",
                            err.error_description.unwrap_or_default()
                        );
                    }
                }
            }

            bail!("Unexpected OAuth token HTTP {status}: {body}");
        }
    }

    /// Exchanges the saved MSA refresh token for a short-lived xCloud Console Transfer Token
    /// (LPT / MSAL `userToken`) required when an xCloud blade enters `ReadyToConnect`.
    pub async fn fetch_cloud_transfer_token(&self, msa_refresh_token: &str) -> Result<String> {
        let mut last_err = String::new();
        for url in [LIVE_OAUTH_TOKEN_URL, OAUTH_TOKEN_URL] {
            let resp = self
                .http
                .post(url)
                .form(&[
                    ("client_id", XBOX_OAUTH_CLIENT_ID),
                    ("grant_type", "refresh_token"),
                    ("refresh_token", msa_refresh_token),
                    ("scope", XCLOUD_TRANSFER_SCOPE),
                ])
                .timeout(std::time::Duration::from_secs(10))
                .send()
                .await;

            match resp {
                Ok(r) => {
                    let status = r.status();
                    let body = r.text().await.unwrap_or_default();
                    if status.is_success() {
                        if let Ok(tok) = serde_json::from_str::<OAuthTokenSuccess>(&body) {
                            if !tok.access_token.is_empty() {
                                return Ok(tok.access_token);
                            }
                        }
                    }
                    last_err = format!("{url} -> HTTP {status}: {body}");
                    debug!("xCloud transfer token attempt failed: {last_err}");
                }
                Err(e) => {
                    last_err = format!("{url} -> {e}");
                    debug!("xCloud transfer token transport error: {last_err}");
                }
            }
        }
        bail!("Failed to acquire xCloud console transfer token ({last_err})")
    }

    async fn refresh_msa_token(&self, store: &mut TokenStore) -> Result<()> {
        let resp = self
            .http
            .post(OAUTH_TOKEN_URL)
            .form(&[
                ("grant_type", "refresh_token"),
                ("refresh_token", store.msa_refresh_token.as_str()),
                ("client_id", XBOX_OAUTH_CLIENT_ID),
                ("scope", XBOX_OAUTH_SCOPE),
            ])
            .send()
            .await
            .context("Failed to refresh MSA token")?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "Failed to refresh MSA token (HTTP {status}): {body}. Try running `xstream login --force`."
            );
        }

        let token: OAuthTokenSuccess = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse refreshed MSA token: {body}"))?;
        store.msa_access_token = token.access_token;
        if let Some(rotated_refresh) = token.refresh_token {
            store.msa_refresh_token = rotated_refresh;
        }
        store.msa_expires_at = Utc::now() + Duration::seconds(token.expires_in);
        Ok(())
    }

    async fn fetch_xbl_user_token(&self, store: &mut TokenStore) -> Result<XboxTokenResponse> {
        let xbl_req = XblAuthRequest {
            properties: XblAuthProperties {
                auth_method: "RPS",
                site_name: "user.auth.xboxlive.com",
                rps_ticket: format!("d={}", store.msa_access_token),
            },
            relying_party: "http://auth.xboxlive.com",
            token_type: "JWT",
        };

        let xbl_resp = self
            .http
            .post(XBL_USER_AUTH_URL)
            .header("x-xbl-contract-version", "1")
            .json(&xbl_req)
            .send()
            .await
            .context("Failed calling Xbox Live user/authenticate")?;

        let status = xbl_resp.status();
        let body = xbl_resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("Xbox Live user authentication failed (HTTP {status}): {body}");
        }
        let xbl: XboxTokenResponse = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse XBL user token response: {body}"))?;

        if let Some(claim) = xbl.display_claims.as_ref().and_then(|c| c.xui.first()) {
            if let Some(uhs) = &claim.uhs {
                store.uhs = Some(uhs.clone());
            }
            if let Some(gtg) = &claim.gtg {
                store.gamertag = Some(gtg.clone());
            }
        }
        Ok(xbl)
    }

    async fn try_fetch_xbox_profile(
        &self,
        xbl_token: &str,
    ) -> Result<(Option<String>, Option<String>)> {
        let xsts_req = XstsRequest {
            properties: XstsProperties {
                sandbox_id: "RETAIL",
                user_tokens: [xbl_token],
            },
            relying_party: "http://xboxlive.com",
            token_type: "JWT",
        };
        let resp = self
            .http
            .post(XSTS_AUTH_URL)
            .header("x-xbl-contract-version", "1")
            .timeout(std::time::Duration::from_secs(4))
            .json(&xsts_req)
            .send()
            .await?;
        if !resp.status().is_success() {
            return Ok((None, None));
        }
        let xsts: XboxTokenResponse = resp.json().await?;
        let claim = xsts.display_claims.and_then(|c| c.xui.into_iter().next());
        let gtg = claim.as_ref().and_then(|x| x.gtg.clone());
        let uhs = claim.as_ref().and_then(|x| x.uhs.clone());

        let mut gamerpic_url = None;
        if let Some(uhs) = uhs {
            let auth_hdr = format!("XBL3.0 x={uhs};{}", xsts.token);
            if let Ok(prof_resp) = self
                .http
                .get("https://profile.xboxlive.com/users/me/profile/settings?settings=GameDisplayPicRaw")
                .header("Authorization", auth_hdr)
                .header("x-xbl-contract-version", "2")
                .header("Accept", "application/json")
                .timeout(std::time::Duration::from_secs(4))
                .send()
                .await
                && prof_resp.status().is_success()
                && let Ok(val) = prof_resp.json::<serde_json::Value>().await
                && let Some(settings) = val
                    .pointer("/profileUsers/0/settings")
                    .and_then(|v| v.as_array())
            {
                for s in settings {
                    if s.get("id").and_then(|v| v.as_str()) == Some("GameDisplayPicRaw")
                        && let Some(raw) = s.get("value").and_then(|v| v.as_str())
                        && !raw.trim().is_empty()
                    {
                        let mut url = raw.trim().replace("http://", "https://");
                        if url.contains("images-eds") && !url.contains("w=") {
                            let sep = if url.contains('?') { '&' } else { '?' };
                            url.push_str(&format!("{sep}w=128&h=128"));
                        }
                        gamerpic_url = Some(url);
                        break;
                    }
                }
            }
        }
        Ok((gtg, gamerpic_url))
    }

    async fn fetch_gssv_xsts_token(&self, xbl_token: &str) -> Result<String> {
        let xsts_req = XstsRequest {
            properties: XstsProperties {
                sandbox_id: "RETAIL",
                user_tokens: [xbl_token],
            },
            relying_party: "http://gssv.xboxlive.com/",
            token_type: "JWT",
        };

        let xsts_resp = self
            .http
            .post(XSTS_AUTH_URL)
            .header("x-xbl-contract-version", "1")
            .json(&xsts_req)
            .send()
            .await
            .context("Failed calling XSTS authorize")?;

        let status = xsts_resp.status();
        let body = xsts_resp.text().await.unwrap_or_default();
        if !status.is_success() {
            if let Ok(err) = serde_json::from_str::<XstsErrorResponse>(&body) {
                let hint = match err.xerr {
                    Some(2148916233) => " (Account has no Xbox Live profile)",
                    Some(2148916235) => " (Xbox Live unavailable in this region)",
                    Some(2148916238) => " (Child account requires family group consent)",
                    _ => "",
                };
                bail!(
                    "XSTS authorization failed (HTTP {status}, XErr={:?}{hint}): {}",
                    err.xerr,
                    err.message.unwrap_or(body)
                );
            }
            bail!("XSTS authorization failed (HTTP {status}): {body}");
        }

        let xsts: XboxTokenResponse = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse XSTS token response: {body}"))?;
        Ok(xsts.token)
    }

    async fn exchange_xhome_token(&self, xsts_token: &str, store: &mut TokenStore) -> Result<()> {
        let gssv_req = GssvLoginRequest {
            offering_id: "xhome",
            token: xsts_token,
        };

        let gssv_resp = self
            .http
            .post(XHOME_LOGIN_URL)
            .header("x-gssv-client", "XboxComBrowser")
            .header("Cache-Control", "no-store, must-revalidate, no-cache")
            .json(&gssv_req)
            .send()
            .await
            .context("Failed calling xHome /v2/login/user")?;

        let status = gssv_resp.status();
        let body = gssv_resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("xHome login failed (HTTP {status}): {body}");
        }

        let gssv: GssvLoginResponse = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse xHome login response: {body}"))?;

        store.xhome_gs_token = Some(gssv.gs_token);
        store.xhome_expires_at = Some(Utc::now() + Duration::seconds(gssv.duration_in_seconds));
        store.xhome_regions = gssv.offering_settings.regions;
        if let Some(m) = gssv.market {
            store.market = Some(m);
        }
        Ok(())
    }

    /// Exchanges XSTS token for both `xgpuweb` (Game Pass / Owned) and `xgpuwebf2p` (Free-to-Play).
    async fn exchange_xcloud_token(
        &self,
        xsts_token: &str,
        store: &mut TokenStore,
    ) -> Result<Option<XCloudTier>> {
        store.xcloud_gs_token = None;
        store.xcloud_expires_at = None;
        store.xcloud_regions.clear();
        store.xcloud_offering = None;
        store.xcloud_f2p_gs_token = None;
        store.xcloud_f2p_expires_at = None;
        store.xcloud_f2p_regions.clear();

        let (gpu_res, f2p_res) = tokio::join!(
            self.request_gssv_offering(XCloudTier::GamePass, XCLOUD_GPU_LOGIN_URL, xsts_token),
            self.request_gssv_offering(XCloudTier::FreeToPlay, XCLOUD_F2P_LOGIN_URL, xsts_token),
        );

        if let Some(gssv) = f2p_res {
            store.xcloud_f2p_gs_token = Some(gssv.gs_token.clone());
            store.xcloud_f2p_expires_at =
                Some(Utc::now() + Duration::seconds(gssv.duration_in_seconds));
            store.xcloud_f2p_regions = gssv.offering_settings.regions.clone();
            if store.market.is_none()
                && let Some(ref m) = gssv.market
            {
                store.market = Some(m.clone());
            }
        }

        if let Some(gssv) = gpu_res {
            store.xcloud_gs_token = Some(gssv.gs_token);
            store.xcloud_expires_at =
                Some(Utc::now() + Duration::seconds(gssv.duration_in_seconds));
            store.xcloud_regions = gssv.offering_settings.regions;
            store.xcloud_offering = Some(XCloudTier::GamePass.offering_id().to_string());
            if store.market.is_none()
                && let Some(m) = gssv.market
            {
                store.market = Some(m);
            }
            return Ok(Some(XCloudTier::GamePass));
        }

        if store.is_xcloud_f2p_valid() {
            store.xcloud_gs_token = store.xcloud_f2p_gs_token.clone();
            store.xcloud_expires_at = store.xcloud_f2p_expires_at;
            store.xcloud_regions = store.xcloud_f2p_regions.clone();
            store.xcloud_offering = Some(XCloudTier::FreeToPlay.offering_id().to_string());
            return Ok(Some(XCloudTier::FreeToPlay));
        }

        Ok(None)
    }

    async fn request_gssv_offering(
        &self,
        tier: XCloudTier,
        url: &str,
        xsts_token: &str,
    ) -> Option<GssvLoginResponse> {
        let gssv_req = GssvLoginRequest {
            offering_id: tier.offering_id(),
            token: xsts_token,
        };
        let resp = self
            .http
            .post(url)
            .header("x-gssv-client", "XboxComBrowser")
            .header("Cache-Control", "no-store, must-revalidate, no-cache")
            .timeout(std::time::Duration::from_secs(5))
            .json(&gssv_req)
            .send()
            .await
            .ok()?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            debug!(
                "xCloud offering `{}` rejected (HTTP {status}): {}",
                tier.offering_id(),
                body.chars().take(180).collect::<String>()
            );
            return None;
        }
        let gssv: GssvLoginResponse = serde_json::from_str(&body).ok()?;
        if gssv.gs_token.is_empty() || gssv.offering_settings.regions.is_empty() {
            return None;
        }
        Some(gssv)
    }

    async fn populate_xhome_tokens(&self, store: &mut TokenStore) -> Result<()> {
        let xbl = self.fetch_xbl_user_token(store).await?;
        let xsts_token = self.fetch_gssv_xsts_token(&xbl.token).await?;
        self.exchange_xhome_token(&xsts_token, store).await
    }

    async fn populate_all_gssv_tokens(&self, store: &mut TokenStore) -> Result<()> {
        let xbl = self.fetch_xbl_user_token(store).await?;
        if (store.gamertag.is_none() || store.gamerpic_url.is_none())
            && let Ok((gtg, pic)) = self.try_fetch_xbox_profile(&xbl.token).await
        {
            if gtg.is_some() {
                store.gamertag = gtg;
            }
            if pic.is_some() {
                store.gamerpic_url = pic;
            }
        }
        let xsts_token = self.fetch_gssv_xsts_token(&xbl.token).await?;
        let xhome_res = self.exchange_xhome_token(&xsts_token, store).await;
        let xcloud_res = self.exchange_xcloud_token(&xsts_token, store).await;
        if xhome_res.is_err() && matches!(xcloud_res, Ok(None) | Err(_)) {
            return xhome_res;
        }
        Ok(())
    }
}
