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
const XBL_USER_AUTH_URL: &str = "https://user.auth.xboxlive.com/user/authenticate";
const XSTS_AUTH_URL: &str = "https://xsts.auth.xboxlive.com/xsts/authorize";
const XHOME_LOGIN_URL: &str = "https://xhome.gssv-play-prod.xboxlive.com/v2/login/user";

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
        };

        self.populate_xhome_tokens(&mut store).await?;
        save_tokens(token_path, &store)?;
        info!("Saved xHome tokens to {}", token_path.display());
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
                "No saved tokens at {}. Run `xboxstream login` first.",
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
                bail!("Device code expired before sign-in completed. Run `xboxstream login` again.");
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
                        bail!("Device code expired. Please run `xboxstream login` again.");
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
                "Failed to refresh MSA token (HTTP {status}): {body}. Try running `xboxstream login --force`."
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

    async fn populate_xhome_tokens(&self, store: &mut TokenStore) -> Result<()> {
        // Step 1: MSA access token -> Xbox Live user token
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

        if let Some(uhs) = xbl
            .display_claims
            .as_ref()
            .and_then(|c| c.xui.first())
            .and_then(|x| x.uhs.clone())
        {
            store.uhs = Some(uhs);
        }

        // Step 2: XBL user token -> XSTS token scoped to http://gssv.xboxlive.com/
        let xsts_req = XstsRequest {
            properties: XstsProperties {
                sandbox_id: "RETAIL",
                user_tokens: [&xbl.token],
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

        // Step 3: XSTS token -> xHome GSSV gsToken + regional base URIs
        let gssv_req = GssvLoginRequest {
            offering_id: "xhome",
            token: &xsts.token,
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
        store.market = gssv.market;
        Ok(())
    }
}
