pub mod wake;

use anyhow::{Context, Result, anyhow, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{Duration, Instant};
use tokio::time::sleep;
use tracing::{debug, info, warn};

/// Target stream resolution profile advertised in `X-MS-Device-Info` and control messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionProfile {
    P1080,
    P1440,
}

impl ResolutionProfile {
    pub fn dimensions(self) -> (u32, u32) {
        match self {
            Self::P1080 => (1920, 1080),
            Self::P1440 => (2560, 1440),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::P1080 => "1080p",
            Self::P1440 => "1440p",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConsoleListResponse {
    #[serde(rename = "totalItems", default)]
    pub total_items: usize,
    #[serde(default)]
    pub results: Vec<RemoteConsole>,
    #[serde(rename = "continuationToken")]
    pub continuation_token: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RemoteConsole {
    #[serde(rename = "deviceName")]
    pub device_name: String,
    #[serde(rename = "serverId")]
    pub server_id: String,
    #[serde(rename = "powerState")]
    pub power_state: String,
    #[serde(rename = "consoleType")]
    pub console_type: String,
    #[serde(rename = "playPath", default)]
    pub play_path: String,
    #[serde(rename = "outOfHomeWarning", default)]
    pub out_of_home_warning: bool,
    #[serde(rename = "wirelessWarning", default)]
    pub wireless_warning: bool,
    #[serde(rename = "isDevKit", default)]
    pub is_dev_kit: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SessionStartResponse {
    #[serde(rename = "sessionId", default)]
    pub session_id: String,
    #[serde(rename = "sessionPath")]
    pub session_path: String,
    #[serde(default)]
    pub state: String,
    #[serde(rename = "queueConfig", default)]
    pub queue_config: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SessionStateResponse {
    pub state: String,
    #[serde(rename = "detailedSessionState", default)]
    pub detailed_session_state: i64,
    #[serde(rename = "errorDetails")]
    pub error_details: Option<SessionErrorDetails>,
    #[serde(rename = "waitingTimes")]
    pub waiting_times: Option<SessionWaitingTimes>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct SessionWaitingTimes {
    #[serde(rename = "estimatedProvisioningTimeInSeconds", default)]
    pub estimated_provisioning_s: Option<u64>,
    #[serde(rename = "estimatedTotalWaitTimeInSeconds", default)]
    pub estimated_total_wait_s: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SessionErrorDetails {
    pub code: Option<String>,
    pub message: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SdpExchangeResult {
    pub answer_sdp: String,
    pub control_version: Option<u32>,
    pub input_version: Option<u32>,
    pub message_version: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutboundIceCandidate {
    pub candidate: String,
    #[serde(rename = "sdpMLineIndex")]
    pub sdp_m_line_index: u32,
    #[serde(rename = "sdpMid")]
    pub sdp_mid: String,
    #[serde(rename = "usernameFragment", skip_serializing_if = "Option::is_none")]
    pub username_fragment: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteIceCandidate {
    pub candidate: String,
    pub sdp_mid: String,
    pub sdp_m_line_index: u32,
}

#[derive(Debug, Serialize)]
struct StartHomeSessionBody<'a> {
    #[serde(rename = "clientSessionId")]
    client_session_id: &'a str,
    #[serde(rename = "titleId")]
    title_id: &'a str,
    #[serde(rename = "systemUpdateGroup")]
    system_update_group: &'a str,
    settings: StartStreamSettings<'a>,
    #[serde(rename = "serverId")]
    server_id: &'a str,
    #[serde(rename = "fallbackRegionNames")]
    fallback_region_names: Vec<String>,
}

#[derive(Debug, Serialize)]
struct StartStreamSettings<'a> {
    #[serde(rename = "nanoVersion")]
    nano_version: &'a str,
    #[serde(rename = "enableOptionalDataCollection")]
    enable_optional_data_collection: bool,
    #[serde(rename = "enableTextToSpeech")]
    enable_text_to_speech: bool,
    #[serde(rename = "highContrast")]
    high_contrast: u32,
    locale: &'a str,
    #[serde(rename = "useIceConnection")]
    use_ice_connection: bool,
    #[serde(rename = "timezoneOffsetMinutes")]
    timezone_offset_minutes: i32,
    #[serde(rename = "sdkType")]
    sdk_type: &'a str,
    #[serde(rename = "osName")]
    os_name: &'a str,
}

#[derive(Debug, Serialize)]
struct SdpOfferBody<'a> {
    #[serde(rename = "messageType")]
    message_type: &'a str,
    sdp: &'a str,
    #[serde(rename = "requestId")]
    request_id: &'a str,
    configuration: SdpChannelConfig<'a>,
}

#[derive(Debug, Serialize)]
struct SdpChannelConfig<'a> {
    #[serde(rename = "chatConfiguration")]
    chat_configuration: ChatConfig<'a>,
    chat: VersionRange,
    control: VersionRange,
    input: VersionRange,
    message: VersionRange,
    reliableinput: VersionRange,
    unreliableinput: VersionRange,
}

#[derive(Debug, Serialize)]
struct ChatConfig<'a> {
    #[serde(rename = "bytesPerSample")]
    bytes_per_sample: u32,
    #[serde(rename = "expectedClipDurationMs")]
    expected_clip_duration_ms: u32,
    format: AudioFormat<'a>,
    #[serde(rename = "numChannels")]
    num_channels: u32,
    #[serde(rename = "sampleFrequencyHz")]
    sample_frequency_hz: u32,
}

#[derive(Debug, Serialize)]
struct AudioFormat<'a> {
    codec: &'a str,
    container: &'a str,
}

#[derive(Debug, Serialize)]
struct VersionRange {
    #[serde(rename = "minVersion")]
    min_version: u32,
    #[serde(rename = "maxVersion")]
    max_version: u32,
}

#[derive(Debug, Serialize)]
struct IceOfferBody<'a> {
    #[serde(rename = "messageType")]
    message_type: &'a str,
    candidate: Vec<String>,
}

/// REST signaling client for Microsoft xHome (`*.core.gssv-play-prodxhome.xboxlive.com`).
#[derive(Clone)]
pub struct XHomeClient {
    http: Client,
    base_uri: String,
    gs_token: String,
    device_info: String,
}

impl XHomeClient {
    pub fn new(base_uri: String, gs_token: String, resolution: ResolutionProfile) -> Result<Self> {
        let http = Client::builder()
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .build()
            .context("Failed to construct xHome HTTP client")?;
        Ok(Self {
            http,
            base_uri: base_uri.trim_end_matches('/').to_string(),
            gs_token,
            device_info: build_device_info_header(resolution),
        })
    }

    fn endpoint(&self, path: &str) -> String {
        let clean = path.trim_start_matches('/');
        format!("{}/{clean}", self.base_uri)
    }

    fn apply_headers(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        req.header("Accept", "application/json")
            .header("Content-Type", "application/json")
            .header("X-Gssv-Client", "XboxComBrowser")
            .header("X-MS-Device-Info", &self.device_info)
            .header("Authorization", format!("Bearer {}", self.gs_token))
    }

    /// Queries `/v6/servers/home` for all paired Xbox consoles on the signed-in account.
    pub async fn list_consoles(&self) -> Result<Vec<RemoteConsole>> {
        let url = self.endpoint("/v6/servers/home");
        let resp = self
            .apply_headers(self.http.get(&url))
            .send()
            .await
            .with_context(|| format!("GET {url} failed"))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("GET /v6/servers/home failed (HTTP {status}): {body}");
        }

        let parsed: ConsoleListResponse = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse console list JSON: {body}"))?;
        Ok(parsed.results)
    }

    /// Starts an xHome streaming session via `POST /v5/sessions/home/play`.
    pub async fn start_session(
        &self,
        server_id: &str,
        locale: &str,
    ) -> Result<SessionStartResponse> {
        let url = self.endpoint("/v5/sessions/home/play");
        let payload = StartHomeSessionBody {
            client_session_id: "",
            title_id: "",
            system_update_group: "",
            settings: StartStreamSettings {
                nano_version: "V3;WebrtcTransport.dll",
                enable_optional_data_collection: false,
                enable_text_to_speech: false,
                high_contrast: 0,
                locale,
                use_ice_connection: false,
                timezone_offset_minutes: 0,
                sdk_type: "web",
                os_name: "windows",
            },
            server_id,
            fallback_region_names: Vec::new(),
        };

        let resp = self
            .apply_headers(self.http.post(&url))
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST /v5/sessions/home/play failed (HTTP {status}): {body}");
        }

        let parsed: SessionStartResponse = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse session start response: {body}"))?;
        info!(
            "xHome session started: id={} path={} state={}",
            parsed.session_id, parsed.session_path, parsed.state
        );
        Ok(parsed)
    }

    /// Starts an Xbox Cloud Gaming (`xCloud`) session via `POST /v5/sessions/cloud/play`.
    pub async fn start_cloud_session(
        &self,
        title_id: &str,
        locale: &str,
        fallback_regions: &[String],
    ) -> Result<SessionStartResponse> {
        let url = self.endpoint("/v5/sessions/cloud/play");
        let payload = StartHomeSessionBody {
            client_session_id: "",
            title_id,
            system_update_group: "",
            settings: StartStreamSettings {
                nano_version: "V3;WebrtcTransport.dll",
                enable_optional_data_collection: false,
                enable_text_to_speech: false,
                high_contrast: 0,
                locale,
                use_ice_connection: false,
                timezone_offset_minutes: 0,
                sdk_type: "web",
                os_name: "windows",
            },
            server_id: "",
            fallback_region_names: fallback_regions.to_vec(),
        };

        let resp = self
            .apply_headers(self.http.post(&url))
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST /v5/sessions/cloud/play failed (HTTP {status}): {body}");
        }

        let mut parsed: SessionStartResponse = serde_json::from_str(&body)
            .with_context(|| format!("Failed to parse xCloud session start response: {body}"))?;
        if parsed.session_id.is_empty() {
            parsed.session_id = parsed
                .session_path
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or("")
                .to_string();
        }
        info!(
            "xCloud session started: title={} id={} path={} state={} queued={}",
            title_id,
            parsed.session_id,
            parsed.session_path,
            if parsed.state.is_empty() {
                "Provisioning"
            } else {
                parsed.state.as_str()
            },
            parsed.queue_config.is_some()
        );
        Ok(parsed)
    }

    /// Finalizes xCloud blade authorization when `GET /{session_path}/state` returns
    /// `ReadyToConnect` by sending `POST /{session_path}/connect` with a short-lived MSAL
    /// console transfer token (`PURPOSE_XBOX_CLOUD_CONSOLE_TRANSFER_TOKEN`).
    pub async fn connect_cloud_session(&self, session_path: &str, user_token: &str) -> Result<()> {
        let url = self.endpoint(&format!("{}/connect", session_path.trim_end_matches('/')));
        let payload = serde_json::json!({
            "userToken": user_token,
        });
        let resp = self
            .apply_headers(self.http.post(&url))
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST /connect failed (HTTP {status}): {body}");
        }
        info!("xCloud session /connect accepted (HTTP {status})");
        Ok(())
    }

    /// Best-effort fetch of estimated queue wait time in seconds via `GET /v1/waittime/{title_id}`.
    pub async fn get_cloud_wait_time(&self, title_id: &str) -> Result<Option<u64>> {
        let url = self.endpoint(&format!("/v1/waittime/{title_id}"));
        let resp = self
            .apply_headers(self.http.get(&url))
            .timeout(Duration::from_secs(4))
            .send()
            .await?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let val: Value = resp.json().await?;
        let secs = val
            .get("estimatedTotalWaitTimeInSeconds")
            .or_else(|| val.get("estimatedAllocationTimeInSeconds"))
            .and_then(|v| v.as_u64());
        Ok(secs)
    }

    /// Polls `GET /{session_path}/state` until the console/blade reaches `Provisioned` or `ReadyToConnect`.
    pub async fn wait_until_ready(
        &self,
        session_path: &str,
        timeout: Duration,
    ) -> Result<SessionStateResponse> {
        self.wait_until_ready_with_progress(session_path, timeout, |_| {})
            .await
    }

    /// Polls `GET /{session_path}/state` with live progress callbacks (for cloud blade queue ETAs).
    /// Returns when state reaches `Provisioned` or `ReadyToConnect`.
    pub async fn wait_until_ready_with_progress(
        &self,
        session_path: &str,
        timeout: Duration,
        on_progress: impl FnMut(&SessionStateResponse),
    ) -> Result<SessionStateResponse> {
        self.poll_session_state(session_path, timeout, true, on_progress)
            .await
    }

    /// Polls `GET /{session_path}/state` until `Provisioned` (ignoring `ReadyToConnect` after
    /// `POST /connect` has already been sent for an xCloud session).
    pub async fn wait_until_provisioned_with_progress(
        &self,
        session_path: &str,
        timeout: Duration,
        on_progress: impl FnMut(&SessionStateResponse),
    ) -> Result<SessionStateResponse> {
        self.poll_session_state(session_path, timeout, false, on_progress)
            .await
    }

    async fn poll_session_state(
        &self,
        session_path: &str,
        timeout: Duration,
        stop_on_ready_to_connect: bool,
        mut on_progress: impl FnMut(&SessionStateResponse),
    ) -> Result<SessionStateResponse> {
        let url = self.endpoint(&format!("{}/state", session_path.trim_end_matches('/')));
        let deadline = Instant::now() + timeout;

        loop {
            let resp = self
                .apply_headers(self.http.get(&url))
                .send()
                .await
                .with_context(|| format!("GET {url} failed"))?;

            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("GET session state failed (HTTP {status}): {body}");
            }

            let state: SessionStateResponse = serde_json::from_str(&body)
                .with_context(|| format!("Failed to parse session state JSON: {body}"))?;

            debug!(
                "Session state: {} (detailed={})",
                state.state, state.detailed_session_state
            );
            on_progress(&state);

            match state.state.as_str() {
                "Provisioned" => return Ok(state),
                "ReadyToConnect" if stop_on_ready_to_connect => return Ok(state),
                "Failed" => {
                    let code = state
                        .error_details
                        .as_ref()
                        .and_then(|e| e.code.as_deref())
                        .unwrap_or("Unknown");
                    let msg = state
                        .error_details
                        .as_ref()
                        .and_then(|e| e.message.as_deref())
                        .unwrap_or("No message");
                    bail!("Session failed during provisioning: [{code}] {msg}");
                }
                _ => {}
            }

            if Instant::now() >= deadline {
                bail!(
                    "Timed out waiting for session to provision (last state: {})",
                    state.state
                );
            }

            let poll_delay = if state.state.eq_ignore_ascii_case("WaitingForResources") {
                Duration::from_secs(2)
            } else {
                Duration::from_millis(500)
            };
            sleep(poll_delay).await;
        }
    }

    /// Optional diagnostic fetch of `GET /{session_path}/configuration`.
    pub async fn get_configuration(&self, session_path: &str) -> Result<Option<Value>> {
        let url = self.endpoint(&format!(
            "{}/configuration",
            session_path.trim_end_matches('/')
        ));
        let resp = self
            .apply_headers(self.http.get(&url))
            .send()
            .await
            .with_context(|| format!("GET {url} failed"))?;

        if resp.status().as_u16() == 204 || !resp.status().is_success() {
            return Ok(None);
        }
        let body = resp.text().await.unwrap_or_default();
        if body.is_empty() {
            return Ok(None);
        }
        Ok(serde_json::from_str(&body).ok())
    }

    /// Posts local SDP Offer and polls `GET /{session_path}/sdp` until the console returns its Answer.
    pub async fn exchange_sdp(
        &self,
        session_path: &str,
        local_sdp: &str,
    ) -> Result<SdpExchangeResult> {
        let url = self.endpoint(&format!("{}/sdp", session_path.trim_end_matches('/')));
        let body = SdpOfferBody {
            message_type: "offer",
            sdp: local_sdp,
            request_id: "1",
            configuration: SdpChannelConfig {
                chat_configuration: ChatConfig {
                    bytes_per_sample: 2,
                    expected_clip_duration_ms: 20,
                    format: AudioFormat {
                        codec: "opus",
                        container: "webm",
                    },
                    num_channels: 1,
                    sample_frequency_hz: 24000,
                },
                chat: VersionRange {
                    min_version: 1,
                    max_version: 1,
                },
                control: VersionRange {
                    min_version: 1,
                    max_version: 3,
                },
                input: VersionRange {
                    min_version: 1,
                    max_version: 9,
                },
                message: VersionRange {
                    min_version: 1,
                    max_version: 1,
                },
                reliableinput: VersionRange {
                    min_version: 9,
                    max_version: 9,
                },
                unreliableinput: VersionRange {
                    min_version: 9,
                    max_version: 9,
                },
            },
        };

        let resp = self
            .apply_headers(self.http.post(&url))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST /sdp failed (HTTP {status}): {text}");
        }

        if status.as_u16() != 204 && !text.trim().is_empty()
            && let Some(parsed) = parse_sdp_exchange_envelope(&text)?
        {
            return Ok(parsed);
        }

        // Poll GET /sdp until the console publishes the SDP answer
        for attempt in 1..=60 {
            sleep(Duration::from_millis(400)).await;
            let poll = self
                .apply_headers(self.http.get(&url))
                .send()
                .await
                .with_context(|| format!("GET {url} failed (attempt {attempt})"))?;

            let pstatus = poll.status();
            if pstatus.as_u16() == 204 {
                continue;
            }
            let ptext = poll.text().await.unwrap_or_default();
            if !pstatus.is_success() {
                bail!("GET /sdp failed (HTTP {pstatus}): {ptext}");
            }
            if ptext.trim().is_empty() {
                continue;
            }
            if let Some(parsed) = parse_sdp_exchange_envelope(&ptext)? {
                return Ok(parsed);
            }
        }

        bail!("Timed out waiting for remote SDP answer from Xbox")
    }

    /// Posts local ICE candidates using Microsoft's exact `xHome` wire format:
    /// `{"messageType":"iceCandidate","candidate":["<json-string>", ..., "<end-of-candidates-json-string>"]}`
    /// and polls `GET /{session_path}/ice` for remote Xbox candidates.
    pub async fn exchange_ice(
        &self,
        session_path: &str,
        local_candidates: &[OutboundIceCandidate],
        end_of_candidates_mid: &str,
    ) -> Result<Vec<RemoteIceCandidate>> {
        let url = self.endpoint(&format!("{}/ice", session_path.trim_end_matches('/')));

        let mut encoded = Vec::with_capacity(local_candidates.len() + 1);
        for cand in local_candidates {
            encoded.push(
                serde_json::to_string(cand)
                    .context("Failed to stringify outbound ICE candidate")?,
            );
        }
        encoded.push(
            serde_json::json!({
                "candidate": "a=end-of-candidates",
                "sdpMid": end_of_candidates_mid,
                "sdpMLineIndex": 0,
            })
            .to_string(),
        );

        let payload = IceOfferBody {
            message_type: "iceCandidate",
            candidate: encoded,
        };
        debug!("POST /ice payload: {}", serde_json::to_string(&payload).unwrap_or_default());

        let resp = self
            .apply_headers(self.http.post(&url))
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST /ice failed (HTTP {status}): {text}");
        }

        for attempt in 1..=30 {
            sleep(Duration::from_millis(500)).await;
            let poll = self
                .apply_headers(self.http.get(&url))
                .send()
                .await
                .with_context(|| format!("GET {url} failed (attempt {attempt})"))?;

            let pstatus = poll.status();
            if pstatus.as_u16() == 204 {
                continue;
            }
            let ptext = poll.text().await.unwrap_or_default();
            if !pstatus.is_success() {
                bail!("GET /ice failed (HTTP {pstatus}): {ptext}");
            }
            if ptext.trim().is_empty() {
                continue;
            }
            if let Some(cands) = parse_ice_exchange_envelope(&ptext)? {
                return Ok(cands);
            }
        }

        warn!("No remote ICE candidates returned by GET /ice after polling; continuing with SDP-embedded candidates if any");
        Ok(Vec::new())
    }

    /// Sends session keepalive pulse (`POST /{session_path}/keepalive`).
    pub async fn send_keepalive(&self, session_path: &str) -> Result<()> {
        let url = self.endpoint(&format!(
            "{}/keepalive",
            session_path.trim_end_matches('/')
        ));
        let resp = self
            .apply_headers(self.http.post(&url))
            .body("{}")
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("Keepalive failed (HTTP {status}): {text}");
        }
        Ok(())
    }

    /// Terminates the active session (`DELETE /{session_path}`) cleanly so the console exits Remote Play.
    pub async fn stop_session(&self, session_path: &str) -> Result<()> {
        let url = self.endpoint(session_path);
        let resp = self
            .apply_headers(self.http.delete(&url))
            .send()
            .await
            .with_context(|| format!("DELETE {url} failed"))?;
        debug!("DELETE {url} -> HTTP {}", resp.status());
        Ok(())
    }
}

/// Builds the `X-MS-Device-Info` header JSON required by Microsoft's xHome signaling endpoints
/// to unlock full 1080p/1440p desktop stream profiles.
pub fn build_device_info_header(resolution: ResolutionProfile) -> String {
    let (w, h) = resolution.dimensions();
    serde_json::json!({
        "appInfo": {
            "env": {
                "clientAppId": "www.xbox.com",
                "clientAppType": "browser",
                "clientAppVersion": "21.1.98",
                "clientSdkVersion": "8.5.3",
                "httpEnvironment": "prod",
                "sdkInstallId": ""
            }
        },
        "dev": {
            "hw": {
                "make": "Microsoft",
                "model": "unknown",
                "sdktype": "web"
            },
            "os": {
                "name": "windows",
                "ver": "22631.2715",
                "platform": "desktop"
            },
            "displayInfo": {
                "dimensions": {
                    "widthInPixels": w,
                    "heightInPixels": h
                },
                "pixelDensity": {
                    "dpiX": 2,
                    "dpiY": 2
                }
            },
            "browser": {
                "browserName": "chrome",
                "browserVersion": "131.0"
            }
        }
    })
    .to_string()
}

/// Parses the nested SDP exchange envelope returned by `GET/POST /sdp`.
pub fn parse_sdp_exchange_envelope(raw: &str) -> Result<Option<SdpExchangeResult>> {
    let val: Value = serde_json::from_str(raw)
        .with_context(|| format!("Invalid JSON in SDP response: {raw}"))?;

    check_signaling_error(&val)?;
    Ok(extract_sdp_from_value(&val))
}

fn extract_sdp_from_value(val: &Value) -> Option<SdpExchangeResult> {
    match val {
        Value::Object(map) => {
            if let Some(sdp) = map.get("sdp").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                return Some(SdpExchangeResult {
                    answer_sdp: sdp.to_string(),
                    control_version: map.get("control").and_then(|v| v.as_u64()).map(|n| n as u32),
                    input_version: map.get("input").and_then(|v| v.as_u64()).map(|n| n as u32),
                    message_version: map.get("message").and_then(|v| v.as_u64()).map(|n| n as u32),
                });
            }
            if let Some(inner) = map.get("exchangeResponse") {
                return extract_sdp_from_value(inner);
            }
            None
        }
        Value::String(s) if !s.trim().is_empty() => {
            let nested: Value = serde_json::from_str(s).ok()?;
            extract_sdp_from_value(&nested)
        }
        _ => None,
    }
}

/// Parses the nested ICE exchange envelope returned by `GET /ice`.
pub fn parse_ice_exchange_envelope(raw: &str) -> Result<Option<Vec<RemoteIceCandidate>>> {
    let val: Value = serde_json::from_str(raw)
        .with_context(|| format!("Invalid JSON in ICE response: {raw}"))?;

    check_signaling_error(&val)?;
    Ok(extract_ice_from_value(&val))
}

fn extract_ice_from_value(val: &Value) -> Option<Vec<RemoteIceCandidate>> {
    match val {
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(cand) = decode_remote_candidate(item) {
                    out.push(cand);
                }
            }
            Some(out)
        }
        Value::Object(map) => {
            if let Some(inner) = map.get("exchangeResponse") {
                return extract_ice_from_value(inner);
            }
            if let Some(inner) = map.get("iceCandidates").or_else(|| map.get("candidates")) {
                return extract_ice_from_value(inner);
            }
            decode_remote_candidate(val).map(|single| vec![single])
        }
        Value::String(s) if !s.trim().is_empty() => {
            let nested: Value = serde_json::from_str(s).ok()?;
            extract_ice_from_value(&nested)
        }
        _ => None,
    }
}

fn decode_remote_candidate(val: &Value) -> Option<RemoteIceCandidate> {
    let map = val.as_object()?;
    let candidate = map.get("candidate")?.as_str()?.trim();
    if candidate.is_empty() || candidate == "a=end-of-candidates" || candidate == "end-of-candidates" {
        return None;
    }
    let sdp_mid = map
        .get("sdpMid")
        .and_then(|v| v.as_str())
        .unwrap_or("0")
        .to_string();
    let sdp_m_line_index = match map.get("sdpMLineIndex") {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0) as u32,
        Some(Value::String(s)) => s.parse::<u32>().unwrap_or(0),
        _ => 0,
    };
    Some(RemoteIceCandidate {
        candidate: candidate.to_string(),
        sdp_mid,
        sdp_m_line_index,
    })
}

fn check_signaling_error(val: &Value) -> Result<()> {
    if let Some(err) = val.get("errorDetails").and_then(|v| v.as_object()) {
        let code = err.get("code").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
        let msg = err.get("message").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
        if let (Some(c), Some(m)) = (code, msg) {
            return Err(anyhow!("xHome signaling error [{c}]: {m}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_sdp_exchange_response() {
        let raw = r#"{"exchangeResponse":"{\"control\":3,\"input\":8,\"message\":1,\"sdp\":\"v=0\\r\\no=- 0 0 IN IP4 127.0.0.1\\r\\n\",\"sdpType\":\"answer\",\"status\":\"success\"}","errorDetails":{"code":null,"message":null}}"#;
        let res = parse_sdp_exchange_envelope(raw).unwrap().unwrap();
        assert!(res.answer_sdp.starts_with("v=0"));
        assert_eq!(res.control_version, Some(3));
        assert_eq!(res.input_version, Some(8));
        assert_eq!(res.message_version, Some(1));
    }

    #[test]
    fn parses_nested_ice_exchange_response_and_skips_end_of_candidates() {
        let raw = r#"{"exchangeResponse":"[{\"candidate\":\"a=candidate:1 1 UDP 2130706431 192.168.1.25 50500 typ host\",\"messageType\":\"iceCandidate\",\"sdpMLineIndex\":\"0\",\"sdpMid\":\"0\"},{\"candidate\":\"a=end-of-candidates\",\"sdpMLineIndex\":\"0\",\"sdpMid\":\"0\"}]"}"#;
        let cands = parse_ice_exchange_envelope(raw).unwrap().unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].sdp_mid, "0");
        assert_eq!(cands[0].sdp_m_line_index, 0);
        assert!(cands[0].candidate.contains("192.168.1.25"));
    }

    #[test]
    fn parses_xcloud_session_start_response_without_session_id_or_state() {
        let raw = r#"{"sessionPath":"v5/sessions/cloud/0c97895d-a7c2-47f2-9d90-0b0d1408222c","queueConfig":"AABBCC"}"#;
        let parsed: SessionStartResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(
            parsed.session_path,
            "v5/sessions/cloud/0c97895d-a7c2-47f2-9d90-0b0d1408222c"
        );
        assert_eq!(parsed.queue_config.as_deref(), Some("AABBCC"));
        assert!(parsed.session_id.is_empty());
        assert!(parsed.state.is_empty());
    }
}
