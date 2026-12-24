pub mod h264_stats;
pub mod lan;
pub mod sdp;
pub mod stun;

use crate::audio::OpusAudioPacket;
use crate::platform::{self, ThreadRole};
use crate::protocol::{control, input, message};
use crate::render::hud::{BootLogLevel, BootStatusEvent};
use crate::video::depacketizer::{H264Depacketizer, VideoAccessUnit};
use crate::webrtc::h264_stats::H264RtpAnalyzer;
use crate::webrtc::lan::{
    IceRouteKind, classify_active_pair, classify_candidate_sdp,
    discover_local_global_ipv6_interfaces, discover_local_ipv4_interfaces,
};
use crate::webrtc::sdp::{
    VideoSdpOptions, extract_ice_ufrag, normalize_ice_candidate,
    optimize_local_offer_sdp_with_options, sanitize_remote_answer_sdp,
};
use crate::xhome::{OutboundIceCandidate, ResolutionProfile, XHomeClient};
use anyhow::{Context, Result, anyhow, bail};
use socket2::{Domain, Protocol as SockProtocol, Socket, Type};
use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::mpsc::{
    Receiver as StdReceiver, Sender as StdSender, SyncSender as StdSyncSender, TrySendError,
};
use std::time::{Duration, Instant};
use str0m::bwe::Bitrate;
use str0m::channel::{ChannelConfig, ChannelId};
use str0m::change::SdpAnswer;
use str0m::media::{Direction, KeyframeRequestKind, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::rtp::Ssrc;
use str0m::{Candidate, Event, IceConnectionState, Input, Output, Rtc, RtcConfig};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// Configuration for a live xHome or xCloud WebRTC streaming session (headless or playable).
#[derive(Debug, Clone)]
pub struct SessionRunConfig {
    pub server_id: String,
    /// When `Some(title_id)`, launches an Xbox Cloud Gaming session (`POST /v5/sessions/cloud/play`)
    /// instead of xHome Remote Play (`POST /v5/sessions/home/play`).
    pub cloud_title_id: Option<String>,
    /// Optional fallback Azure region names passed to `/v5/sessions/cloud/play`.
    pub fallback_regions: Vec<String>,
    /// Saved MSA refresh token used to mint an xCloud MSAL transfer token if the blade enters
    /// `ReadyToConnect`.
    pub msa_refresh_token: Option<String>,
    pub console_name: String,
    pub resolution: ResolutionProfile,
    pub max_video_bitrate_kbps: u32,
    pub strict_lan: bool,
    /// Keeps Xbox locked to requested resolution (1440p) on home LAN via SDP bitrate floor,
    /// preserved `preferredWidth/Height`, and clean-LAN `VideoPreference` recovery nudges.
    pub lock_resolution: bool,
    /// Experimental Direct-LAN mode: disables sender-side `transport-cc` in favor of client-driven
    /// `goog-remb` with a loss-based safety valve so brief Wi-Fi scans never downscale 1440p.
    pub remb_lock: bool,
    /// Pre-ICE hint from Xbox console list (`!out_of_home_warning`) indicating home LAN so SDP
    /// home-LAN tuning activates without penalizing remote cellular/WAN sessions.
    pub is_home_lan_hint: bool,
    pub bind_ip: Option<Ipv4Addr>,
    pub locale: String,
    pub duration: Option<Duration>,
    pub test_button: Option<input::GamepadButtons>,
    pub interactive: bool,
    /// Suppresses periodic 1-second `[LIVE]` stdout printing (used in interactive & GUI modes).
    pub quiet_live_stdout: bool,
}

/// Real-time 1 Hz session telemetry pushed to the GUI window title / HUD / session report.
#[derive(Debug, Clone)]
pub struct LiveSessionTelemetry {
    pub ice_route: String,
    pub remote_ip: Option<IpAddr>,
    pub is_direct_lan: bool,
    pub is_relay: bool,
    pub rtt_ms: Option<f64>,
    pub rx_fps: f64,
    pub bitrate_mbps: f64,
    pub jitter_ms: f64,
    pub gaps_window: u64,
    pub gaps_total: u64,
    pub pli_count: u64,
    pub audio_pps: u64,
    pub socket_buf_info: String,
}

/// Reason why the WebRTC session loop exited, reported back to the GUI loop for smart recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SessionEndKind {
    Unknown = 0,
    UserQuit = 1,
    IceDisconnected = 2,
    PeerClosed = 3,
    ServerDisconnect = 4,
}

impl SessionEndKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::UserQuit,
            2 => Self::IceDisconnected,
            3 => Self::PeerClosed,
            4 => Self::ServerDisconnect,
            _ => Self::Unknown,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::UserQuit => "UserQuit",
            Self::IceDisconnected => "IceDisconnected",
            Self::PeerClosed => "PeerClosed",
            Self::ServerDisconnect => "ServerDisconnect",
        }
    }
}

/// Media & feedback sinks attached to the `str0m` Sans-I/O engine for playable mode.
#[derive(Default)]
pub struct MediaSinks {
    pub video_tx: Option<StdSyncSender<VideoAccessUnit>>,
    /// Recycled `VideoAccessUnit::annex_b` allocations returned by the decode thread (zero steady-state allocs).
    pub video_buf_rx: Option<StdReceiver<Vec<u8>>>,
    /// Latest decoded video height reported by the decode thread (used by Direct-LAN 1440p recovery).
    pub decoded_height: Option<Arc<AtomicU32>>,
    pub audio_tx: Option<StdSyncSender<OpusAudioPacket>>,
    pub vibration_tx: Option<StdSender<input::VibrationReport>>,
    pub telemetry_tx: Option<StdSender<LiveSessionTelemetry>>,
    /// Real-time boot/connection milestones rendered on the retro BIOS console before frame #1.
    pub status_tx: Option<StdSender<BootStatusEvent>>,
    /// Atomic `SessionEndKind` slot written by the WebRTC thread when the session loop exits.
    pub end_kind: Option<Arc<AtomicU8>>,
    pub on_session_ended: Option<Box<dyn FnOnce() + Send>>,
}

fn record_end_kind(slot: &Option<Arc<AtomicU8>>, kind: SessionEndKind) {
    if let Some(atom) = slot {
        atom.store(kind as u8, Ordering::Release);
    }
}

fn emit_status(tx: &Option<StdSender<BootStatusEvent>>, ev: BootStatusEvent) {
    if let Some(ch) = tx {
        let _ = ch.send(ev);
    }
}

impl MediaSinks {
    pub fn headless() -> Self {
        Self::default()
    }
}

#[derive(Debug)]
enum PendingPayload {
    Inline([u8; input::SINGLE_GAMEPAD_PACKET_LEN]),
    Heap(Vec<u8>),
}

impl PendingPayload {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(arr) => arr.as_slice(),
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Debug)]
struct PendingSend {
    channel_id: ChannelId,
    binary: bool,
    is_live_gamepad: bool,
    payload: PendingPayload,
}

/// Replaces any still-queued older live gamepad packet in-place with ZERO heap allocation.
fn enqueue_live_gamepad(
    queue: &mut VecDeque<PendingSend>,
    channel_id: ChannelId,
    payload: [u8; input::SINGLE_GAMEPAD_PACKET_LEN],
) {
    if let Some(existing) = queue.iter_mut().rev().find(|m| m.is_live_gamepad) {
        existing.payload = PendingPayload::Inline(payload);
        return;
    }
    queue.push_back(PendingSend {
        channel_id,
        binary: true,
        is_live_gamepad: true,
        payload: PendingPayload::Inline(payload),
    });
}

fn enqueue_dc(queue: &mut VecDeque<PendingSend>, channel_id: ChannelId, binary: bool, payload: Vec<u8>) {
    queue.push_back(PendingSend {
        channel_id,
        binary,
        is_live_gamepad: false,
        payload: PendingPayload::Heap(payload),
    });
}

#[derive(Debug, Clone, Copy)]
enum SleepDisconnectPhase {
    /// Holds Xbox Guide (Nexus) for ~50 ms with redundant packets at +15 ms / +35 ms so Xbox
    /// registers the Guide pause reliably before NetworkManager tears down wlan0.
    HoldingNexus {
        next_repeat: Instant,
        release_at: Instant,
    },
    /// Sends neutral release + one redundant release at +15 ms, then exits at +30 ms for DELETE.
    DrainingRelease {
        repeat_sent: bool,
        repeat_at: Instant,
        exit_at: Instant,
    },
}

struct InputLoopState {
    input_seq: u32,
    active_input_hold: Option<(input::GamepadButtons, Instant)>,
    live_gamepad_state: input::GamepadInputFrame,
    last_sent_buttons: input::GamepadButtons,
    last_gamepad_sent: Instant,
    gamepad_dirty: bool,
    neutral_tail_sends: u8,
    sleep_phase: Option<SleepDisconnectPhase>,
}

#[allow(clippy::too_many_arguments)]
fn apply_input_command(
    cmd: InputCommand,
    input_started: bool,
    control_started: bool,
    input_id: ChannelId,
    control_id: ChannelId,
    session_epoch: Instant,
    last_live_line: &str,
    outbound_dc_queue: &mut VecDeque<PendingSend>,
    state: &mut InputLoopState,
    should_exit: &mut bool,
) {
    match cmd {
        InputCommand::TapButton { buttons, hold_ms } => {
            if state.sleep_phase.is_some() {
                return;
            }
            if input_started {
                state.active_input_hold =
                    Some((buttons, Instant::now() + Duration::from_millis(hold_ms)));
            } else {
                println!("[INPUT] Input channel not open yet.");
            }
        }
        InputCommand::SetGamepadState(frame) => {
            if state.sleep_phase.is_some() {
                return;
            }
            let neutral = input::GamepadInputFrame::neutral(0);
            let became_neutral = frame == neutral && state.live_gamepad_state != neutral;
            let buttons_changed = frame.buttons != state.last_sent_buttons;
            state.live_gamepad_state = frame;
            if became_neutral {
                state.neutral_tail_sends = 2;
            }
            if input_started {
                // Zero-wait immediate send on digital button edges or neutral release;
                // pure analog stick motion is coalesced up to 250 Hz (4 ms) to prevent
                // half-duplex Wi-Fi TX flooding while keeping aim crisp.
                if buttons_changed
                    || became_neutral
                    || state.last_gamepad_sent.elapsed() >= Duration::from_millis(4)
                {
                    state.input_seq = state.input_seq.wrapping_add(1);
                    let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                    let pkt = input::encode_single_gamepad_packet(
                        state.input_seq,
                        uptime_ms,
                        &state.live_gamepad_state,
                    );
                    enqueue_live_gamepad(outbound_dc_queue, input_id, pkt);
                    state.last_gamepad_sent = Instant::now();
                    state.last_sent_buttons = state.live_gamepad_state.buttons;
                    state.gamepad_dirty = false;
                } else {
                    state.gamepad_dirty = true;
                }
            }
        }
        InputCommand::RequestKeyframe => {
            if control_started {
                enqueue_dc(
                    outbound_dc_queue,
                    control_id,
                    false,
                    control::video_keyframe_requested_json(true).into_bytes(),
                );
                println!("[CONTROL] Requested fresh IDR keyframe.");
            }
        }
        InputCommand::PrintStats => {
            println!("{last_live_line}");
        }
        InputCommand::PauseAndSleepDisconnect => {
            if state.sleep_phase.is_some() {
                return;
            }
            if input_started {
                println!(
                    "[POWER] Pressing Xbox Guide (Nexus) to pause game before Steam Deck sleep..."
                );
                state.active_input_hold = None;
                state.live_gamepad_state = input::GamepadInputFrame::neutral(0);
                state.gamepad_dirty = false;
                state.neutral_tail_sends = 0;

                state.input_seq = state.input_seq.wrapping_add(1);
                let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                let nexus_frame =
                    input::GamepadInputFrame::with_button(0, input::GamepadButtons::NEXUS);
                let pkt = input::encode_single_gamepad_packet(
                    state.input_seq,
                    uptime_ms,
                    &nexus_frame,
                );
                enqueue_live_gamepad(outbound_dc_queue, input_id, pkt);
                let now = Instant::now();
                state.last_gamepad_sent = now;
                state.last_sent_buttons = input::GamepadButtons::NEXUS;
                state.sleep_phase = Some(SleepDisconnectPhase::HoldingNexus {
                    next_repeat: now + Duration::from_millis(15),
                    release_at: now + Duration::from_millis(50),
                });
            } else {
                *should_exit = true;
            }
        }
        InputCommand::Quit => {
            *should_exit = true;
        }
    }
}

fn ingest_udp_packet(
    rtc: &mut Rtc,
    buf: &[u8],
    source: SocketAddr,
    destination: SocketAddr,
) {
    ingest_udp_packet_at(rtc, buf, source, destination, Instant::now());
}

fn ingest_udp_packet_at(
    rtc: &mut Rtc,
    buf: &[u8],
    source: SocketAddr,
    destination: SocketAddr,
    recv_time: Instant,
) {
    match buf.try_into() {
        Ok(contents) => {
            let input = Input::Receive(
                recv_time,
                Receive {
                    proto: Protocol::Udp,
                    source,
                    destination,
                    contents,
                },
            );
            if let Err(e) = rtc.handle_input(input) {
                debug!("str0m handle_input error from {source}: {e}");
            }
        }
        Err(e) => {
            debug!(
                "Ignoring non-WebRTC UDP packet ({}B) from {source}: {e}",
                buf.len()
            );
        }
    }
}

/// Interactive, scripted, or live physical gamepad input command fed into the network loop.
#[derive(Debug, Clone, Copy)]
pub enum InputCommand {
    TapButton {
        buttons: input::GamepadButtons,
        hold_ms: u64,
    },
    /// Live merged physical gamepad + keyboard frame; transmitted immediately on arrival.
    SetGamepadState(input::GamepadInputFrame),
    RequestKeyframe,
    PrintStats,
    /// Gracefully taps Xbox Guide (Nexus) to pause the active game, drains the release packet,
    /// and cleanly disconnects the session before Steam Deck enters OS sleep.
    PauseAndSleepDisconnect,
    Quit,
}

/// Runs a headless Milestone 1 xHome streaming + LAN diagnostic session.
pub async fn run_headless_session(
    xhome: XHomeClient,
    cfg: SessionRunConfig,
    cmd_rx: mpsc::UnboundedReceiver<InputCommand>,
) -> Result<()> {
    run_streaming_session(xhome, cfg, cmd_rx, MediaSinks::headless()).await
}

/// Runs a complete xHome WebRTC streaming session, optionally routing H.264/Opus/Rumble to
/// the Milestone 2 native media pipelines and tearing down cleanly with a single Xbox toast.
pub async fn run_streaming_session(
    xhome: XHomeClient,
    cfg: SessionRunConfig,
    mut cmd_rx: mpsc::UnboundedReceiver<InputCommand>,
    mut sinks: MediaSinks,
) -> Result<()> {
    let on_ended = sinks.on_session_ended.take();
    let result = run_streaming_session_guarded(xhome, cfg, &mut cmd_rx, sinks).await;
    if let Some(cb) = on_ended {
        cb();
    }
    result
}

async fn run_streaming_session_guarded(
    xhome: XHomeClient,
    cfg: SessionRunConfig,
    cmd_rx: &mut mpsc::UnboundedReceiver<InputCommand>,
    sinks: MediaSinks,
) -> Result<()> {
    let (pref_w, pref_h) = cfg.resolution.dimensions();

    // 1. Enumerate real local IPv4 interfaces (zero browser mDNS!)
    let mut local_ifaces = discover_local_ipv4_interfaces()?;
    if let Some(bind_ip) = cfg.bind_ip {
        local_ifaces.retain(|i| i.ip == bind_ip);
        if local_ifaces.is_empty() {
            bail!("Requested --bind-ip {bind_ip} was not found among local IPv4 interfaces");
        }
    }
    if local_ifaces.is_empty() {
        bail!("No non-loopback IPv4 network interfaces found");
    }

    // 2. Bind OS UDP socket with enlarged 4 MiB RX / 1 MiB TX buffers to absorb Wi-Fi bursts
    let bind_addr = SocketAddrV4::new(cfg.bind_ip.unwrap_or(Ipv4Addr::UNSPECIFIED), 0);
    let raw_sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(SockProtocol::UDP))
        .context("Failed to create UDP socket")?;
    let _ = raw_sock.set_recv_buffer_size(4 * 1024 * 1024);
    let _ = raw_sock.set_send_buffer_size(1024 * 1024);
    let granted_rcvbuf = raw_sock.recv_buffer_size().unwrap_or(0);
    let granted_sndbuf = raw_sock.send_buffer_size().unwrap_or(0);
    let socket_buf_info = format!("rcvbuf={}B sndbuf={}B", granted_rcvbuf, granted_sndbuf);
    raw_sock
        .bind(&bind_addr.into())
        .with_context(|| format!("Failed to bind UDP socket on {bind_addr}"))?;
    raw_sock
        .set_nonblocking(true)
        .context("Failed to set UDP socket non-blocking")?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        platform::promote_realtime_thread(ThreadRole::NetworkUdp);
        platform::tune_udp_socket(raw_sock.as_raw_fd());
    }
    let std_sock: std::net::UdpSocket = raw_sock.into();
    let local_port = std_sock.local_addr()?.port();
    let udp = UdpSocket::from_std(std_sock).context("Failed to wrap UDP socket in Tokio")?;

    let primary_local_ip = local_ifaces[0].ip;
    let primary_local_addr = SocketAddr::new(IpAddr::V4(primary_local_ip), local_port);

    // 2b. Optional global IPv6 UDP socket (allows direct NAT-free P2P WAN when both networks
    // support native IPv6, bypassing IPv4 CGNAT / symmetric NAT completely!).
    let local_v6_ifaces = if cfg.bind_ip.is_none() {
        discover_local_global_ipv6_interfaces()
    } else {
        Vec::new()
    };
    let udp6: Option<(UdpSocket, SocketAddr)> = if !local_v6_ifaces.is_empty() {
        (|| -> Result<(UdpSocket, SocketAddr)> {
            let raw6 = Socket::new(Domain::IPV6, Type::DGRAM, Some(SockProtocol::UDP))
                .context("Failed to create IPv6 UDP socket")?;
            let _ = raw6.set_only_v6(true);
            let _ = raw6.set_recv_buffer_size(4 * 1024 * 1024);
            let _ = raw6.set_send_buffer_size(1024 * 1024);
            let bind6 = std::net::SocketAddrV6::new(std::net::Ipv6Addr::UNSPECIFIED, 0, 0, 0);
            raw6.bind(&bind6.into())
                .context("Failed to bind IPv6 UDP socket")?;
            raw6.set_nonblocking(true)
                .context("Failed to set IPv6 UDP socket non-blocking")?;
            let std6: std::net::UdpSocket = raw6.into();
            let port6 = std6.local_addr()?.port();
            let sock6 = UdpSocket::from_std(std6).context("Failed to wrap IPv6 UDP socket")?;
            let primary_v6 = SocketAddr::new(IpAddr::V6(local_v6_ifaces[0].ip), port6);
            Ok((sock6, primary_v6))
        })()
        .ok()
    } else {
        None
    };

    let is_cloud = cfg.cloud_title_id.is_some();
    let mode_tag = if is_cloud { "xCloud" } else { "xHome" };
    let target_id = cfg
        .cloud_title_id
        .as_deref()
        .unwrap_or(cfg.server_id.as_str());

    println!();
    println!(
        "=== Starting {mode_tag} Session: {} ({}) ===",
        cfg.console_name, target_id
    );
    println!(
        "Target: {} @ 60fps | Max Bitrate: {} kbps | Strict LAN: {}",
        cfg.resolution.label(),
        cfg.max_video_bitrate_kbps,
        if cfg.strict_lan && !is_cloud {
            "ON"
        } else {
            "OFF"
        }
    );
    println!("Local UDP socket bound on port {local_port} ({socket_buf_info}); advertising real IPv4 host candidates:");
    for iface in &local_ifaces {
        println!(
            "  - {:<10} {}:{} (rfc1918={}, virtual={})",
            iface.name, iface.ip, local_port, iface.is_rfc1918, iface.is_likely_virtual
        );
    }
    if let Some((_, primary_v6)) = udp6.as_ref() {
        let port6 = primary_v6.port();
        for iface in &local_v6_ifaces {
            println!(
                "  - {:<10} [{}]:{} (global_ipv6=true)",
                iface.name, iface.ip, port6
            );
        }
    }
    emit_status(
        &sinks.status_tx,
        BootStatusEvent::Step {
            level: BootLogLevel::Ok,
            done: format!(
                "UDP socket bound: {} {}:{} ({}K RX)",
                local_ifaces[0].name,
                primary_local_ip,
                local_port,
                granted_rcvbuf / 1024
            ),
            next_busy: Some(format!(
                "Starting {mode_tag} session ({})...",
                cfg.console_name
            )),
        },
    );

    // 3. Start xHome or xCloud session and wait for provisioning
    let start = if let Some(title_id) = cfg.cloud_title_id.as_deref() {
        xhome
            .start_cloud_session(title_id, &cfg.locale, &cfg.fallback_regions)
            .await?
    } else {
        xhome.start_session(&cfg.server_id, &cfg.locale).await?
    };
    let session_path = start.session_path.clone();
    emit_status(
        &sinks.status_tx,
        BootStatusEvent::Step {
            level: BootLogLevel::Ok,
            done: format!("{mode_tag} session created"),
            next_busy: Some(if is_cloud {
                "Waiting for Xbox Cloud blade to provision...".into()
            } else {
                "Waiting for console to provision...".into()
            }),
        },
    );

    let session_result = run_session_inner(
        &xhome,
        &session_path,
        &cfg,
        pref_w,
        pref_h,
        &local_ifaces,
        &local_v6_ifaces,
        local_port,
        primary_local_addr,
        socket_buf_info,
        udp,
        udp6,
        cmd_rx,
        sinks,
    )
    .await;

    // Tear down cleanly via REST DELETE FIRST (bounded to 800 ms so sleep suspend stays snappy)
    // so the Xbox displays ONLY ONE "stopped playing remotely" toast. Only fall back to
    // flushing DTLS close_notify over LAN UDP if the REST DELETE fails or times out.
    info!("Tearing down {mode_tag} session {session_path}...");
    let delete_res = match tokio::time::timeout(
        Duration::from_millis(800),
        xhome.stop_session(&session_path),
    )
    .await
    {
        Ok(res) => res,
        Err(_) => Err(anyhow!("DELETE {mode_tag} session timed out (>800ms)")),
    };
    match (&delete_res, session_result) {
        (Ok(()), Ok(_cleanup_handles)) => {
            println!("[SESSION] Cleanly terminated {mode_tag} session.");
            Ok(())
        }
        (Err(del_err), Ok(Some((mut rtc, udp, udp6)))) => {
            warn!("Failed to DELETE {mode_tag} session ({del_err}); sending DTLS close_notify fallback...");
            flush_dtls_close(&mut rtc, &udp, udp6.as_ref().map(|(s, _)| s));
            Ok(())
        }
        (Err(del_err), Ok(None)) => {
            warn!("Failed to cleanly DELETE {mode_tag} session: {del_err}");
            Ok(())
        }
        (Ok(()), Err(e)) => {
            println!("[SESSION] Cleanly terminated {mode_tag} session.");
            Err(e)
        }
        (Err(del_err), Err(e)) => {
            warn!("Failed to cleanly DELETE {mode_tag} session: {del_err}");
            Err(e)
        }
    }
}

fn flush_dtls_close(rtc: &mut Rtc, udp: &UdpSocket, udp6: Option<&UdpSocket>) {
    let _ = rtc.close();
    for _ in 0..8 {
        match rtc.poll_output() {
            Ok(Output::Transmit(tx)) => {
                if tx.destination.is_ipv6() {
                    if let Some(s6) = udp6 {
                        let _ = s6.try_send_to(&tx.contents, tx.destination);
                    }
                } else {
                    let _ = udp.try_send_to(&tx.contents, tx.destination);
                }
            }
            _ => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_session_inner(
    xhome: &XHomeClient,
    session_path: &str,
    cfg: &SessionRunConfig,
    pref_w: u32,
    pref_h: u32,
    local_ifaces: &[lan::LocalInterface],
    local_v6_ifaces: &[lan::LocalIpv6Interface],
    local_port: u16,
    primary_local_addr: SocketAddr,
    socket_buf_info: String,
    udp: UdpSocket,
    udp6: Option<(UdpSocket, SocketAddr)>,
    cmd_rx: &mut mpsc::UnboundedReceiver<InputCommand>,
    sinks: MediaSinks,
) -> Result<Option<(Rtc, UdpSocket, Option<(UdpSocket, SocketAddr)>)>> {
    let is_cloud = cfg.cloud_title_id.is_some();
    let provision_timeout = if is_cloud {
        Duration::from_secs(15 * 60)
    } else {
        Duration::from_secs(45)
    };
    let status_tx_clone = sinks.status_tx.clone();
    println!(
        "[SIGNALING] Waiting for {} to provision...",
        if is_cloud { "cloud blade" } else { "console" }
    );
    let mut ready = tokio::select! {
        res = xhome.wait_until_ready_with_progress(session_path, provision_timeout, |st| {
            if st.state.eq_ignore_ascii_case("WaitingForResources") {
                let eta = st
                    .waiting_times
                    .as_ref()
                    .and_then(|w| w.estimated_total_wait_s.or(w.estimated_provisioning_s));
                let msg = match eta {
                    Some(secs) if secs >= 60 => format!(
                        "In xCloud queue (est. ~{}m {}s) - press B/Esc to cancel",
                        secs / 60,
                        secs % 60
                    ),
                    Some(secs) if secs > 0 => format!(
                        "In xCloud queue (est. ~{secs}s) - press B/Esc to cancel"
                    ),
                    _ => "In xCloud queue (waiting for cloud blade)...".into(),
                };
                emit_status(&status_tx_clone, BootStatusEvent::Busy(msg));
            }
        }) => res?,
        _ = wait_for_cancel_cmd(cmd_rx) => {
            println!("[SIGNALING] Cancelled before provisioning finished.");
            return Ok(None);
        }
    };

    // xCloud blades commonly pause at `ReadyToConnect` waiting for a short-lived MSAL console
    // transfer token (`POST /{session_path}/connect`) before transitioning to `Provisioned`.
    if is_cloud && ready.state.eq_ignore_ascii_case("ReadyToConnect") {
        if let Some(refresh_token) = cfg.msa_refresh_token.as_deref() {
            println!("[SIGNALING] Cloud blade ReadyToConnect -> sending MSAL transfer auth (/connect)...");
            emit_status(
                &sinks.status_tx,
                BootStatusEvent::Busy("Authorizing Xbox Cloud blade (/connect)...".into()),
            );
            let auth_client = crate::auth::AuthClient::new()?;
            let lpt = auth_client.fetch_cloud_transfer_token(refresh_token).await?;
            xhome.connect_cloud_session(session_path, &lpt).await?;
            emit_status(
                &sinks.status_tx,
                BootStatusEvent::Step {
                    level: BootLogLevel::Ok,
                    done: "Cloud blade authorized (/connect)".into(),
                    next_busy: Some("Finalizing Xbox Cloud blade provisioning...".into()),
                },
            );
            ready = tokio::select! {
                res = xhome.wait_until_provisioned_with_progress(
                    session_path,
                    Duration::from_secs(90),
                    |_| {},
                ) => res?,
                _ = wait_for_cancel_cmd(cmd_rx) => {
                    println!("[SIGNALING] Cancelled after /connect.");
                    return Ok(None);
                }
            };
        } else {
            warn!("xCloud reached ReadyToConnect without msa_refresh_token; attempting SDP directly");
        }
    }
    println!(
        "[SIGNALING] {} ready (state={})",
        if is_cloud { "Cloud blade" } else { "Console" },
        ready.state
    );
    emit_status(
        &sinks.status_tx,
        BootStatusEvent::Step {
            level: BootLogLevel::Ok,
            done: format!(
                "{} provisioned (state={})",
                if is_cloud { "Cloud blade" } else { "Console" },
                ready.state
            ),
            next_busy: Some(format!(
                "Negotiating SDP Offer/Answer (H.264 {}kbps)...",
                cfg.max_video_bitrate_kbps
            )),
        },
    );

    let session_conf = match xhome.get_configuration(session_path).await {
        Ok(conf) => {
            if let Some(ref c) = conf {
                debug!("Session configuration: {c}");
            }
            conf
        }
        Err(e) => {
            debug!("Optional GET /configuration failed: {e}");
            None
        }
    };

    // 3b. Gather our public NAT-mapped IPv4 (`srflx`) candidate via RFC 5389 STUN on the EXACT
    // same UDP socket so away-from-home Remote Play (`xHome`) can punch a bidirectional NAT hole
    // through both the remote router and the home router!
    let stun_servers = stun::extract_stun_servers(session_conf.as_ref());
    let local_srflx =
        stun::discover_public_ipv4_srflx(&udp, &stun_servers, Duration::from_millis(850)).await;
    let local_srflx_ip: Option<Ipv4Addr> = local_srflx.as_ref().map(|(addr, _)| *addr.ip());
    if let Some((mapped, ref srv)) = local_srflx {
        println!("[STUN] Discovered public IPv4 srflx candidate: {mapped} (via {srv})");
    } else {
        println!("[STUN] No public IPv4 srflx candidate discovered (offline LAN or UDP 3478 blocked).");
    }

    // 4. Construct str0m Sans-I/O Rtc engine
    let session_epoch = Instant::now();
    let mut rtc_cfg = RtcConfig::new()
        .clear_codecs()
        .enable_opus(true, false)
        .set_rtp_mode(true)
        .set_stats_interval(Some(Duration::from_secs(1)));

    // Register H.264 with High Profile (64001f) and Main Profile (4d001f) FIRST
    {
        let cc = rtc_cfg.codec_config();
        cc.add_h264(114.into(), Some(115.into()), true, 0x64001f);
        cc.add_h264(123.into(), Some(119.into()), true, 0x4d001f);
        cc.add_h264(108.into(), Some(109.into()), true, 0x42e01f);
        cc.add_h264(127.into(), Some(121.into()), true, 0x42001f);
    }

    let mut rtc = rtc_cfg.build(session_epoch);

    // Add real local IPv4 host candidates directly into str0m
    let mut added_local_candidates = Vec::new();
    for iface in local_ifaces {
        let addr = SocketAddr::new(IpAddr::V4(iface.ip), local_port);
        let cand = Candidate::host(addr, Protocol::Udp)
            .with_context(|| format!("Failed to create host candidate for {addr}"))?;
        if let Some(accepted) = rtc.add_local_candidate(cand) {
            added_local_candidates.push(accepted.clone());
        }
    }
    // Add public IPv4 srflx candidate (enables remote WAN NAT traversal / UDP hole punching)
    if let Some((mapped_v4, _)) = local_srflx {
        let srflx_addr = SocketAddr::V4(mapped_v4);
        match Candidate::server_reflexive(srflx_addr, primary_local_addr, Protocol::Udp) {
            Ok(cand) => {
                if let Some(accepted) = rtc.add_local_candidate(cand) {
                    added_local_candidates.push(accepted.clone());
                }
            }
            Err(e) => {
                debug!("Skipping STUN srflx candidate {srflx_addr}: {e}");
            }
        }
    }
    // Add global IPv6 host candidates (direct NAT-free P2P when both endpoints have native IPv6)
    if let Some((_, primary_v6)) = udp6.as_ref() {
        let port6 = primary_v6.port();
        for iface in local_v6_ifaces {
            let addr6 = SocketAddr::new(IpAddr::V6(iface.ip), port6);
            match Candidate::host(addr6, Protocol::Udp) {
                Ok(cand) => {
                    if let Some(accepted) = rtc.add_local_candidate(cand) {
                        added_local_candidates.push(accepted.clone());
                    }
                }
                Err(e) => {
                    debug!("Skipping IPv6 host candidate {addr6}: {e}");
                }
            }
        }
    }

    // Add RecvOnly Audio & Video tracks + all 4 ordered Xbox DataChannels
    let mut change = rtc.sdp_api();
    let audio_mid = change.add_media(MediaKind::Audio, Direction::RecvOnly, None, None, None);
    let video_mid = change.add_media(MediaKind::Video, Direction::RecvOnly, None, None, None);

    let control_id = change.add_channel_with_config(ChannelConfig {
        label: "control".to_string(),
        ordered: true,
        protocol: "controlV1".to_string(),
        ..Default::default()
    });
    let input_id = change.add_channel_with_config(ChannelConfig {
        label: "input".to_string(),
        ordered: true,
        protocol: "1.0".to_string(),
        ..Default::default()
    });
    let message_id = change.add_channel_with_config(ChannelConfig {
        label: "message".to_string(),
        ordered: true,
        protocol: "messageV1".to_string(),
        ..Default::default()
    });
    let _chat_id = change.add_channel_with_config(ChannelConfig {
        label: "chat".to_string(),
        ordered: true,
        protocol: "chatV1".to_string(),
        ..Default::default()
    });

    let (offer, pending) = change
        .apply()
        .ok_or_else(|| anyhow!("str0m sdp_api().apply() returned None"))?;

    let raw_offer_sdp = offer.to_sdp_string();
    let use_home_lan_sdp = cfg.lock_resolution && !is_cloud && cfg.is_home_lan_hint;
    let min_video_bitrate_kbps = if use_home_lan_sdp && cfg.max_video_bitrate_kbps > 0 {
        Some(
            ((cfg.max_video_bitrate_kbps as u64 * 60) / 100)
                .clamp(12_000, 20_000)
                .min(u64::from(cfg.max_video_bitrate_kbps)) as u32,
        )
    } else {
        None
    };
    let disable_transport_cc = cfg.remb_lock && !is_cloud && cfg.is_home_lan_hint;
    let offer_sdp = optimize_local_offer_sdp_with_options(
        &raw_offer_sdp,
        VideoSdpOptions {
            max_bitrate_kbps: cfg.max_video_bitrate_kbps,
            min_bitrate_kbps: min_video_bitrate_kbps,
            disable_transport_cc,
        },
    )
    .replace(
        " raddr 0.0.0.0 rport 0",
        &format!(" raddr {} rport {}", primary_local_addr.ip(), local_port),
    );
    let local_ufrag = extract_ice_ufrag(&offer_sdp);

    // 5. Exchange SDP Offer -> Answer with Xbox
    let lock_tag = match (min_video_bitrate_kbps, disable_transport_cc) {
        (Some(min_k), true) => format!(", LAN floor {min_k} kbps, REMB-lock ON"),
        (Some(min_k), false) => format!(", LAN floor {min_k} kbps"),
        (None, true) => ", REMB-lock ON".into(),
        (None, false) => String::new(),
    };
    println!(
        "[SIGNALING] Posting SDP Offer (H.264 High Profile + {} kbps cap{lock_tag})...",
        cfg.max_video_bitrate_kbps
    );
    let sdp_res = xhome.exchange_sdp(session_path, &offer_sdp).await?;
    debug!("Local SDP Offer:\n{offer_sdp}");
    debug!("Remote SDP Answer:\n{}", sdp_res.answer_sdp);
    println!(
        "[SIGNALING] Received SDP Answer (control=v{:?}, input=v{:?}, message=v{:?})",
        sdp_res.control_version, sdp_res.input_version, sdp_res.message_version
    );
    emit_status(
        &sinks.status_tx,
        BootStatusEvent::Step {
            level: BootLogLevel::Ok,
            done: "SDP Answer accepted (H.264 High Profile)".into(),
            next_busy: Some("Exchanging ICE candidates with Xbox...".into()),
        },
    );

    let sanitized_answer = sanitize_remote_answer_sdp(&sdp_res.answer_sdp);
    let answer = SdpAnswer::from_sdp_string(&sanitized_answer)
        .context("Failed to parse Xbox remote SDP Answer")?;
    rtc.sdp_api()
        .accept_answer(pending, answer)
        .context("str0m rejected Xbox remote SDP Answer")?;

    // Cache negotiated audio RTP payload type(s) once instead of scanning codec_config per packet (~2800/s)
    let audio_pts: Vec<_> = rtc
        .codec_config()
        .params()
        .iter()
        .filter(|p| p.spec().codec.is_audio())
        .map(|p| p.pt())
        .collect();

    // 6. Exchange ICE candidates with exact str0m m-line 0 sdpMid
    let first_mid = audio_mid.to_string();
    let mut outbound_ice = Vec::new();
    for (idx, cand) in added_local_candidates.iter().enumerate() {
        let sdp_str = cand.to_sdp_string();
        if let Some(mut normalized) = normalize_ice_candidate(&sdp_str) {
            // Replace str0m's spoofed `raddr 0.0.0.0 rport 0` with real local base ip/port
            // and append `generation 0` to match Chrome/libwebrtc candidate formatting.
            if normalized.contains(" raddr 0.0.0.0 rport 0") {
                normalized = normalized.replace(
                    " raddr 0.0.0.0 rport 0",
                    &format!(" raddr {} rport {}", primary_local_addr.ip(), local_port),
                );
            }
            if !normalized.contains(" generation ") {
                if let Some(pos) = normalized.find(" ufrag ") {
                    normalized.insert_str(pos, " generation 0");
                } else {
                    normalized.push_str(" generation 0");
                }
            }
            // Also normalize hex foundation to numeric foundation like Chrome/Xbox libwebrtc
            if let Some(rest) = normalized.strip_prefix("candidate:")
                && let Some((_, tail)) = rest.split_once(' ')
            {
                normalized = format!("candidate:{} {}", 1000000001u32 + idx as u32, tail);
            }
            outbound_ice.push(OutboundIceCandidate {
                candidate: format!("a={normalized}"),
                sdp_m_line_index: 0,
                sdp_mid: first_mid.clone(),
                username_fragment: local_ufrag.clone(),
            });
        }
    }

    println!(
        "[ICE] Posting {} local candidate(s) (host + srflx/IPv6, sdpMid={first_mid}) and fetching Xbox candidates...",
        outbound_ice.len()
    );
    let remote_cands = xhome
        .exchange_ice(session_path, &outbound_ice, &first_mid)
        .await?;
    println!(
        "[ICE] Xbox returned {} remote candidate(s):",
        remote_cands.len()
    );

    let mut added_remote_count = 0usize;
    let mut lan_remote_count = 0usize;
    let mut skipped_relay_count = 0usize;
    let mut remote_relay_addrs: std::collections::HashSet<SocketAddr> =
        std::collections::HashSet::new();

    // Check Xbox's public IPv4 srflx candidate against our own STUN public IP.
    // If both are known and DIFFER, we are 100% proven remote (different routers/WAN) even if
    // the remote router happens to share the exact same RFC 1918 subnet (e.g. both 192.168.0.0/24)!
    let remote_srflx_ip: Option<Ipv4Addr> = remote_cands.iter().find_map(|rc| {
        let norm = normalize_ice_candidate(&rc.candidate)?;
        let summary = classify_candidate_sdp(&norm);
        if summary.cand_type == "srflx" {
            match summary.ip {
                Some(IpAddr::V4(v4)) if !lan::is_rfc1918(v4) => Some(v4),
                _ => None,
            }
        } else {
            None
        }
    });
    let proven_remote_wan = match (local_srflx_ip, remote_srflx_ip) {
        (Some(local_pub), Some(remote_pub)) => local_pub != remote_pub,
        _ => false,
    };
    if proven_remote_wan {
        println!(
            "[ICE] Different public IPs detected (local={:?} vs xbox={:?}) -> remote WAN mode (ignoring private LAN subnet collision).",
            local_srflx_ip, remote_srflx_ip
        );
    }

    // First check whether the Xbox is on our exact local LAN subnet.
    // - At home (`has_same_subnet_lan == true`): `--strict-lan` strictly blocks TURN relay so home play
    //   can never silently degrade to relayed routing.
    // - Away from home (`has_same_subnet_lan == false`, e.g. remote 5 GHz Wi-Fi or 5G hotspot):
    //   ICE always prioritizes direct P2P WAN (`srflx` / global IPv6) over TURN (`relay`),
    //   and we allow TURN as a low-priority fallback in case carrier/hotel symmetric NAT blocks P2P.
    let has_same_subnet_lan = !proven_remote_wan
        && remote_cands.iter().any(|rc| {
            normalize_ice_candidate(&rc.candidate).is_some_and(|norm| {
                let summary = classify_candidate_sdp(&norm);
                summary.route_kind == IceRouteKind::DirectLan
                    && summary.ip.is_some_and(|ip| match ip {
                        IpAddr::V4(v4) => local_ifaces.iter().any(|iface| iface.same_subnet(v4)),
                        IpAddr::V6(_) => false,
                    })
            })
        });

    for rc in &remote_cands {
        let Some(norm) = normalize_ice_candidate(&rc.candidate) else {
            continue;
        };
        let summary = classify_candidate_sdp(&norm);
        let is_same_subnet = !proven_remote_wan
            && summary.ip.is_some_and(|ip| match ip {
                IpAddr::V4(v4) => local_ifaces.iter().any(|iface| iface.same_subnet(v4)),
                IpAddr::V6(_) => false,
            });

        let tag = if is_same_subnet && summary.route_kind == IceRouteKind::DirectLan {
            lan_remote_count += 1;
            "DIRECT-LAN [SAME SUBNET]"
        } else {
            summary.route_kind.label()
        };

        // When proven remote (different public IPs), skip Xbox's private RFC 1918 host candidate
        // so str0m doesn't waste high-priority ICE checks pinging an unrelated device on the remote LAN!
        if proven_remote_wan && summary.route_kind == IceRouteKind::DirectLan {
            println!("  [SKIPPED REMOTE-LAN]    {tag:<24} {norm}");
            continue;
        }
        // Skip remote IPv6 candidates if we have no local IPv6 socket bound
        if udp6.is_none() && matches!(summary.ip, Some(IpAddr::V6(_))) {
            println!("  [SKIPPED NO-LOCAL-V6]   {tag:<24} {norm}");
            continue;
        }

        if summary.route_kind == IceRouteKind::Relay {
            if let (Some(ip), Some(port)) = (summary.ip, summary.port) {
                remote_relay_addrs.insert(SocketAddr::new(ip, port));
            }
            if cfg.strict_lan && !is_cloud && has_same_subnet_lan {
                skipped_relay_count += 1;
                println!("  [BLOCKED by --strict-lan] {tag:<24} {norm}");
                continue;
            }
        }

        let added_label = if summary.route_kind == IceRouteKind::Relay && !has_same_subnet_lan {
            "[ADDED REMOTE FALLBACK]"
        } else {
            "[ADDED]                "
        };
        println!("  {added_label}   {tag:<24} {norm}");
        match Candidate::from_sdp_string(&norm) {
            Ok(parsed) => {
                rtc.add_remote_candidate(parsed);
                added_remote_count += 1;
            }
            Err(e) => {
                debug!("Skipping unparseable remote ICE candidate `{norm}`: {e}");
            }
        }
    }

    if lan_remote_count == 0 {
        println!();
        println!(
            "[ICE] Remote play mode detected (not on Xbox's local subnet): preferring direct P2P WAN with adaptive NACK & audio buffering."
        );
        if cfg.strict_lan && added_remote_count == 0 {
            bail!(
                "No usable remote ICE candidates found out of {} candidate(s) ({} relay blocked).",
                remote_cands.len(),
                skipped_relay_count
            );
        }
    }

    // Run the once-per-minute cloud HTTPS /keepalive on its own tiny background thread so
    // TLS handshakes / X.509 cert verification can NEVER steal milliseconds from the str0m UDP loop.
    struct KeepaliveGuard(Option<std::sync::mpsc::Sender<()>>);
    impl Drop for KeepaliveGuard {
        fn drop(&mut self) {
            self.0.take();
        }
    }
    let (ka_stop_tx, ka_stop_rx) = std::sync::mpsc::channel::<()>();
    let _keepalive_guard = KeepaliveGuard(Some(ka_stop_tx));
    let ka_client = xhome.clone();
    let ka_path = session_path.to_string();
    let _ = std::thread::Builder::new()
        .name("xstream-keepalive".into())
        .spawn(move || {
            let Ok(ka_rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                warn!("Failed to initialize keepalive runtime");
                return;
            };
            while matches!(
                ka_stop_rx.recv_timeout(Duration::from_secs(60)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) {
                if let Err(e) = ka_rt.block_on(ka_client.send_keepalive(&ka_path)) {
                    warn!("Keepalive failed: {e}");
                } else {
                    debug!("Keepalive pulse acknowledged");
                }
            }
        });

    // 7. Surgical Sans-I/O Run Loop
    // Strictly obeys str0m's single-mutation invariant: mutate -> drain poll_output() to Timeout -> wait.
    let mut recv_buf = if cfg!(any(target_os = "linux", target_os = "android")) {
        Vec::new()
    } else {
        vec![0u8; 4096]
    };
    let mut recv_buf_v6 = if udp6.is_some() {
        vec![0u8; 4096]
    } else {
        Vec::new()
    };
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let mut batch_reader = LinuxUdpBatchReader::new();
    let mut outbound_dc_queue: VecDeque<PendingSend> = VecDeque::new();

    let mut message_open = false;
    let mut message_handshake_done = false;
    let mut control_open = false;
    let mut control_started = false;
    let mut input_open = false;
    let mut input_started = false;

    let neutral_frame = input::GamepadInputFrame::neutral(0);
    let mut input_state = InputLoopState {
        input_seq: 0,
        active_input_hold: None,
        live_gamepad_state: neutral_frame,
        last_sent_buttons: input::GamepadButtons::NONE,
        last_gamepad_sent: Instant::now() - Duration::from_secs(1),
        gamepad_dirty: false,
        neutral_tail_sends: 0,
        sleep_phase: None,
    };
    let mut test_button_pending = cfg.test_button;
    let mut test_button_fire_at: Option<Instant> = None;

    let mut video_ssrc: Option<Ssrc> = None;
    let mut pending_pli_request = false;
    let mut total_pli_sent: u64 = 0;
    let mut last_pli_sent = Instant::now() - Duration::from_secs(10);
    let mut clean_lan_secs: u32 = 0;
    let mut last_res_nudge = Instant::now() - Duration::from_secs(30);
    let remb_ceiling_kbps: u32 = cfg.max_video_bitrate_kbps.saturating_add(2_000).max(15_000);
    let mut remb_target_kbps: u32 = remb_ceiling_kbps;
    let mut remb_high_loss_secs: u32 = 0;
    let mut last_remb_sent = Instant::now() - Duration::from_secs(10);
    let mut video_analyzer = H264RtpAnalyzer::new(Instant::now());
    // 7 ms bounded LAN reorder window at home; when away from home (`!has_same_subnet_lan`),
    // seed WAN NACK window immediately and continuously scale with measured RTT in PeerStats.
    // Note: in-order packets ALWAYS emit with 0.0 ms added latency.
    let mut depacketizer = H264Depacketizer::new(Duration::from_millis(11));
    if !has_same_subnet_lan {
        depacketizer.configure_for_network(false, None);
    }
    let mut audio_packets_window: u64 = 0;
    let mut negotiated_dims: (u32, u32) = (pref_w, pref_h);
    let mut active_ice_banner = String::from("NEGOTIATING...");
    let mut active_remote_ip: Option<IpAddr> = None;
    let mut active_ice_is_lan = false;
    let mut active_ice_is_relay = false;
    let mut last_rtt_ms: Option<f64> = None;
    let mut last_live_line = String::from("[LIVE] Waiting for first stats window...");
    let mut ice_connected_at: Option<Instant> = None;

    let session_deadline = cfg.duration.map(|d| Instant::now() + d);
    // Split 4 ms (250 Hz active stick/edge flush) vs 8 ms (125 Hz steady hold) timers so steady
    // holds don't wake the network thread 125 extra no-op times/sec!
    let mut fast_input_tick = tokio::time::interval(Duration::from_millis(4));
    fast_input_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut steady_input_tick = tokio::time::interval(Duration::from_millis(8));
    steady_input_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // Reusable pinned sleep timer avoids allocating & inserting a new timer wheel entry on every UDP packet.
    let mut timer_sleep = std::pin::pin!(tokio::time::sleep(Duration::from_secs(1)));
    let mut fast_rx_streak: u8 = 0;
    let mut shutdown_sig = std::pin::pin!(wait_for_shutdown_signal());
    let mut should_exit = false;
    let mut exit_end_kind = SessionEndKind::Unknown;

    let srflx_summary = match local_srflx {
        Some((mapped, _)) => format!("srflx {mapped}"),
        None => "no STUN srflx".to_string(),
    };
    let v6_summary = if udp6.is_some() { "+IPv6" } else { "" };
    println!("[WEBRTC] Entering str0m Sans-I/O event loop (Ctrl+C to stop)...");
    emit_status(
        &sinks.status_tx,
        BootStatusEvent::Step {
            level: BootLogLevel::Ok,
            done: format!(
                "ICE loaded ({added_remote_count} remote, {lan_remote_count} LAN, {srflx_summary}{v6_summary})"
            ),
            next_busy: Some("Handshaking ICE + DTLS (str0m)...".into()),
        },
    );
    let mut first_video_rtp_seen = false;

    while !should_exit && rtc.is_alive() {
        // === Phase A: Drain poll_output() until Output::Timeout ===
        let next_timeout = loop {
            match rtc.poll_output() {
                Ok(Output::Timeout(t)) => break t,
                Ok(Output::Transmit(tx)) => {
                    if tx.destination.is_ipv6() {
                        if let Some((ref sock6, _)) = udp6 {
                            if let Err(e) = sock6.try_send_to(&tx.contents, tx.destination)
                                && e.kind() != std::io::ErrorKind::WouldBlock
                            {
                                debug!("UDP6 send_to {} error: {e}", tx.destination);
                            }
                        }
                    } else if let Err(e) = udp.try_send_to(&tx.contents, tx.destination)
                        && e.kind() != std::io::ErrorKind::WouldBlock
                    {
                        debug!("UDP send_to {} error: {e}", tx.destination);
                    }
                }
                Ok(Output::Event(ev)) => match ev {
                    Event::IceConnectionStateChange(state) => {
                        println!("[ICE] State -> {state:?}");
                        if matches!(
                            state,
                            IceConnectionState::Connected | IceConnectionState::Completed
                        ) && ice_connected_at.is_none()
                        {
                            ice_connected_at = Some(Instant::now());
                        }
                        if state == IceConnectionState::Disconnected {
                            println!("[ICE] Disconnected.");
                            exit_end_kind = SessionEndKind::IceDisconnected;
                            record_end_kind(&sinks.end_kind, SessionEndKind::IceDisconnected);
                            should_exit = true;
                        }
                    }
                    Event::Connected => {
                        println!("[WEBRTC] ICE + DTLS Connected! Waiting for DataChannels...");
                        emit_status(
                            &sinks.status_tx,
                            BootStatusEvent::Step {
                                level: BootLogLevel::Ok,
                                done: "ICE + DTLS connected!".into(),
                                next_busy: Some("Opening Xbox DataChannels...".into()),
                            },
                        );
                    }
                    Event::Closed => {
                        println!("[WEBRTC] Peer closed connection.");
                        exit_end_kind = SessionEndKind::PeerClosed;
                        record_end_kind(&sinks.end_kind, SessionEndKind::PeerClosed);
                        should_exit = true;
                    }
                    Event::ChannelOpen(id, label) => {
                        println!("[DC] Opened channel `{label}` ({id:?})");
                        if id == message_id && !message_open {
                            message_open = true;
                            enqueue_dc(
                                &mut outbound_dc_queue,
                                message_id,
                                false,
                                message::handshake_json().into_bytes(),
                            );
                        } else if id == control_id {
                            control_open = true;
                        } else if id == input_id {
                            input_open = true;
                        }
                    }
                    Event::ChannelData(cd) => {
                        if cd.id == message_id {
                            if let Ok(text) = std::str::from_utf8(&cd.data) {
                                debug!("[DC:message <-] {text}");
                                if let Some(action) =
                                    message::handle_inbound_message(text, pref_w, pref_h)
                                {
                                    match action {
                                        message::MessageChannelAction::HandshakeAcked(msgs) => {
                                            println!(
                                                "[DC:message] HandshakeAck received! Sending {} initial config messages...",
                                                msgs.len()
                                            );
                                            emit_status(
                                                &sinks.status_tx,
                                                BootStatusEvent::Step {
                                                    level: BootLogLevel::Ok,
                                                    done: format!(
                                                        "DataChannels online -> VideoPref {pref_w}x{pref_h}@60"
                                                    ),
                                                    next_busy: Some(
                                                        "Waiting for first H.264 IDR keyframe..."
                                                            .into(),
                                                    ),
                                                },
                                            );
                                            message_handshake_done = true;
                                            for m in msgs {
                                                enqueue_dc(
                                                    &mut outbound_dc_queue,
                                                    message_id,
                                                    false,
                                                    m.into_bytes(),
                                                );
                                            }
                                        }
                                        message::MessageChannelAction::Reply(reply) => {
                                            enqueue_dc(
                                                &mut outbound_dc_queue,
                                                message_id,
                                                false,
                                                reply.into_bytes(),
                                            );
                                        }
                                        message::MessageChannelAction::ServerDisconnect(reply) => {
                                            println!("[DC:message] Server initiated disconnect.");
                                            enqueue_dc(
                                                &mut outbound_dc_queue,
                                                message_id,
                                                false,
                                                reply.into_bytes(),
                                            );
                                            exit_end_kind = SessionEndKind::ServerDisconnect;
                                            record_end_kind(
                                                &sinks.end_kind,
                                                SessionEndKind::ServerDisconnect,
                                            );
                                            should_exit = true;
                                        }
                                        message::MessageChannelAction::Info { msg_type, target } => {
                                            debug!("[DC:message] {msg_type} target={target:?}");
                                        }
                                    }
                                }
                            }
                        } else if cd.id == input_id {
                            if let Some(report) = input::parse_inbound_report(&cd.data) {
                                match report {
                                    input::InboundInputReport::ServerMetadata { width, height } => {
                                        println!(
                                            "[DC:input] Xbox console output metadata: {width}x{height}"
                                        );
                                        if (width, height) != negotiated_dims {
                                            negotiated_dims = (width, height);
                                            if message_handshake_done {
                                                // Never downgrade our advertised preferred dimensions
                                                // below the user's requested target when lock_resolution is on.
                                                let (adv_w, adv_h) = if cfg.lock_resolution && !is_cloud {
                                                    (pref_w, pref_h)
                                                } else {
                                                    (width, height)
                                                };
                                                enqueue_dc(
                                                    &mut outbound_dc_queue,
                                                    message_id,
                                                    false,
                                                    message::dimensions_changed_json(adv_w, adv_h)
                                                        .into_bytes(),
                                                );
                                            }
                                        }
                                    }
                                    input::InboundInputReport::Vibration(v) => {
                                        if let Some(ref vib_tx) = sinks.vibration_tx {
                                            let _ = vib_tx.send(v);
                                        } else {
                                            println!(
                                                "[RUMBLE] pad={} L={:.0}% R={:.0}% LT={:.0}% RT={:.0}% dur={}ms",
                                                v.gamepad_index,
                                                v.left_motor_percent * 100.0,
                                                v.right_motor_percent * 100.0,
                                                v.left_trigger_motor_percent * 100.0,
                                                v.right_trigger_motor_percent * 100.0,
                                                v.duration_ms
                                            );
                                        }
                                    }
                                    input::InboundInputReport::Unknown { report_type, len } => {
                                        debug!(
                                            "[DC:input] Inbound report type={report_type} len={len}"
                                        );
                                    }
                                }
                            }
                        } else if cd.id == control_id
                            && let Ok(text) = std::str::from_utf8(&cd.data)
                        {
                            debug!("[DC:control <-] {text}");
                        }
                    }
                    Event::RtpPacket(pkt) => {
                        let pt_is_audio = audio_pts.contains(&pkt.header.payload_type);

                        if pt_is_audio {
                            audio_packets_window += 1;
                            if let Some(ref audio_tx) = sinks.audio_tx {
                                let _ = audio_tx.try_send(OpusAudioPacket {
                                    seq: pkt.header.sequence_number,
                                    payload: pkt.payload,
                                });
                            }
                        } else {
                            if !first_video_rtp_seen {
                                first_video_rtp_seen = true;
                                emit_status(
                                    &sinks.status_tx,
                                    BootStatusEvent::Step {
                                        level: BootLogLevel::Ok,
                                        done: "Receiving H.264 RTP video stream!".into(),
                                        next_busy: Some("Decoding first IDR keyframe...".into()),
                                    },
                                );
                            }
                            video_ssrc = Some(pkt.header.ssrc);
                            video_analyzer.on_rtp_packet(
                                pkt.timestamp,
                                pkt.header.sequence_number,
                                pkt.header.timestamp,
                                pkt.header.marker,
                                &pkt.payload,
                            );

                            if let Some(ref video_tx) = sinks.video_tx {
                                let dep_out = depacketizer.push_rtp(
                                    pkt.timestamp,
                                    pkt.header.sequence_number,
                                    pkt.header.timestamp,
                                    pkt.header.marker,
                                    &pkt.payload,
                                );
                                if dep_out.request_pli {
                                    pending_pli_request = true;
                                } else if dep_out.frames.iter().any(|au| au.is_keyframe) {
                                    // A clean IDR already recovered the decoder; drop any stale
                                    // deferred PLI so we don't trigger an unnecessary extra IDR.
                                    pending_pli_request = false;
                                }
                                if !dep_out.frames.is_empty() {
                                    // Drain recycled decode buffers once per emitted frame (60 Hz)
                                    // instead of on every RTP packet (~2500 Hz -> 40x fewer mpsc checks!)
                                    if let Some(ref buf_rx) = sinks.video_buf_rx {
                                        while let Ok(buf) = buf_rx.try_recv() {
                                            depacketizer.recycle_buffer(buf);
                                        }
                                    }
                                    for au in dep_out.frames {
                                        match video_tx.try_send(au) {
                                            Ok(()) => {}
                                            Err(TrySendError::Full(dropped_au)) => {
                                                // Decode thread fell behind: recycle buffer, drop frame & resync on IDR
                                                depacketizer.recycle_buffer(dropped_au.annex_b);
                                                debug!("Video decode queue full; requesting IDR resync");
                                                depacketizer.reset_wait_for_idr();
                                                pending_pli_request = true;
                                            }
                                            Err(TrySendError::Disconnected(_)) => {
                                                should_exit = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Event::PeerStats(stats) => {
                        if let Some(pair) = &stats.selected_candidate_pair {
                            let kind = if remote_relay_addrs.contains(&pair.remote.addr) {
                                IceRouteKind::Relay
                            } else {
                                classify_active_pair(pair.local.addr, pair.remote.addr)
                            };
                            active_ice_is_lan = kind == IceRouteKind::DirectLan;
                            active_ice_is_relay = kind == IceRouteKind::Relay;
                            active_remote_ip = Some(pair.remote.addr.ip());
                            active_ice_banner = format!(
                                "{}({} <-> {})",
                                kind.label(),
                                pair.local.addr,
                                pair.remote.addr
                            );
                            if let Some(rtt) = pair.current_round_trip_time {
                                last_rtt_ms = Some(rtt.as_secs_f64() * 1000.0);
                            }
                        }
                        if let Some(rtt) = stats.rtt
                            && last_rtt_ms.is_none()
                        {
                            last_rtt_ms = Some(rtt.as_secs_f64() * 1000.0);
                        }

                        // Keep Direct-LAN locked at 7ms/48pkts; scale WAN/5G NACK window to 1.5*RTT+10ms
                        if stats.selected_candidate_pair.is_some() {
                            depacketizer.configure_for_network(active_ice_is_lan, last_rtt_ms);
                        }

                        if let Some(vstats) = video_analyzer
                            .snapshot_and_reset(Instant::now(), Duration::from_millis(900))
                        {
                            let rtt_str = last_rtt_ms
                                .map(|ms| format!("{ms:.2}ms"))
                                .unwrap_or_else(|| "n/a".into());
                            let dc_status = format!(
                                "{}{}{}",
                                if message_handshake_done { "msg" } else { "-" },
                                if control_started { "+ctrl" } else { "" },
                                if input_started { "+inp" } else { "" },
                            );
                            last_live_line = format!(
                                "[LIVE] ICE={active_ice_banner} RTT={rtt_str} | VIDEO={:.1}fps {:.2}Mbps ({}x{} H264 IDR={} jit={:.2}ms gaps={}) | AUDIO={}pkt/s | DC={dc_status}",
                                vstats.fps,
                                vstats.bitrate_mbps,
                                negotiated_dims.0,
                                negotiated_dims.1,
                                vstats.idr_frames,
                                vstats.avg_frame_jitter_ms,
                                vstats.gaps,
                                audio_packets_window
                            );
                            if !cfg.interactive && !cfg.quiet_live_stdout {
                                println!("{last_live_line}");
                            }

                            // Direct-LAN 1440p recovery nudge: if Xbox ever downscaled below requested
                            // resolution after a brief Wi-Fi blip, re-assert VideoPreference once LAN
                            // has been clean for 3 consecutive seconds (rate-limited to once/10s).
                            if cfg.lock_resolution && active_ice_is_lan && !is_cloud && pref_h >= 1440
                            {
                                if vstats.gaps == 0 && last_rtt_ms.is_some_and(|r| r < 12.0) {
                                    clean_lan_secs = clean_lan_secs.saturating_add(1);
                                } else {
                                    clean_lan_secs = 0;
                                }
                                let observed_h = sinks
                                    .decoded_height
                                    .as_ref()
                                    .map(|a| a.load(Ordering::Relaxed))
                                    .filter(|&h| h > 0)
                                    .unwrap_or(negotiated_dims.1);
                                if observed_h > 0
                                    && observed_h < pref_h
                                    && clean_lan_secs >= 3
                                    && last_res_nudge.elapsed() >= Duration::from_secs(10)
                                    && control_started
                                    && message_handshake_done
                                {
                                    last_res_nudge = Instant::now();
                                    debug!(
                                        "[LOCK-1440P] Observed {}p < {}p on clean LAN -> re-asserting VideoPreference {}x{}@60",
                                        observed_h, pref_h, pref_w, pref_h
                                    );
                                    enqueue_dc(
                                        &mut outbound_dc_queue,
                                        control_id,
                                        false,
                                        control::video_preference_json(pref_w, pref_h, 60)
                                            .into_bytes(),
                                    );
                                    enqueue_dc(
                                        &mut outbound_dc_queue,
                                        message_id,
                                        false,
                                        message::dimensions_changed_json(pref_w, pref_h)
                                            .into_bytes(),
                                    );
                                }
                            }

                            // Update client-driven Direct-LAN REMB safety valve (ignores brief scan
                            // blips, steps down only if sustained real packet loss > 2% for >= 2s).
                            if disable_transport_cc {
                                let loss_frac = (vstats.gaps as f64)
                                    / (vstats.packets_per_sec + vstats.gaps as f64).max(1.0);
                                let (next_kbps, next_loss_secs) = update_remb_target_kbps(
                                    remb_target_kbps,
                                    remb_ceiling_kbps,
                                    loss_frac,
                                    remb_high_loss_secs,
                                );
                                remb_target_kbps = next_kbps;
                                remb_high_loss_secs = next_loss_secs;
                            }

                            if let Some(ref tel_tx) = sinks.telemetry_tx {
                                let _ = tel_tx.send(LiveSessionTelemetry {
                                    ice_route: active_ice_banner.clone(),
                                    remote_ip: active_remote_ip,
                                    is_direct_lan: active_ice_is_lan,
                                    is_relay: active_ice_is_relay,
                                    rtt_ms: last_rtt_ms,
                                    rx_fps: vstats.fps,
                                    bitrate_mbps: vstats.bitrate_mbps,
                                    jitter_ms: vstats.avg_frame_jitter_ms,
                                    gaps_window: vstats.gaps,
                                    gaps_total: video_analyzer.total_gaps,
                                    pli_count: total_pli_sent,
                                    audio_pps: audio_packets_window,
                                    socket_buf_info: socket_buf_info.clone(),
                                });
                            }
                            audio_packets_window = 0;
                        }
                    }
                    Event::MediaAdded(ma) => {
                        debug!(
                            "MediaAdded: mid={:?} kind={:?} dir={:?}",
                            ma.mid, ma.kind, ma.direction
                        );
                    }
                    other => {
                        debug!("str0m event: {other:?}");
                    }
                },
                Err(e) => {
                    drop(_keepalive_guard);
                    bail!("str0m poll_output error: {e}");
                }
            }
        };

        if should_exit || !rtc.is_alive() {
            break;
        }

        // Poll depacketizer LAN reorder deadline ONLY when a sequence gap is actively buffered
        if sinks.video_tx.is_some() && depacketizer.reorder_deadline().is_some() {
            let dep_out = depacketizer.poll_timeout(Instant::now());
            if dep_out.request_pli {
                pending_pli_request = true;
            }
            if let Some(ref video_tx) = sinks.video_tx {
                for au in dep_out.frames {
                    if let Err(TrySendError::Full(dropped_au)) = video_tx.try_send(au) {
                        depacketizer.recycle_buffer(dropped_au.annex_b);
                        depacketizer.reset_wait_for_idr();
                        pending_pli_request = true;
                    }
                }
            }
        }

        // Check deferred DataChannel bring-up sequence: message -> control -> input
        if message_handshake_done && control_open && !control_started {
            control_started = true;
            println!(
                "[DC:control] Starting controlV1 sequence (auth + gamepad0 + VideoPreference {}x{}@60)...",
                pref_w, pref_h
            );
            enqueue_dc(
                &mut outbound_dc_queue,
                control_id,
                false,
                control::authorization_request_json().into_bytes(),
            );
            enqueue_dc(
                &mut outbound_dc_queue,
                control_id,
                false,
                control::gamepad_changed_json(0, true).into_bytes(),
            );
            enqueue_dc(
                &mut outbound_dc_queue,
                control_id,
                false,
                control::video_preference_json(pref_w, pref_h, 60).into_bytes(),
            );
            enqueue_dc(
                &mut outbound_dc_queue,
                control_id,
                false,
                control::video_keyframe_requested_json(true).into_bytes(),
            );
        }

        if message_handshake_done && control_started && input_open && !input_started {
            input_started = true;
            input_state.input_seq = input_state.input_seq.wrapping_add(1);
            let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
            println!("[DC:input] Starting binary input channel (ClientMetadata + 250Hz edge / 125Hz steady loop)...");
            enqueue_dc(
                &mut outbound_dc_queue,
                input_id,
                true,
                input::encode_client_metadata(input_state.input_seq, uptime_ms, 1),
            );
            if cfg.interactive {
                println!(
                    "[READY] Interactive mode active (live log spam muted). Type commands + Enter:"
                );
                println!(
                    "        up | down | left | right | a | b | x | y | nexus | menu | view | s (stats) | k (keyframe) | q (quit)"
                );
            }
            if test_button_pending.is_some() {
                test_button_fire_at = Some(Instant::now() + Duration::from_millis(600));
            }
        }

        // === Phase B: Perform AT MOST ONE mutation on `rtc`, then loop back to drain ===
        // Priority 1: Flush one queued DataChannel message
        if let Some(msg) = outbound_dc_queue.pop_front()
            && let Some(mut ch) = rtc.channel(msg.channel_id)
        {
            match ch.write(msg.binary, msg.payload.as_slice()) {
                Ok(true) => {}
                Ok(false) => {
                    outbound_dc_queue.push_front(msg);
                }
                Err(e) => {
                    debug!("DataChannel write error: {e}");
                }
            }
            continue;
        }

        // Priority 2: Send RTCP PLI on unrecovered loss (adaptive 130-250ms cooldown).
        // When H264Depacketizer is active (playable mode), only fire PLI after the reorder/NACK window
        // actually expires — never prematurely on a single harmlessly reordered Wi-Fi packet!
        // Send ONLY RTCP PLI when the video SSRC is known (falling back to DataChannel controlV1 only
        // if SSRC is unavailable) so Xbox emits ONE clean IDR instead of two back-to-back ~110 KB IDRs.
        let analyzer_pli = video_analyzer.take_pli_request();
        let wants_pli = if sinks.video_tx.is_some() {
            pending_pli_request
        } else {
            pending_pli_request || analyzer_pli
        };
        let pli_cooldown = compute_pli_cooldown(last_rtt_ms);
        if wants_pli && last_pli_sent.elapsed() >= pli_cooldown {
            pending_pli_request = false;
            last_pli_sent = Instant::now();
            total_pli_sent += 1;
            if let Some(ssrc) = video_ssrc
                && let Some(rx) = rtc.direct_api().stream_rx(&ssrc)
            {
                rx.request_keyframe(KeyframeRequestKind::Pli);
                debug!("Sent RTCP PLI for video SSRC {ssrc:?}");
                continue;
            }
            if control_started {
                enqueue_dc(
                    &mut outbound_dc_queue,
                    control_id,
                    false,
                    control::video_keyframe_requested_json(true).into_bytes(),
                );
                debug!("Sent controlV1 keyframe fallback request (video SSRC unavailable)");
                continue;
            }
        }

        // Priority 2b: In Direct-LAN REMB-lock mode, periodically send client-estimated REMB
        // (every 500 ms) so Xbox stays locked at target bitrate across brief Wi-Fi scan blips.
        if disable_transport_cc
            && last_remb_sent.elapsed() >= Duration::from_millis(500)
            && let Some(ssrc) = video_ssrc
            && let Some(rx) = rtc.direct_api().stream_rx(&ssrc)
        {
            last_remb_sent = Instant::now();
            rx.request_remb(Bitrate::kbps(u64::from(remb_target_kbps)));
            debug!("Sent Direct-LAN REMB={remb_target_kbps} kbps for video SSRC {ssrc:?}");
            continue;
        }

        // Check optional session duration limit
        if let Some(deadline) = session_deadline
            && Instant::now() >= deadline
        {
            println!("[SESSION] Reached requested --duration limit.");
            break;
        }

        // === Phase C1: Non-blocking fast path (skips tokio::select! & timer churn during 1440p bursts) ===
        // Always prioritize outbound gamepad commands ahead of queued video packets so 30 Mbps video
        // bursts never delay a button press.
        if let Ok(cmd) = cmd_rx.try_recv() {
            if matches!(cmd, InputCommand::Quit) {
                exit_end_kind = SessionEndKind::UserQuit;
                record_end_kind(&sinks.end_kind, SessionEndKind::UserQuit);
            }
            apply_input_command(
                cmd,
                input_started,
                control_started,
                input_id,
                control_id,
                session_epoch,
                &last_live_line,
                &mut outbound_dc_queue,
                &mut input_state,
                &mut should_exit,
            );
            fast_rx_streak = 0;
            continue;
        }

        if fast_rx_streak < 24 {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                use std::os::unix::io::AsRawFd;
                if let Some((pkt_bytes, source, rx_time)) = batch_reader.pop_next() {
                    fast_rx_streak += 1;
                    ingest_udp_packet_at(&mut rtc, pkt_bytes, source, primary_local_addr, rx_time);
                    continue;
                }
                match udp.try_io(tokio::io::Interest::READABLE, || {
                    batch_reader.refill(udp.as_raw_fd())
                }) {
                    Ok(count) if count > 0 => {
                        if let Some((pkt_bytes, source, rx_time)) = batch_reader.pop_next() {
                            fast_rx_streak += 1;
                            ingest_udp_packet_at(
                                &mut rtc,
                                pkt_bytes,
                                source,
                                primary_local_addr,
                                rx_time,
                            );
                            continue;
                        }
                    }
                    Ok(_) => {
                        fast_rx_streak = 0;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        fast_rx_streak = 0;
                    }
                    Err(e) => {
                        fast_rx_streak = 0;
                        warn!("UDP recvmmsg error: {e}");
                    }
                }
            }
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            match udp.try_recv_from(&mut recv_buf) {
                Ok((n, source)) => {
                    fast_rx_streak += 1;
                    ingest_udp_packet(&mut rtc, &recv_buf[..n], source, primary_local_addr);
                    continue;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    fast_rx_streak = 0;
                }
                Err(e) => {
                    fast_rx_streak = 0;
                    warn!("UDP try_recv_from error: {e}");
                }
            }
            if let Some((ref sock6, primary_v6_addr)) = udp6 {
                match sock6.try_recv_from(&mut recv_buf_v6) {
                    Ok((n, source)) => {
                        fast_rx_streak += 1;
                        ingest_udp_packet(&mut rtc, &recv_buf_v6[..n], source, primary_v6_addr);
                        continue;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(e) => {
                        warn!("UDP6 try_recv_from error: {e}");
                    }
                }
            }
        } else {
            fast_rx_streak = 0;
        }

        // === Phase C2: Sleep cleanly in kernel until next UDP packet, timeout, input tick, or Ctrl+C ===
        let now = Instant::now();
        // Advance graceful sleep-pause state machine (fast ~80 ms Nexus tap + release so it
        // reaches the Xbox over LAN BEFORE NetworkManager tears down wlan0 on PrepareForSleep!)
        if let Some(phase) = input_state.sleep_phase {
            match phase {
                SleepDisconnectPhase::HoldingNexus {
                    next_repeat,
                    release_at,
                } => {
                    if now >= release_at {
                        input_state.input_seq = input_state.input_seq.wrapping_add(1);
                        let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                        let pkt = input::encode_single_gamepad_packet(
                            input_state.input_seq,
                            uptime_ms,
                            &neutral_frame,
                        );
                        enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                        input_state.last_gamepad_sent = now;
                        input_state.last_sent_buttons = input::GamepadButtons::NONE;
                        input_state.sleep_phase = Some(SleepDisconnectPhase::DrainingRelease {
                            repeat_sent: false,
                            repeat_at: now + Duration::from_millis(15),
                            exit_at: now + Duration::from_millis(35),
                        });
                        continue;
                    } else if now >= next_repeat {
                        input_state.input_seq = input_state.input_seq.wrapping_add(1);
                        let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                        let nexus_frame =
                            input::GamepadInputFrame::with_button(0, input::GamepadButtons::NEXUS);
                        let pkt = input::encode_single_gamepad_packet(
                            input_state.input_seq,
                            uptime_ms,
                            &nexus_frame,
                        );
                        enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                        input_state.last_gamepad_sent = now;
                        input_state.sleep_phase = Some(SleepDisconnectPhase::HoldingNexus {
                            next_repeat: now + Duration::from_millis(15),
                            release_at,
                        });
                        continue;
                    }
                }
                SleepDisconnectPhase::DrainingRelease {
                    repeat_sent,
                    repeat_at,
                    exit_at,
                } => {
                    if now >= exit_at {
                        println!("[POWER] Xbox Guide pause sent — disconnecting cleanly for sleep.");
                        break;
                    } else if !repeat_sent && now >= repeat_at {
                        input_state.input_seq = input_state.input_seq.wrapping_add(1);
                        let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                        let pkt = input::encode_single_gamepad_packet(
                            input_state.input_seq,
                            uptime_ms,
                            &neutral_frame,
                        );
                        enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                        input_state.last_gamepad_sent = now;
                        input_state.sleep_phase = Some(SleepDisconnectPhase::DrainingRelease {
                            repeat_sent: true,
                            repeat_at,
                            exit_at,
                        });
                        continue;
                    }
                }
            }
        }
        if now >= next_timeout {
            if let Err(e) = rtc.handle_input(Input::Timeout(now)) {
                bail!("str0m handle_input(Timeout) error: {e}");
            }
            continue;
        }
        // If recvmmsg still has buffered packets in user RAM, drain them immediately without epoll sleep
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if batch_reader.has_buffered() {
            continue;
        }

        let mut wait_duration = next_timeout
            .saturating_duration_since(now)
            .min(Duration::from_millis(250));
        if let Some(dep_deadline) = depacketizer.reorder_deadline() {
            let dep_wait = dep_deadline.saturating_duration_since(now);
            wait_duration = wait_duration.min(dep_wait);
        }
        if pending_pli_request {
            let pli_deadline = last_pli_sent + compute_pli_cooldown(last_rtt_ms);
            wait_duration = wait_duration.min(pli_deadline.saturating_duration_since(now));
        }
        if let Some(phase) = input_state.sleep_phase {
            let sleep_deadline = match phase {
                SleepDisconnectPhase::HoldingNexus {
                    next_repeat,
                    release_at,
                } => next_repeat.min(release_at),
                SleepDisconnectPhase::DrainingRelease {
                    repeat_sent,
                    repeat_at,
                    exit_at,
                } => {
                    if repeat_sent {
                        exit_at
                    } else {
                        repeat_at.min(exit_at)
                    }
                }
            };
            wait_duration = wait_duration.min(sleep_deadline.saturating_duration_since(now));
        }
        timer_sleep
            .as_mut()
            .reset(tokio::time::Instant::from_std(now + wait_duration));

        let need_fast_input_tick = input_started
            && (input_state.active_input_hold.is_some()
                || input_state.gamepad_dirty
                || test_button_fire_at.is_some());
        let need_steady_input_tick = input_started
            && !need_fast_input_tick
            && (input_state.live_gamepad_state != neutral_frame
                || input_state.neutral_tail_sends > 0);

        let _ = (audio_mid, video_mid);

        tokio::select! {
            biased;
            sig_name = &mut shutdown_sig => {
                println!("\n[SESSION] {sig_name} received, disconnecting cleanly...");
                exit_end_kind = SessionEndKind::UserQuit;
                record_end_kind(&sinks.end_kind, SessionEndKind::UserQuit);
                should_exit = true;
            }
            Some(cmd) = cmd_rx.recv() => {
                if matches!(cmd, InputCommand::Quit) {
                    exit_end_kind = SessionEndKind::UserQuit;
                    record_end_kind(&sinks.end_kind, SessionEndKind::UserQuit);
                }
                apply_input_command(
                    cmd,
                    input_started,
                    control_started,
                    input_id,
                    control_id,
                    session_epoch,
                    &last_live_line,
                    &mut outbound_dc_queue,
                    &mut input_state,
                    &mut should_exit,
                );
            }
            recv_res = wait_udp_rx(&udp, &mut recv_buf) => {
                match recv_res {
                    Ok(UdpWaitOutcome::Readable) => {
                        // Socket is readable: loop immediately to Phase C1 where recvmmsg()
                        // drains up to 24 datagrams in a single Linux syscall.
                    }
                    Ok(UdpWaitOutcome::Packet(n, source)) => {
                        ingest_udp_packet(&mut rtc, &recv_buf[..n], source, primary_local_addr);
                    }
                    Err(e) => {
                        warn!("UDP recv error: {e}");
                    }
                }
            }
            recv6_res = wait_udp6_rx(udp6.as_ref(), &mut recv_buf_v6), if udp6.is_some() => {
                match recv6_res {
                    Ok((n, source, primary_v6_addr)) => {
                        ingest_udp_packet(&mut rtc, &recv_buf_v6[..n], source, primary_v6_addr);
                    }
                    Err(e) => {
                        warn!("UDP6 recv error: {e}");
                    }
                }
            }
            _ = fast_input_tick.tick(), if need_fast_input_tick => {
                let now = Instant::now();
                if let (Some(btn), Some(fire_at)) = (test_button_pending, test_button_fire_at)
                    && now >= fire_at
                {
                    test_button_pending = None;
                    test_button_fire_at = None;
                    println!("[INPUT] Firing test button press (bitmask=0x{:04x}) for 120ms...", btn.0);
                    input_state.active_input_hold = Some((btn, now + Duration::from_millis(120)));
                }

                if let Some((buttons, release_at)) = input_state.active_input_hold {
                    input_state.input_seq = input_state.input_seq.wrapping_add(1);
                    let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                    if now < release_at {
                        let frame = input::GamepadInputFrame::with_button(0, buttons);
                        let pkt = input::encode_single_gamepad_packet(input_state.input_seq, uptime_ms, &frame);
                        enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                    } else {
                        let pkt = input::encode_single_gamepad_packet(input_state.input_seq, uptime_ms, &neutral_frame);
                        enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                        input_state.active_input_hold = None;
                        println!("[INPUT] Released test/interactive button (neutral frame sent).");
                    }
                    input_state.last_gamepad_sent = now;
                } else if input_state.gamepad_dirty
                    && now.saturating_duration_since(input_state.last_gamepad_sent) >= Duration::from_millis(4)
                {
                    // Flush pending coalesced analog stick movement at up to 250 Hz (0 heap allocs!)
                    input_state.input_seq = input_state.input_seq.wrapping_add(1);
                    let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                    let pkt = input::encode_single_gamepad_packet(
                        input_state.input_seq,
                        uptime_ms,
                        &input_state.live_gamepad_state,
                    );
                    enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                    input_state.last_gamepad_sent = now;
                    input_state.last_sent_buttons = input_state.live_gamepad_state.buttons;
                    input_state.gamepad_dirty = false;
                }
            }
            _ = steady_input_tick.tick(), if need_steady_input_tick => {
                let now = Instant::now();
                if input_state.live_gamepad_state != neutral_frame
                    && now.saturating_duration_since(input_state.last_gamepad_sent) >= Duration::from_millis(8)
                {
                    // Steady 125 Hz cadence while sticks/buttons/triggers are held active (0 heap allocs!)
                    input_state.input_seq = input_state.input_seq.wrapping_add(1);
                    let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                    let pkt = input::encode_single_gamepad_packet(
                        input_state.input_seq,
                        uptime_ms,
                        &input_state.live_gamepad_state,
                    );
                    enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                    input_state.last_gamepad_sent = now;
                    input_state.last_sent_buttons = input_state.live_gamepad_state.buttons;
                } else if input_state.neutral_tail_sends > 0
                    && now.saturating_duration_since(input_state.last_gamepad_sent) >= Duration::from_millis(8)
                {
                    input_state.neutral_tail_sends -= 1;
                    input_state.input_seq = input_state.input_seq.wrapping_add(1);
                    let uptime_ms = session_epoch.elapsed().as_secs_f64() * 1000.0;
                    let pkt = input::encode_single_gamepad_packet(
                        input_state.input_seq,
                        uptime_ms,
                        &input_state.live_gamepad_state,
                    );
                    enqueue_live_gamepad(&mut outbound_dc_queue, input_id, pkt);
                    input_state.last_gamepad_sent = now;
                }
            }
            _ = &mut timer_sleep => {
                if let Err(e) = rtc.handle_input(Input::Timeout(Instant::now())) {
                    bail!("str0m handle_input(Timeout) error: {e}");
                }
            }
        }
    }

    drop(_keepalive_guard);

    println!();
    println!("=== Session Summary ===");
    println!("ICE Path:         {active_ice_banner}");
    println!(
        "Last STUN RTT:    {}",
        last_rtt_ms
            .map(|ms| format!("{ms:.2} ms"))
            .unwrap_or_else(|| "n/a".into())
    );
    println!(
        "Console Metadata: {}x{}",
        negotiated_dims.0, negotiated_dims.1
    );
    println!(
        "Video Totals:     {} frames | {} IDR | {} SPS | {} PPS | {} RTP packets | {} seq gaps",
        video_analyzer.total_frames,
        video_analyzer.total_idr_frames,
        video_analyzer.total_sps,
        video_analyzer.total_pps,
        video_analyzer.total_packets,
        video_analyzer.total_gaps
    );

    if ice_connected_at.is_none()
        && exit_end_kind != SessionEndKind::UserQuit
        && cfg.duration.is_none()
    {
        if local_srflx_ip.is_none() && udp6.is_none() {
            bail!(
                "ICE handshake timed out (STUN public IP lookup failed — UDP 3478 may be blocked on this network)."
            );
        }
        if proven_remote_wan {
            bail!(
                "ICE handshake timed out over remote WAN (no P2P UDP reply from Xbox; home or remote router NAT/UPnP may be blocking UDP)."
            );
        }
        bail!(
            "ICE handshake timed out before connecting to {} (state={}).",
            cfg.console_name,
            exit_end_kind.label()
        );
    }

    Ok(Some((rtc, udp, udp6)))
}

async fn wait_udp6_rx(
    udp6: Option<&(UdpSocket, SocketAddr)>,
    buf: &mut [u8],
) -> std::io::Result<(usize, SocketAddr, SocketAddr)> {
    match udp6 {
        Some((sock, primary_v6)) => {
            let (n, src) = sock.recv_from(buf).await?;
            Ok((n, src, *primary_v6))
        }
        None => std::future::pending().await,
    }
}

enum UdpWaitOutcome {
    #[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
    Readable,
    #[cfg_attr(any(target_os = "linux", target_os = "android"), allow(dead_code))]
    Packet(usize, SocketAddr),
}

#[cfg(any(target_os = "linux", target_os = "android"))]
async fn wait_udp_rx(udp: &UdpSocket, _buf: &mut [u8]) -> std::io::Result<UdpWaitOutcome> {
    udp.readable().await?;
    Ok(UdpWaitOutcome::Readable)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
async fn wait_udp_rx(udp: &UdpSocket, buf: &mut [u8]) -> std::io::Result<UdpWaitOutcome> {
    let (n, src) = udp.recv_from(buf).await?;
    Ok(UdpWaitOutcome::Packet(n, src))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
const UDP_BATCH_SIZE: usize = 24;
#[cfg(any(target_os = "linux", target_os = "android"))]
const UDP_SLOT_SIZE: usize = 2048;
#[cfg(any(target_os = "linux", target_os = "android"))]
const UDP_CMSG_SIZE: usize = 64;
#[cfg(any(target_os = "linux", target_os = "android"))]
const SCM_TIMESTAMPNS: libc::c_int = 35;

/// Converts a kernel `SCM_TIMESTAMPNS` (`CLOCK_REALTIME`) packet timestamp into a monotonic
/// `Instant` anchored to `(batch_instant, batch_realtime)`, clamping age to `0..=50 ms` to
/// protect against NTP steps and enforcing strict monotonicity (`>= last_rx_instant`).
#[cfg(unix)]
#[cfg_attr(not(any(target_os = "linux", target_os = "android", test)), allow(dead_code))]
fn resolve_kernel_rx_instant(
    batch_instant: Instant,
    batch_realtime: libc::timespec,
    pkt_ts: libc::timespec,
    last_rx_instant: Instant,
) -> Instant {
    const MAX_KERNEL_AGE_NS: i128 = 50_000_000; // 50 ms NTP / clock-step guard
    let delta_ns = (i128::from(batch_realtime.tv_sec) - i128::from(pkt_ts.tv_sec)) * 1_000_000_000
        + (i128::from(batch_realtime.tv_nsec) - i128::from(pkt_ts.tv_nsec));
    let age_ns = delta_ns.clamp(0, MAX_KERNEL_AGE_NS) as u64;
    let candidate = batch_instant
        .checked_sub(Duration::from_nanos(age_ns))
        .unwrap_or(batch_instant);
    candidate.max(last_rx_instant)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[repr(align(16))]
#[derive(Clone, Copy)]
struct AlignedCmsg([u8; UDP_CMSG_SIZE]);

/// Zero-allocation Linux/Android `recvmmsg(2)` batch UDP receiver with kernel `SCM_TIMESTAMPNS`
/// NIC RX timestamps.
///
/// Drains up to 24 incoming WebRTC/RTP datagrams per single kernel syscall during 1440p keyframe
/// bursts while extracting the exact kernel NIC arrival timestamp for each datagram so `str0m`
/// RTT, TWCC/jitter, and depacketizer arrival measurements exclude userspace scheduling jitter.
#[cfg(any(target_os = "linux", target_os = "android"))]
struct LinuxUdpBatchReader {
    bufs: Box<[[u8; UDP_SLOT_SIZE]; UDP_BATCH_SIZE]>,
    addrs: Box<[libc::sockaddr_in; UDP_BATCH_SIZE]>,
    #[allow(dead_code)] // Owned backing storage referenced by `msgs[i].msg_hdr.msg_control`
    cmsgs: Box<[AlignedCmsg; UDP_BATCH_SIZE]>,
    #[allow(dead_code)] // Owned backing storage referenced by `msgs[i].msg_hdr.msg_iov`
    iovecs: Box<[libc::iovec; UDP_BATCH_SIZE]>,
    msgs: Box<[libc::mmsghdr; UDP_BATCH_SIZE]>,
    pos: usize,
    len: usize,
    prev_len: usize,
    batch_instant: Instant,
    batch_realtime: libc::timespec,
    last_rx_instant: Instant,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
impl LinuxUdpBatchReader {
    fn new() -> Self {
        let mut bufs = Box::new([[0u8; UDP_SLOT_SIZE]; UDP_BATCH_SIZE]);
        let mut addrs: Box<[libc::sockaddr_in; UDP_BATCH_SIZE]> =
            Box::new(unsafe { std::mem::zeroed() });
        let mut cmsgs = Box::new([AlignedCmsg([0u8; UDP_CMSG_SIZE]); UDP_BATCH_SIZE]);
        let mut iovecs: Box<[libc::iovec; UDP_BATCH_SIZE]> =
            Box::new(unsafe { std::mem::zeroed() });
        let mut msgs: Box<[libc::mmsghdr; UDP_BATCH_SIZE]> =
            Box::new(unsafe { std::mem::zeroed() });

        for i in 0..UDP_BATCH_SIZE {
            iovecs[i].iov_base = bufs[i].as_mut_ptr().cast();
            iovecs[i].iov_len = UDP_SLOT_SIZE;
            msgs[i].msg_hdr.msg_name = (&mut addrs[i] as *mut libc::sockaddr_in).cast();
            msgs[i].msg_hdr.msg_namelen = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
            msgs[i].msg_hdr.msg_iov = &mut iovecs[i];
            msgs[i].msg_hdr.msg_iovlen = 1;
            msgs[i].msg_hdr.msg_control = cmsgs[i].0.as_mut_ptr().cast();
            msgs[i].msg_hdr.msg_controllen = UDP_CMSG_SIZE as _;
        }

        let now = Instant::now();
        let mut rt_now: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe {
            let _ = libc::clock_gettime(libc::CLOCK_REALTIME, &mut rt_now);
        }

        Self {
            bufs,
            addrs,
            cmsgs,
            iovecs,
            msgs,
            pos: 0,
            len: 0,
            prev_len: 0,
            batch_instant: now,
            batch_realtime: rt_now,
            last_rx_instant: now,
        }
    }

    fn has_buffered(&self) -> bool {
        self.pos < self.len
    }

    fn refill(&mut self, fd: std::os::unix::io::RawFd) -> std::io::Result<usize> {
        self.pos = 0;
        self.len = 0;
        let namelen = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
        // Only reset slots actually overwritten by the previous recvmmsg() call.
        for msg in &mut self.msgs[..self.prev_len] {
            msg.msg_hdr.msg_namelen = namelen;
            msg.msg_hdr.msg_controllen = UDP_CMSG_SIZE as _;
            msg.msg_hdr.msg_flags = 0;
            msg.msg_len = 0;
        }
        #[cfg(target_os = "linux")]
        let timeout_ptr: *mut libc::timespec = std::ptr::null_mut();
        #[cfg(target_os = "android")]
        let timeout_ptr: *const libc::timespec = std::ptr::null();
        let n = unsafe {
            libc::recvmmsg(
                fd,
                self.msgs.as_mut_ptr(),
                UDP_BATCH_SIZE as libc::c_uint,
                libc::MSG_DONTWAIT,
                timeout_ptr,
            )
        };
        if n < 0 {
            self.prev_len = 0;
            return Err(std::io::Error::last_os_error());
        }
        self.len = (n as usize).min(UDP_BATCH_SIZE);
        self.prev_len = self.len;
        if self.len > 0 {
            self.batch_instant = Instant::now();
            unsafe {
                let _ = libc::clock_gettime(libc::CLOCK_REALTIME, &mut self.batch_realtime);
            }
        }
        Ok(self.len)
    }

    fn extract_rx_instant(&mut self, idx: usize) -> Instant {
        let mut parsed_ts: Option<libc::timespec> = None;
        let hdr = &self.msgs[idx].msg_hdr as *const libc::msghdr;
        unsafe {
            let mut cmsg = libc::CMSG_FIRSTHDR(hdr);
            let min_len = libc::CMSG_LEN(std::mem::size_of::<libc::timespec>() as u32) as usize;
            while !cmsg.is_null() {
                if (*cmsg).cmsg_level == libc::SOL_SOCKET
                    && (*cmsg).cmsg_type == SCM_TIMESTAMPNS
                    && ((*cmsg).cmsg_len as usize) >= min_len
                {
                    let data = libc::CMSG_DATA(cmsg).cast::<libc::timespec>();
                    parsed_ts = Some(std::ptr::read_unaligned(data));
                    break;
                }
                cmsg = libc::CMSG_NXTHDR(hdr, cmsg);
            }
        }
        let rx_time = match parsed_ts {
            Some(pkt_ts) => resolve_kernel_rx_instant(
                self.batch_instant,
                self.batch_realtime,
                pkt_ts,
                self.last_rx_instant,
            ),
            None => self.batch_instant.max(self.last_rx_instant),
        };
        self.last_rx_instant = rx_time;
        rx_time
    }

    fn pop_next(&mut self) -> Option<(&[u8], SocketAddr, Instant)> {
        while self.pos < self.len {
            let idx = self.pos;
            self.pos += 1;
            let n = (self.msgs[idx].msg_len as usize).min(UDP_SLOT_SIZE);
            let sa = self.addrs[idx];
            if sa.sin_family as i32 == libc::AF_INET {
                let ip = Ipv4Addr::from(u32::from_be(sa.sin_addr.s_addr));
                let port = u16::from_be(sa.sin_port);
                let rx_time = self.extract_rx_instant(idx);
                return Some((
                    &self.bufs[idx][..n],
                    SocketAddr::V4(SocketAddrV4::new(ip, port)),
                    rx_time,
                ));
            }
        }
        None
    }
}

async fn wait_for_cancel_cmd(cmd_rx: &mut mpsc::UnboundedReceiver<InputCommand>) {
    while let Some(cmd) = cmd_rx.recv().await {
        if matches!(
            cmd,
            InputCommand::Quit | InputCommand::PauseAndSleepDisconnect
        ) {
            return;
        }
    }
}

/// Smart Direct-LAN REMB safety valve: holds target bitrate steady across brief `<100 ms`
/// Wi-Fi scan / IDR blips, backs off smoothly only if sustained real packet loss exceeds 2%
/// for `>= 2` consecutive seconds, and ramps back up cleanly once loss drops below 0.5%.
pub(crate) fn update_remb_target_kbps(
    cur_kbps: u32,
    ceiling_kbps: u32,
    loss_frac: f64,
    high_loss_secs: u32,
) -> (u32, u32) {
    let floor_kbps = 12_000u32.min(ceiling_kbps);
    if loss_frac > 0.02 {
        let secs = high_loss_secs.saturating_add(1);
        if secs >= 2 {
            let lowered = ((u64::from(cur_kbps) * 80) / 100) as u32;
            (lowered.max(floor_kbps), secs)
        } else {
            (cur_kbps, secs)
        }
    } else if loss_frac < 0.005 {
        let raised = ((u64::from(cur_kbps) * 110) / 100).max(u64::from(cur_kbps) + 1_000) as u32;
        (raised.min(ceiling_kbps), 0)
    } else {
        (cur_kbps, 0)
    }
}

/// Computes the adaptive minimum cooldown between consecutive recovery PLI requests.
///
/// Sized above Xbox's ~70 ms IDR turnaround plus 3x RTT (`130..=250 ms`) so an in-flight
/// keyframe never triggers a duplicate PLI, while avoiding 500–962 ms freezes on back-to-back drops.
pub(crate) fn compute_pli_cooldown(rtt_ms: Option<f64>) -> Duration {
    let rtt = rtt_ms.unwrap_or(20.0).max(0.0);
    let ms = (rtt * 3.0 + 110.0).clamp(130.0, 250.0).round() as u64;
    Duration::from_millis(ms)
}

async fn wait_for_shutdown_signal() -> &'static str {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut sigterm) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => "SIGINT (Ctrl+C)",
                _ = sigterm.recv() => "SIGTERM (Steam/OS exit)",
            }
        } else {
            let _ = tokio::signal::ctrl_c().await;
            "SIGINT (Ctrl+C)"
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        "SIGINT (Ctrl+C)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pli_cooldown_scales_safely_with_rtt() {
        assert_eq!(compute_pli_cooldown(Some(2.0)), Duration::from_millis(130));
        assert_eq!(compute_pli_cooldown(Some(5.0)), Duration::from_millis(130));
        assert_eq!(compute_pli_cooldown(Some(20.0)), Duration::from_millis(170));
        assert_eq!(compute_pli_cooldown(Some(40.0)), Duration::from_millis(230));
        assert_eq!(compute_pli_cooldown(Some(100.0)), Duration::from_millis(250));
        assert_eq!(compute_pli_cooldown(None), Duration::from_millis(170));
    }

    #[test]
    fn remb_safety_valve_ignores_single_blip_and_backs_off_on_sustained_loss() {
        // Single-second loss blip must NOT drop target bitrate
        assert_eq!(update_remb_target_kbps(32_000, 32_000, 0.04, 0), (32_000, 1));
        // Second consecutive second of >2% loss steps down cleanly by 20%
        assert_eq!(update_remb_target_kbps(32_000, 32_000, 0.04, 1), (25_600, 2));
        // Clean recovery ramps smoothly back up toward ceiling
        let (ramped, secs) = update_remb_target_kbps(25_600, 32_000, 0.0, 2);
        assert!(ramped > 25_600 && ramped <= 32_000 && secs == 0);
        // Never drops below 12 Mbps floor
        assert_eq!(update_remb_target_kbps(12_000, 32_000, 0.10, 3), (12_000, 4));
    }

    #[cfg(unix)]
    #[test]
    fn kernel_rx_timestamp_converts_clamps_and_stays_monotonic() {
        let base = Instant::now();
        let batch_inst = base + Duration::from_millis(100);
        let batch_rt = libc::timespec {
            tv_sec: 1_700_000_010,
            tv_nsec: 500_000_000,
        };
        // Normal packet arriving 2.5 ms before recvmmsg returned
        let pkt_normal = libc::timespec {
            tv_sec: 1_700_000_010,
            tv_nsec: 497_500_000,
        };
        let t1 = resolve_kernel_rx_instant(batch_inst, batch_rt, pkt_normal, base);
        assert_eq!(batch_inst.duration_since(t1), Duration::from_micros(2_500));

        // NTP backward jump (packet appears 5 seconds old) -> clamped safely to 50 ms
        let pkt_stale = libc::timespec {
            tv_sec: 1_700_000_005,
            tv_nsec: 500_000_000,
        };
        let t_clamped = resolve_kernel_rx_instant(batch_inst, batch_rt, pkt_stale, base);
        assert_eq!(batch_inst.duration_since(t_clamped), Duration::from_millis(50));

        // Packet with future timestamp (clock skew) -> clamped to 0 age (batch_inst)
        let pkt_future = libc::timespec {
            tv_sec: 1_700_000_011,
            tv_nsec: 0,
        };
        let t_fut = resolve_kernel_rx_instant(batch_inst, batch_rt, pkt_future, base);
        assert_eq!(t_fut, batch_inst);

        // Monotonic guard: older packet after t1 must never go backwards before t1
        let pkt_older = libc::timespec {
            tv_sec: 1_700_000_010,
            tv_nsec: 490_000_000,
        };
        let t_mono = resolve_kernel_rx_instant(batch_inst, batch_rt, pkt_older, t1);
        assert_eq!(t_mono, t1);
    }
}
