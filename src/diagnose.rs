use crate::config::{default_report_path, default_session_log_path};
use crate::render::hud::read_system_power_watts;
use crate::video::decoder::VideoDecoder;
use crate::webrtc::lan::discover_local_ipv4_interfaces;
use crate::xhome::wake::ping_xbox_udp;
use anyhow::Result;
use chrono::Utc;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_SAMPLES: usize = 30_000;

/// Accumulates session-wide latency, network, decode, present, audio, and power telemetry
/// and generates an actionable post-session optimization report.
#[derive(Debug)]
pub struct SessionDiagnostics {
    started_at: Instant,
    pub console_name: String,
    pub ice_route: String,
    pub is_direct_lan: bool,
    pub is_relay: bool,
    pub decode_backend: String,
    pub is_hw_decode: bool,
    pub render_backend: String,
    pub audio_backend: String,
    pub video_dims: (u32, u32),
    pub display_mode: String,
    pub rtt_ms: Vec<f64>,
    pub jitter_ms: Vec<f64>,
    pub bitrate_mbps: Vec<f64>,
    pub rx_fps: Vec<f64>,
    pub presented_fps: Vec<f64>,
    pub reasm_ms: Vec<f64>,
    pub decode_ms: Vec<f64>,
    pub wake_ms: Vec<f64>,
    pub pace_ms: Vec<f64>,
    pub present_ms: Vec<f64>,
    pub client_cpu_ms: Vec<f64>,
    pub fence_ms: Vec<f64>,
    pub acquire_ms: Vec<f64>,
    pub submit_ms: Vec<f64>,
    pub present_call_ms: Vec<f64>,
    pub present_dt_ms: Vec<f64>,
    pub au_interval_ms: Vec<f64>,
    pub power_watts: Vec<f64>,
    pub total_frames_decoded: u64,
    pub total_frames_presented: u64,
    pub total_stale_dropped: u64,
    pub total_decode_errors: u64,
    pub vcn_busy_handoffs: u64,
    pub gpu_sync_mode: String,
    pub gpu_sync_exports: u64,
    pub gpu_sync_fallbacks: u64,
    pub color_range_label: String,
    pub total_rtp_gaps: u64,
    pub total_pli_requests: u64,
    pub audio_packets: u64,
    pub audio_plc: u64,
    pub audio_underruns: u64,
    pub audio_drift_trims: u64,
}

impl SessionDiagnostics {
    pub fn new(
        console_name: String,
        decode_backend: String,
        is_hw_decode: bool,
        render_backend: String,
        audio_backend: String,
    ) -> Self {
        Self {
            started_at: Instant::now(),
            console_name,
            ice_route: "UNKNOWN".into(),
            is_direct_lan: false,
            is_relay: false,
            decode_backend,
            is_hw_decode,
            render_backend,
            audio_backend,
            video_dims: (0, 0),
            display_mode: String::new(),
            rtt_ms: Vec::with_capacity(512),
            jitter_ms: Vec::with_capacity(512),
            bitrate_mbps: Vec::with_capacity(512),
            rx_fps: Vec::with_capacity(512),
            presented_fps: Vec::with_capacity(512),
            reasm_ms: Vec::with_capacity(2048),
            decode_ms: Vec::with_capacity(2048),
            wake_ms: Vec::with_capacity(2048),
            pace_ms: Vec::with_capacity(2048),
            present_ms: Vec::with_capacity(2048),
            client_cpu_ms: Vec::with_capacity(2048),
            fence_ms: Vec::with_capacity(2048),
            acquire_ms: Vec::with_capacity(2048),
            submit_ms: Vec::with_capacity(2048),
            present_call_ms: Vec::with_capacity(2048),
            present_dt_ms: Vec::with_capacity(2048),
            au_interval_ms: Vec::with_capacity(2048),
            power_watts: Vec::with_capacity(512),
            total_frames_decoded: 0,
            total_frames_presented: 0,
            total_stale_dropped: 0,
            total_decode_errors: 0,
            vcn_busy_handoffs: 0,
            gpu_sync_mode: "N/A".into(),
            gpu_sync_exports: 0,
            gpu_sync_fallbacks: 0,
            color_range_label: "unknown".into(),
            total_rtp_gaps: 0,
            total_pli_requests: 0,
            audio_packets: 0,
            audio_plc: 0,
            audio_underruns: 0,
            audio_drift_trims: 0,
        }
    }

    pub fn push_sample(target: &mut Vec<f64>, val: f64) {
        if target.len() < MAX_SAMPLES && val.is_finite() {
            target.push(val);
        }
    }

    pub fn format_report(&self) -> String {
        let dur_secs = self.started_at.elapsed().as_secs_f64();
        let rtt_stats = StatSummary::from_slice(&self.rtt_ms);
        let rtt_spikes_15 = self.rtt_ms.iter().filter(|&&v| v > 15.0).count();
        let jit_stats = StatSummary::from_slice(&self.jitter_ms);
        let br_stats = StatSummary::from_slice(&self.bitrate_mbps);
        let rx_fps_stats = StatSummary::from_slice(&self.rx_fps);
        let pres_fps_stats = StatSummary::from_slice(&self.presented_fps);
        let reasm_stats = StatSummary::from_slice(&self.reasm_ms);
        let dec_stats = StatSummary::from_slice(&self.decode_ms);
        let wake_stats = StatSummary::from_slice(&self.wake_ms);
        let pace_stats = StatSummary::from_slice(&self.pace_ms);
        let pres_stats = StatSummary::from_slice(&self.present_ms);
        let cli_stats = StatSummary::from_slice(&self.client_cpu_ms);
        let fence_stats = StatSummary::from_slice(&self.fence_ms);
        let acq_stats = StatSummary::from_slice(&self.acquire_ms);
        let sub_stats = StatSummary::from_slice(&self.submit_ms);
        let pres_call_stats = StatSummary::from_slice(&self.present_call_ms);
        let pres_pacing = PacingStats::from_slice(&self.present_dt_ms);
        let au_pacing = PacingStats::from_slice(&self.au_interval_ms);
        let pwr_stats = StatSummary::from_slice(&self.power_watts);

        let mut out = String::new();
        out.push_str("=== XSTREAM SESSION DIAGNOSTIC REPORT ===\n");
        out.push_str(&format!("Timestamp (UTC):  {}\n", Utc::now().to_rfc3339()));
        out.push_str(&format!(
            "Platform:         {} / {}\n",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
        out.push_str(&format!("Console:          {}\n", self.console_name));
        out.push_str(&format!("Duration:         {dur_secs:.1} s\n"));
        out.push_str(&format!("ICE Route:        {}\n", self.ice_route));
        out.push_str(&format!("Video Decode:     {}\n", self.decode_backend));
        out.push_str(&format!("Video Render:     {}\n", self.render_backend));
        if !self.display_mode.is_empty() {
            out.push_str(&format!("Display Mode:     {}\n", self.display_mode));
        }
        out.push_str(&format!("Audio Output:     {}\n", self.audio_backend));
        out.push_str(&format!(
            "Video Stream:     {}x{} | rx_fps avg={:.1} | pres_fps avg={:.1} | bitrate avg={:.2} Mbps (max {:.2})\n",
            self.video_dims.0,
            self.video_dims.1,
            rx_fps_stats.avg,
            pres_fps_stats.avg,
            br_stats.avg,
            br_stats.max
        ));
        out.push_str(&format!(
            "Network RTT:      min={:.2}ms avg={:.2}ms p95={:.2}ms max={:.2}ms spikes(>15ms)={rtt_spikes_15}\n",
            rtt_stats.min, rtt_stats.avg, rtt_stats.p95, rtt_stats.max
        ));
        out.push_str(&format!(
            "Frame Jitter:     avg={:.2}ms p95={:.2}ms max={:.2}ms | RTP gaps={} | PLI={}\n",
            jit_stats.avg, jit_stats.p95, jit_stats.max, self.total_rtp_gaps, self.total_pli_requests
        ));
        out.push_str(&format!(
            "Client Latency:   reasm avg={:.2}ms (p95 {:.2}ms max {:.2}ms) | dec avg={:.2}ms (p95 {:.2}ms max {:.2}ms) | pres avg={:.2}ms (p95 {:.2}ms max {:.2}ms)\n",
            reasm_stats.avg,
            reasm_stats.p95,
            reasm_stats.max,
            dec_stats.avg,
            dec_stats.p95,
            dec_stats.max,
            pres_stats.avg,
            pres_stats.p95,
            pres_stats.max
        ));
        if wake_stats.count > 0 {
            out.push_str(&format!(
                "Wake Latency:     min={:.2}ms avg={:.2}ms p95={:.2}ms max={:.2}ms (decoded -> main thread take)\n",
                wake_stats.min, wake_stats.avg, wake_stats.p95, wake_stats.max
            ));
        }
        if pace_stats.count > 0 {
            out.push_str(&format!(
                "Pace Hold:        min={:.2}ms avg={:.2}ms p95={:.2}ms max={:.2}ms (intentional micro-pacer smoothing)\n",
                pace_stats.min, pace_stats.avg, pace_stats.p95, pace_stats.max
            ));
        }
        if cli_stats.count > 0 {
            out.push_str(&format!(
                "Client CPU Total: min={:.2}ms avg={:.2}ms p95={:.2}ms max={:.2}ms (assembled -> present submit)\n",
                cli_stats.min, cli_stats.avg, cli_stats.p95, cli_stats.max
            ));
        }
        if self.gpu_sync_mode != "N/A" {
            let busy_pct = if self.total_frames_decoded > 0 {
                (self.vcn_busy_handoffs as f64 / self.total_frames_decoded as f64) * 100.0
            } else {
                0.0
            };
            out.push_str(&format!(
                "VCN->VK Sync:     mode={} | gpu_exports={} fallbacks={} | vcn_still_decoding={}/{} ({:.1}%) | color={}\n",
                self.gpu_sync_mode,
                self.gpu_sync_exports,
                self.gpu_sync_fallbacks,
                self.vcn_busy_handoffs,
                self.total_frames_decoded,
                busy_pct,
                self.color_range_label
            ));
        }
        if acq_stats.count > 0 {
            out.push_str(&format!(
                "Present Stages:   fence avg={:.2}ms (p95 {:.2} max {:.2}) | acq avg={:.2}ms (p95 {:.2} max {:.2}) | sub avg={:.2}ms (p95 {:.2} max {:.2}) | qpres avg={:.2}ms (p95 {:.2} max {:.2})\n",
                fence_stats.avg,
                fence_stats.p95,
                fence_stats.max,
                acq_stats.avg,
                acq_stats.p95,
                acq_stats.max,
                sub_stats.avg,
                sub_stats.p95,
                sub_stats.max,
                pres_call_stats.avg,
                pres_call_stats.p95,
                pres_call_stats.max
            ));
        }
        if pres_pacing.count > 0 {
            out.push_str(&format!(
                "Present Spacing:  min={:.2}ms p50={:.2}ms avg={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms | sd={:.2}ms mean|Δ|={:.2}ms zigzag(>3ms)={:.1}% ({}) 90Hz-cadence={:.1}% ({})\n",
                pres_pacing.min,
                pres_pacing.p50,
                pres_pacing.avg,
                pres_pacing.p95,
                pres_pacing.p99,
                pres_pacing.max,
                pres_pacing.stddev,
                pres_pacing.mean_abs_delta,
                pres_pacing.zigzag_pct,
                pres_pacing.zigzag_pairs,
                pres_pacing.sawtooth_90hz_pct,
                pres_pacing.sawtooth_90hz_pairs
            ));
        }
        if au_pacing.count > 0 {
            out.push_str(&format!(
                "Arrival Spacing:  min={:.2}ms p50={:.2}ms avg={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms | sd={:.2}ms mean|Δ|={:.2}ms zigzag(>3ms)={:.1}% ({}) (ideal 16.68ms)\n",
                au_pacing.min,
                au_pacing.p50,
                au_pacing.avg,
                au_pacing.p95,
                au_pacing.p99,
                au_pacing.max,
                au_pacing.stddev,
                au_pacing.mean_abs_delta,
                au_pacing.zigzag_pct,
                au_pacing.zigzag_pairs
            ));
        }
        out.push_str(&format!(
            "Frame Totals:     decoded={} presented={} stale_dropped={} dec_errors={}\n",
            self.total_frames_decoded,
            self.total_frames_presented,
            self.total_stale_dropped,
            self.total_decode_errors
        ));
        out.push_str(&format!(
            "Audio Totals:     opus_pkts={} plc={} underruns={} drift_trims={}\n",
            self.audio_packets, self.audio_plc, self.audio_underruns, self.audio_drift_trims
        ));
        if pwr_stats.count > 0 {
            out.push_str(&format!(
                "System Power:     avg={:.2}W min={:.2}W max={:.2}W\n",
                pwr_stats.avg, pwr_stats.min, pwr_stats.max
            ));
        }

        // Tailored optimization suggestions based on measured numbers
        out.push_str("\n--- Automated Optimization Findings ---\n");
        let mut issues = 0usize;

        if self.ice_route.starts_with("NEGOTIATING")
            || (self.total_frames_decoded == 0 && self.decode_ms.is_empty())
        {
            issues += 1;
            out.push_str("[FAIL] ICE handshake did not complete or zero video frames arrived. If playing away from home, check router UPnP/NAT (UDP hole punching) or test another Wi-Fi/hotspot.\n");
        } else if self.is_relay {
            issues += 1;
            out.push_str("[FIX] ICE fell back to a TURN RELAY! If at home, verify AP/Client Isolation is OFF; if away, strict carrier/hotel NAT blocked direct P2P.\n");
        } else if !self.is_direct_lan {
            out.push_str("[INFO] Connected over Direct P2P WAN (normal when playing away from home; if at home, verify same subnet & AP/Client Isolation OFF).\n");
        }
        if !self.is_hw_decode {
            issues += 1;
            out.push_str("[FIX] Hardware video decode was NOT active! Check VA-API (/dev/dri/renderD128) or VideoToolbox.\n");
        }
        if rtt_spikes_15 > 0 || rtt_stats.max > 20.0 {
            issues += 1;
            out.push_str(&format!(
                "[OPT] Detected {rtt_spikes_15} RTT spike(s) >15ms (max {:.1}ms). On your 5GHz Wi-Fi router: set channel width to 80MHz (non-DFS Ch 36-48), disable Airtime Fairness / Smart Connect / Adaptive QoS, and turn OFF SteamOS Developer > Wi-Fi Power Management.\n",
                rtt_stats.max
            ));
        }
        if self.total_rtp_gaps > 0 {
            issues += 1;
            out.push_str(&format!(
                "[OPT] Observed {} RTP packet gap(s) ({} PLI recoveries). Check 5GHz channel congestion or try `--bitrate-kbps 22000` if Wi-Fi RSSI is below -65 dBm.\n",
                self.total_rtp_gaps, self.total_pli_requests
            ));
        }
        if dec_stats.p95 > 5.0 {
            issues += 1;
            out.push_str(&format!(
                "[OPT] High decode p95 ({:.2}ms). Ensure hardware decode is active and SteamOS GPU clock isn't throttled too low.\n",
                dec_stats.p95
            ));
        }
        if self.audio_underruns > 3 {
            issues += 1;
            out.push_str(&format!(
                "[OPT] Audio reported {} underruns (PLC={}). Usually caused by Wi-Fi latency spikes >30ms.\n",
                self.audio_underruns, self.audio_plc
            ));
        }
        if pres_pacing.count >= 60 {
            if pres_pacing.sawtooth_90hz_pct >= 25.0 || self.display_mode.contains("@90Hz") {
                if pres_pacing.sawtooth_90hz_pct >= 25.0 {
                    issues += 1;
                    out.push_str(&format!(
                        "[PACING] Detected 90Hz 1-2-1-2 cadence sawtooth ({:.1}% of frame pairs alternating ~11ms/~22ms, display={}). Set SteamOS Quick Access (...) refresh rate to 60Hz for xStream to flatten the frametime line.\n",
                        pres_pacing.sawtooth_90hz_pct,
                        if self.display_mode.is_empty() { "unknown" } else { &self.display_mode }
                    ));
                } else {
                    out.push_str(&format!(
                        "[INFO] Display is running at {} while Xbox streams at 60Hz — SteamOS's overlay can show a 11.1/22.2ms cadence zigzag unless QAM refresh rate is set to 60Hz.\n",
                        self.display_mode
                    ));
                }
            }
            if pres_pacing.zigzag_pct >= 15.0 {
                if au_pacing.count >= 60 && au_pacing.zigzag_pct >= pres_pacing.zigzag_pct * 0.65 {
                    issues += 1;
                    out.push_str(&format!(
                        "[PACING] Frametime zigzag ({:.1}%, mean|Δ|={:.2}ms) matches Xbox/Wi-Fi arrival zigzag ({:.1}%, mean|Δ|={:.2}ms) — source is upstream Wi-Fi/encoder burstiness rather than local rendering.\n",
                        pres_pacing.zigzag_pct,
                        pres_pacing.mean_abs_delta,
                        au_pacing.zigzag_pct,
                        au_pacing.mean_abs_delta
                    ));
                } else {
                    issues += 1;
                    out.push_str(&format!(
                        "[PACING] Local present zigzag ({:.1}%, mean|Δ|={:.2}ms) exceeds arrival zigzag ({:.1}%)! Check wake p95={:.2}ms, acq p95={:.2}ms, qpres p95={:.2}ms, fence p95={:.2}ms in xstream_frametimes_latest.csv.\n",
                        pres_pacing.zigzag_pct,
                        pres_pacing.mean_abs_delta,
                        au_pacing.zigzag_pct,
                        wake_stats.p95,
                        acq_stats.p95,
                        pres_call_stats.p95,
                        fence_stats.p95
                    ));
                }
            }
        }

        if issues == 0 {
            out.push_str("[PASS] Everything looks rock-solid! Direct LAN, low RTT, hardware zero-copy pipeline, and clean audio/video pacing.\n");
        }

        out
    }

    pub fn save_to_default_path(&self) -> Result<PathBuf> {
        let path = default_report_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, self.format_report())?;
        Ok(path)
    }
}

const MAX_DETAILED_ANOMALY_EVENTS: u64 = 600;
const MAX_FRAME_TRACE_ROWS: u64 = 120_000;

/// Zero-allocation per-frame microsecond telemetry record streamed to `xstream_frametimes_latest.csv`.
#[derive(Debug, Clone, Copy)]
pub struct FrameTraceSample {
    pub frame_idx: u64,
    pub t_us: u64,
    pub rtp_ts: u32,
    pub rtp_dt_ms: f32,
    pub au_gap_us: u64,
    pub present_dt_us: u64,
    pub e2e_us: u64,
    pub reasm_us: u64,
    pub dec_us: u64,
    pub wake_us: u64,
    pub pace_us: u64,
    pub loop_ev_us: u64,
    pub fence_us: u64,
    pub acq_us: u64,
    pub submit_us: u64,
    pub present_call_us: u64,
    pub present_total_us: u64,
    pub vcn_busy: bool,
    pub gpu_sync_ok: bool,
    pub fresher_swap: bool,
    pub hud_upload: bool,
    pub is_idr: bool,
    pub img_idx: u32,
    pub stale_drops: u64,
    pub au_bytes: u32,
}

/// Startup environment & pipeline metadata written at the top of `xstream_session_latest.log`.
#[derive(Debug, Clone)]
pub struct SessionFlightHeader {
    pub console_name: String,
    pub requested_resolution: String,
    pub bitrate_kbps: u32,
    pub strict_lan: bool,
    pub present_mode_pref: String,
    pub decode_backend: String,
    pub render_backend: String,
    pub swapchain_info: String,
    pub display_mode: String,
    pub audio_backend: String,
    pub controller_name: String,
}

/// Non-blocking telemetry events pushed from hot threads to the background flight-recorder writer.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum FlightEvent {
    OneHz {
        t_ms: u64,
        rtt_ms: Option<f64>,
        jit_ms: f64,
        rx_fps: f64,
        pres_fps: f64,
        mbps: f64,
        reasm_ms: f64,
        dec_ms: f64,
        wake_ms: f64,
        pace_ms: f64,
        pres_ms: f64,
        client_cpu_ms: f64,
        fence_ms: f64,
        acq_ms: f64,
        sub_ms: f64,
        drop_delta: u64,
        drop_total: u64,
        gap_delta: u64,
        gap_total: u64,
        pli_delta: u64,
        pli_total: u64,
        und_delta: u64,
        und_total: u64,
        plc_delta: u64,
        plc_total: u64,
        trim_delta: u64,
        trim_total: u64,
        aud_q_ms: f64,
        aud_prime_ms: usize,
        aud_max_ms: usize,
        power_w: Option<f64>,
        charging: bool,
        ice_tag: &'static str,
    },
    StaleDrop {
        t_ms: u64,
        drop_total: u64,
        dec_gap_ms: f64,
        au_gap_ms: f64,
        reasm_ms: f64,
        dec_ms: f64,
        last_take_age_ms: f64,
        au_bytes: usize,
        is_idr: bool,
    },
    NetFrameTiming {
        t_ms: u64,
        au_gap_ms: f64,
        reasm_ms: f64,
        dec_ms: f64,
        au_bytes: usize,
        is_idr: bool,
    },
    DecodeSlow {
        t_ms: u64,
        dec_ms: f64,
        reasm_ms: f64,
        au_bytes: usize,
        is_idr: bool,
    },
    PresentSlow {
        t_ms: u64,
        total_ms: f64,
        fence_ms: f64,
        acq_ms: f64,
        sub_ms: f64,
        hud_upload: bool,
    },
    MainLoopSlow {
        t_ms: u64,
        iter_ms: f64,
        event_ms: f64,
        present_ms: f64,
        hud_ms: f64,
        had_frame: bool,
        did_rumble: bool,
        did_power: bool,
    },
    IceRouteChanged {
        t_ms: u64,
        route: String,
    },
    SocketBufInfo {
        t_ms: u64,
        info: String,
    },
    SessionNote {
        t_ms: u64,
        tag: &'static str,
        msg: String,
    },
    SpikeProbeReport {
        t_ms: u64,
        reason: String,
        report: String,
    },
    FrameTrace(FrameTraceSample),
    Finish {
        summary: String,
    },
}

const SPIKE_PROBE_WARMUP_MS: u64 = 10_000;
const SPIKE_PROBE_COOLDOWN_MS: u64 = 30_000;

/// Cloneable, lock-free, non-blocking handle used by decode/render threads to emit flight events.
#[derive(Clone)]
pub struct SessionFlightHandle {
    tx: Option<SyncSender<FlightEvent>>,
    epoch: Instant,
    anomaly_count: Arc<AtomicU64>,
    probe_running: Arc<AtomicBool>,
    last_probe_ms: Arc<AtomicU64>,
}

impl SessionFlightHandle {
    pub fn disabled() -> Self {
        Self {
            tx: None,
            epoch: Instant::now(),
            anomaly_count: Arc::new(AtomicU64::new(0)),
            probe_running: Arc::new(AtomicBool::new(false)),
            last_probe_ms: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    pub fn elapsed_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    /// Sends a periodic or lifecycle event without ever blocking the caller.
    pub fn record(&self, ev: FlightEvent) {
        if let Some(ref tx) = self.tx {
            let _ = tx.try_send(ev);
        }
    }

    /// Sends a detailed anomaly event (capped at `MAX_DETAILED_ANOMALY_EVENTS` per session).
    pub fn record_anomaly(&self, ev: FlightEvent) {
        let Some(ref tx) = self.tx else {
            return;
        };
        let prev = self.anomaly_count.fetch_add(1, Ordering::Relaxed);
        if prev < MAX_DETAILED_ANOMALY_EVENTS {
            let _ = tx.try_send(ev);
        }
    }

    /// Spawns a detached background forensic probe (`xstream-probe`) during `--log` sessions
    /// when a live lag meltdown is detected. Rate-limited to at most one probe every 30s and
    /// skipped during the first 10s warmup window. Never blocks the hot render/audio/network paths.
    pub fn maybe_trigger_spike_probe(&self, xbox_ip: Ipv4Addr, reason: String) {
        let Some(ref tx) = self.tx else {
            return;
        };
        let now_ms = self.elapsed_ms();
        if now_ms < SPIKE_PROBE_WARMUP_MS {
            return;
        }
        let last_ms = self.last_probe_ms.load(Ordering::Relaxed);
        if last_ms > 0 && now_ms.saturating_sub(last_ms) < SPIKE_PROBE_COOLDOWN_MS {
            return;
        }
        if self
            .probe_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        self.last_probe_ms.store(now_ms, Ordering::Relaxed);

        let tx_bg = tx.clone();
        let probe_running = Arc::clone(&self.probe_running);
        let epoch = self.epoch;

        let spawned = thread::Builder::new()
            .name("xstream-probe".into())
            .spawn(move || {
                let report = run_live_spike_probe(xbox_ip);
                let done_ms = epoch.elapsed().as_millis() as u64;
                let _ = tx_bg.try_send(FlightEvent::SpikeProbeReport {
                    t_ms: done_ms,
                    reason,
                    report,
                });
                probe_running.store(false, Ordering::Release);
            });

        if spawned.is_err() {
            self.probe_running.store(false, Ordering::Release);
        }
    }
}

/// Zero-hot-path-cost background session flight recorder writing `xstream_session_latest.log`
/// right next to the AppImage (or executable / config directory fallback).
pub struct SessionFlightRecorder {
    handle: SessionFlightHandle,
    path: Option<PathBuf>,
    csv_path: Option<PathBuf>,
    writer_thread: Option<JoinHandle<()>>,
}

impl SessionFlightRecorder {
    pub fn disabled() -> Self {
        Self {
            handle: SessionFlightHandle::disabled(),
            path: None,
            csv_path: None,
            writer_thread: None,
        }
    }

    pub fn start(header: SessionFlightHeader) -> Self {
        let epoch = Instant::now();
        let preferred = default_session_log_path();
        let opened = open_log_file_with_fallback(&preferred);
        let Some((path, file)) = opened else {
            return Self {
                handle: SessionFlightHandle::disabled(),
                path: None,
                csv_path: None,
                writer_thread: None,
            };
        };

        let csv_candidate = path.with_file_name("xstream_frametimes_latest.csv");
        let csv_file = File::create(&csv_candidate).ok();
        let csv_path = csv_file.as_ref().map(|_| csv_candidate.clone());

        let (tx, rx) = mpsc::sync_channel::<FlightEvent>(4096);
        let handle = SessionFlightHandle {
            tx: Some(tx),
            epoch,
            anomaly_count: Arc::new(AtomicU64::new(0)),
            probe_running: Arc::new(AtomicBool::new(false)),
            last_probe_ms: Arc::new(AtomicU64::new(0)),
        };
        let path_for_thread = path.clone();
        let csv_path_for_thread = csv_path.clone();

        let writer_thread = thread::Builder::new()
            .name("xstream-log".into())
            .spawn(move || {
                let mut w = BufWriter::with_capacity(16 * 1024, file);
                let mut csv_w = csv_file.map(|f| BufWriter::with_capacity(64 * 1024, f));
                if let Some(ref mut cw) = csv_w {
                    let _ = writeln!(
                        cw,
                        "frame,t_us,rtp_ts,rtp_dt_ms,au_gap_us,present_dt_us,e2e_us,reasm_us,dec_us,wake_us,pace_us,loop_ev_us,fence_us,acq_us,submit_us,present_call_us,present_total_us,vcn_busy,gpu_sync_ok,fresher_swap,hud_upload,is_idr,img_idx,stale_drops,au_bytes"
                    );
                    let _ = cw.flush();
                }
                write_flight_header(&mut w, &path_for_thread, csv_path_for_thread.as_deref(), &header);
                let _ = w.flush();

                let mut last_flush = Instant::now();
                let mut finish_summary: Option<String> = None;
                let mut csv_rows: u64 = 0;

                loop {
                    match rx.recv_timeout(Duration::from_secs(3)) {
                        Ok(FlightEvent::Finish { summary }) => {
                            finish_summary = Some(summary);
                            break;
                        }
                        Ok(FlightEvent::FrameTrace(sample)) => {
                            if csv_rows < MAX_FRAME_TRACE_ROWS
                                && let Some(ref mut cw) = csv_w
                            {
                                write_frame_trace_csv(cw, sample);
                                csv_rows += 1;
                            }
                            if last_flush.elapsed() >= Duration::from_secs(3) {
                                let _ = w.flush();
                                if let Some(ref mut cw) = csv_w {
                                    let _ = cw.flush();
                                }
                                last_flush = Instant::now();
                            }
                        }
                        Ok(ev) => {
                            write_flight_event(&mut w, ev);
                            if last_flush.elapsed() >= Duration::from_secs(3) {
                                let _ = w.flush();
                                if let Some(ref mut cw) = csv_w {
                                    let _ = cw.flush();
                                }
                                last_flush = Instant::now();
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            let _ = w.flush();
                            if let Some(ref mut cw) = csv_w {
                                let _ = cw.flush();
                            }
                            last_flush = Instant::now();
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }

                // Drain any remaining queued events before footer
                while let Ok(ev) = rx.try_recv() {
                    match ev {
                        FlightEvent::Finish { summary } => finish_summary = Some(summary),
                        FlightEvent::FrameTrace(sample) => {
                            if csv_rows < MAX_FRAME_TRACE_ROWS
                                && let Some(ref mut cw) = csv_w
                            {
                                write_frame_trace_csv(cw, sample);
                                csv_rows += 1;
                            }
                        }
                        other => write_flight_event(&mut w, other),
                    }
                }

                if let Some(ref mut cw) = csv_w {
                    let _ = cw.flush();
                }

                writeln!(w, "\n=== SESSION END ENVIRONMENT SNAPSHOT ===").ok();
                writeln!(w, "  frametime_csv_rows={csv_rows}").ok();
                write_wifi_snapshot(&mut w);
                write_linux_udp_kernel_snapshot(&mut w);
                write_linux_hardware_snapshot(&mut w);
                if let Some(summary) = finish_summary {
                    writeln!(w, "\n{summary}").ok();
                }
                let _ = w.flush();
            })
            .ok();

        Self {
            handle,
            path: Some(path),
            csv_path,
            writer_thread,
        }
    }

    pub fn handle(&self) -> SessionFlightHandle {
        self.handle.clone()
    }

    pub fn path(&self) -> Option<&PathBuf> {
        self.path.as_ref()
    }

    pub fn csv_path(&self) -> Option<&PathBuf> {
        self.csv_path.as_ref()
    }

    pub fn finish(mut self, summary: String) {
        if let Some(ref tx) = self.handle.tx {
            let _ = tx.send(FlightEvent::Finish { summary });
        }
        self.handle.tx = None;
        if let Some(t) = self.writer_thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for SessionFlightRecorder {
    fn drop(&mut self) {
        self.handle.tx = None;
        if let Some(t) = self.writer_thread.take() {
            let _ = t.join();
        }
    }
}

fn open_log_file_with_fallback(preferred: &Path) -> Option<(PathBuf, File)> {
    if let Some(parent) = preferred.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(f) = File::create(preferred) {
        return Some((preferred.to_path_buf(), f));
    }
    if let Ok(report) = default_report_path() {
        let fallback = report.with_file_name("xstream_session_latest.log");
        if let Some(parent) = fallback.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(f) = File::create(&fallback) {
            return Some((fallback, f));
        }
    }
    None
}

fn write_frame_trace_csv(w: &mut BufWriter<File>, s: FrameTraceSample) {
    let _ = writeln!(
        w,
        "{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        s.frame_idx,
        s.t_us,
        s.rtp_ts,
        s.rtp_dt_ms,
        s.au_gap_us,
        s.present_dt_us,
        s.e2e_us,
        s.reasm_us,
        s.dec_us,
        s.wake_us,
        s.pace_us,
        s.loop_ev_us,
        s.fence_us,
        s.acq_us,
        s.submit_us,
        s.present_call_us,
        s.present_total_us,
        u8::from(s.vcn_busy),
        u8::from(s.gpu_sync_ok),
        u8::from(s.fresher_swap),
        u8::from(s.hud_upload),
        u8::from(s.is_idr),
        s.img_idx,
        s.stale_drops,
        s.au_bytes
    );
}

fn write_flight_header(
    w: &mut BufWriter<File>,
    path: &Path,
    csv_path: Option<&Path>,
    h: &SessionFlightHeader,
) {
    let _ = writeln!(w, "=== XSTREAM SESSION FLIGHT RECORDER ===");
    let _ = writeln!(w, "Started (UTC):    {}", Utc::now().to_rfc3339());
    let _ = writeln!(w, "Log File:         {}", path.display());
    if let Some(cp) = csv_path {
        let _ = writeln!(w, "Frametime CSV:    {}", cp.display());
    }
    if let Ok(appimage) = std::env::var("APPIMAGE") {
        let _ = writeln!(w, "AppImage:         {appimage}");
    }
    let _ = writeln!(
        w,
        "Platform:         {} / {} (pkg v{})",
        std::env::consts::OS,
        std::env::consts::ARCH,
        env!("CARGO_PKG_VERSION")
    );
    #[cfg(target_os = "linux")]
    {
        if let Ok(ver) = fs::read_to_string("/proc/version") {
            let _ = writeln!(w, "Kernel:           {}", ver.trim());
        }
        if let Ok(os_rel) = fs::read_to_string("/etc/os-release") {
            for line in os_rel.lines() {
                if line.starts_with("PRETTY_NAME=") || line.starts_with("BUILD_ID=") {
                    let _ = writeln!(w, "OS Release:       {line}");
                }
            }
        }
    }
    let _ = writeln!(
        w,
        "Display Env:      SDL_VIDEODRIVER={} WAYLAND_DISPLAY={} DISPLAY={} GAMESCOPE_WAYLAND_DISPLAY={} XDG_SESSION_TYPE={}",
        std::env::var("SDL_VIDEODRIVER").unwrap_or_else(|_| "<unset>".into()),
        std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "<unset>".into()),
        std::env::var("DISPLAY").unwrap_or_else(|_| "<unset>".into()),
        std::env::var("GAMESCOPE_WAYLAND_DISPLAY").unwrap_or_else(|_| "<unset>".into()),
        std::env::var("XDG_SESSION_TYPE").unwrap_or_else(|_| "<unset>".into()),
    );
    let _ = writeln!(
        w,
        "Stream Config:    console={} res={} bitrate={}kbps strict_lan={} present_pref={}",
        h.console_name,
        h.requested_resolution,
        h.bitrate_kbps,
        h.strict_lan,
        h.present_mode_pref
    );
    let _ = writeln!(w, "Video Decode:     {}", h.decode_backend);
    let _ = writeln!(w, "Video Render:     {}", h.render_backend);
    if !h.swapchain_info.is_empty() {
        let _ = writeln!(w, "Vulkan Swapchain: {}", h.swapchain_info);
    }
    if !h.display_mode.is_empty() {
        let _ = writeln!(w, "Display Mode:     {}", h.display_mode);
    }
    let _ = writeln!(w, "Audio Output:     {}", h.audio_backend);
    let _ = writeln!(w, "Controller:       {}", h.controller_name);
    let _ = writeln!(w, "\n--- Startup Wi-Fi & Hardware Snapshot ---");
    write_wifi_snapshot(w);
    write_linux_udp_kernel_snapshot(w);
    write_linux_hardware_snapshot(w);
    let _ = writeln!(
        w,
        "\n--- Live Timeline (1Hz telemetry + timestamped drop/stall/burst anomalies) ---"
    );
}

fn write_wifi_snapshot(w: &mut BufWriter<File>) {
    #[cfg(target_os = "linux")]
    {
        for (label, args) in [
            ("power_save", vec!["dev", "wlan0", "get", "power_save"]),
            ("link", vec!["dev", "wlan0", "link"]),
            ("station", vec!["dev", "wlan0", "station", "dump"]),
        ] {
            if let Ok(out) = std::process::Command::new("iw").args(&args).output()
                && out.status.success()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    let t = line.trim();
                    let keep = t.starts_with("Connected to")
                        || t.starts_with("SSID:")
                        || t.starts_with("freq:")
                        || t.starts_with("Power save:")
                        || t.starts_with("signal")
                        || t.starts_with("tx bitrate:")
                        || t.starts_with("rx bitrate:")
                        || t.starts_with("tx retries:")
                        || t.starts_with("tx failed:")
                        || t.starts_with("rx drop misc:")
                        || t.starts_with("beacon loss:")
                        || t.starts_with("beacon signal avg:");
                    if keep {
                        let _ = writeln!(w, "  wlan0[{label}]: {t}");
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = writeln!(w, "  (Wi-Fi iw snapshot runs on Linux/SteamOS)");
    }
}

fn write_flight_event(w: &mut BufWriter<File>, ev: FlightEvent) {
    match ev {
        FlightEvent::OneHz {
            t_ms,
            rtt_ms,
            jit_ms,
            rx_fps,
            pres_fps,
            mbps,
            reasm_ms,
            dec_ms,
            wake_ms,
            pace_ms,
            pres_ms,
            client_cpu_ms,
            fence_ms,
            acq_ms,
            sub_ms,
            drop_delta,
            drop_total,
            gap_delta,
            gap_total,
            pli_delta,
            pli_total,
            und_delta,
            und_total,
            plc_delta,
            plc_total,
            trim_delta,
            trim_total,
            aud_q_ms,
            aud_prime_ms,
            aud_max_ms,
            power_w,
            charging,
            ice_tag,
        } => {
            let t_s = t_ms as f64 / 1000.0;
            let rtt = rtt_ms
                .map(|v| format!("{v:4.1}ms"))
                .unwrap_or_else(|| "  n/a ".into());
            let pwr = if charging {
                "  CHG".into()
            } else if let Some(pw) = power_w {
                format!("{pw:4.1}W")
            } else {
                "  n/a".into()
            };
            let hw_suffix = read_linux_hw_1hz_compact();
            let _ = writeln!(
                w,
                "[1HZ] t={t_s:6.1}s | rtt={rtt} jit={jit_ms:4.1}ms | rx={rx_fps:4.1} pres={pres_fps:4.1} mbps={mbps:4.1} | reasm={reasm_ms:4.1} dec={dec_ms:4.1} wake={wake_ms:4.2} pace={pace_ms:4.1} pres={pres_ms:4.1} cli={client_cpu_ms:4.1}ms (f={fence_ms:.1} a={acq_ms:.1} s={sub_ms:.1}) | drop=+{drop_delta}({drop_total}) gap=+{gap_delta}({gap_total}) pli=+{pli_delta}({pli_total}) | aud und=+{und_delta}({und_total}) plc=+{plc_delta}({plc_total}) trim=+{trim_delta}({trim_total}) q={aud_q_ms:4.1}ms[{aud_prime_ms}/{aud_max_ms}] | pwr={pwr} | {ice_tag}{hw_suffix}"
            );
        }
        FlightEvent::StaleDrop {
            t_ms,
            drop_total,
            dec_gap_ms,
            au_gap_ms,
            reasm_ms,
            dec_ms,
            last_take_age_ms,
            au_bytes,
            is_idr,
        } => {
            let _ = writeln!(
                w,
                "[DROP]      t={:8.3}s total={drop_total} dec_gap={dec_gap_ms:.2}ms au_gap={au_gap_ms:.2}ms last_take_age={last_take_age_ms:.2}ms reasm={reasm_ms:.2}ms dec={dec_ms:.2}ms bytes={au_bytes} idr={is_idr}",
                t_ms as f64 / 1000.0
            );
        }
        FlightEvent::NetFrameTiming {
            t_ms,
            au_gap_ms,
            reasm_ms,
            dec_ms,
            au_bytes,
            is_idr,
        } => {
            let tag = if au_gap_ms < 5.0 { "BURST" } else { "STALL" };
            let _ = writeln!(
                w,
                "[NET_{tag}] t={:8.3}s au_gap={au_gap_ms:.2}ms reasm={reasm_ms:.2}ms dec={dec_ms:.2}ms bytes={au_bytes} idr={is_idr}",
                t_ms as f64 / 1000.0
            );
        }
        FlightEvent::DecodeSlow {
            t_ms,
            dec_ms,
            reasm_ms,
            au_bytes,
            is_idr,
        } => {
            let _ = writeln!(
                w,
                "[DEC_SLOW]  t={:8.3}s dec={dec_ms:.2}ms reasm={reasm_ms:.2}ms bytes={au_bytes} idr={is_idr}",
                t_ms as f64 / 1000.0
            );
        }
        FlightEvent::PresentSlow {
            t_ms,
            total_ms,
            fence_ms,
            acq_ms,
            sub_ms,
            hud_upload,
        } => {
            let _ = writeln!(
                w,
                "[PRES_SLOW] t={:8.3}s total={total_ms:.2}ms fence={fence_ms:.2}ms acq={acq_ms:.2}ms sub={sub_ms:.2}ms hud_upload={hud_upload}",
                t_ms as f64 / 1000.0
            );
        }
        FlightEvent::MainLoopSlow {
            t_ms,
            iter_ms,
            event_ms,
            present_ms,
            hud_ms,
            had_frame,
            did_rumble,
            did_power,
        } => {
            let _ = writeln!(
                w,
                "[LOOP_SLOW] t={:8.3}s iter={iter_ms:.2}ms ev={event_ms:.2}ms pres={present_ms:.2}ms hud={hud_ms:.2}ms frame={had_frame} rumble={did_rumble} pwr={did_power}",
                t_ms as f64 / 1000.0
            );
        }
        FlightEvent::IceRouteChanged { t_ms, route } => {
            let _ = writeln!(w, "[ICE]       t={:8.3}s route={route}", t_ms as f64 / 1000.0);
        }
        FlightEvent::SocketBufInfo { t_ms, info } => {
            let _ = writeln!(w, "[SOCK_BUF]  t={:8.3}s {info}", t_ms as f64 / 1000.0);
        }
        FlightEvent::SessionNote { t_ms, tag, msg } => {
            let _ = writeln!(w, "[{tag:<9}] t={:8.3}s {msg}", t_ms as f64 / 1000.0);
        }
        FlightEvent::SpikeProbeReport {
            t_ms,
            reason,
            report,
        } => {
            let _ = writeln!(
                w,
                "[PROBE]     t={:8.3}s trigger=({reason})",
                t_ms as f64 / 1000.0
            );
            for line in report.lines() {
                let _ = writeln!(w, "  [PROBE]   {line}");
            }
        }
        FlightEvent::FrameTrace(_) | FlightEvent::Finish { .. } => {}
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LinuxUdpSnmp {
    in_datagrams: u64,
    no_ports: u64,
    in_errors: u64,
    out_datagrams: u64,
    rcvbuf_errors: u64,
    sndbuf_errors: u64,
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn format_linux_thread_sched(stat: &str) -> Option<String> {
    // Fields after the closing ')' of comm: state=#0, nice=#16 (field 19),
    // rt_priority=#37 (field 40), policy=#38 (field 41: 0=OTHER, 1=FIFO, 2=RR).
    let after = stat.rsplit_once(')')?.1;
    let fields: Vec<&str> = after.split_whitespace().collect();
    let nice = *fields.get(16)?;
    let rt_prio = fields.get(37).copied().unwrap_or("0");
    let policy = fields.get(38).copied().unwrap_or("0");
    match policy {
        "1" => Some(format!("FIFO/{rt_prio}")),
        "2" => Some(format!("RR/{rt_prio}")),
        _ => Some(format!("nice={nice}")),
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_linux_udp_snmp(content: &str) -> Option<LinuxUdpSnmp> {
    let mut lines = content.lines();
    while let Some(line) = lines.next() {
        if let Some(hdr_rest) = line.strip_prefix("Udp:") {
            let val_line = lines.next()?;
            let val_rest = val_line.strip_prefix("Udp:")?;
            let mut out = LinuxUdpSnmp::default();
            for (k, v) in hdr_rest.split_whitespace().zip(val_rest.split_whitespace()) {
                let parsed = v.parse::<u64>().unwrap_or(0);
                match k {
                    "InDatagrams" => out.in_datagrams = parsed,
                    "NoPorts" => out.no_ports = parsed,
                    "InErrors" => out.in_errors = parsed,
                    "OutDatagrams" => out.out_datagrams = parsed,
                    "RcvbufErrors" => out.rcvbuf_errors = parsed,
                    "SndbufErrors" => out.sndbuf_errors = parsed,
                    _ => {}
                }
            }
            return Some(out);
        }
    }
    None
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_default_gateway_linux(content: &str) -> Option<Ipv4Addr> {
    for line in content.lines().skip(1) {
        let mut cols = line.split_whitespace();
        let _iface = cols.next()?;
        let dest = cols.next()?;
        let gw_hex = cols.next()?;
        if dest == "00000000"
            && let Ok(gw_raw) = u32::from_str_radix(gw_hex, 16)
            && gw_raw != 0
        {
            return Some(Ipv4Addr::from(gw_raw.to_le_bytes()));
        }
    }
    None
}

fn read_linux_udp_snmp() -> Option<LinuxUdpSnmp> {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/proc/net/snmp")
            .ok()
            .and_then(|s| parse_linux_udp_snmp(&s))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn read_default_gateway_linux() -> Option<Ipv4Addr> {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/proc/net/route")
            .ok()
            .and_then(|s| parse_default_gateway_linux(&s))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn write_linux_udp_kernel_snapshot(w: &mut BufWriter<File>) {
    #[cfg(target_os = "linux")]
    {
        let rmem_max = fs::read_to_string("/proc/sys/net/core/rmem_max")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "n/a".into());
        let wmem_max = fs::read_to_string("/proc/sys/net/core/wmem_max")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "n/a".into());
        let _ = writeln!(w, "  kernel[udp_mem]: rmem_max={rmem_max} wmem_max={wmem_max}");
        if let Some(u) = read_linux_udp_snmp() {
            let _ = writeln!(
                w,
                "  kernel[udp_snmp]: InDatagrams={} OutDatagrams={} InErrors={} RcvbufErrors={} SndbufErrors={} NoPorts={}",
                u.in_datagrams,
                u.out_datagrams,
                u.in_errors,
                u.rcvbuf_errors,
                u.sndbuf_errors,
                u.no_ports
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = w;
    }
}

#[cfg(target_os = "linux")]
fn parse_amdgpu_dpm_active_mhz(content: &str) -> Option<String> {
    for line in content.lines() {
        if line.contains('*') {
            return Some(line.trim().to_string());
        }
    }
    content.lines().next().map(|l| l.trim().to_string())
}

#[cfg(target_os = "linux")]
fn find_amdgpu_drm_device_dir() -> Option<PathBuf> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("card") && !s.contains('-') {
            let dev = entry.path().join("device");
            if dev.join("pp_dpm_sclk").exists() {
                return Some(dev);
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_avg_mhz() -> Option<u32> {
    let mut sum_khz = 0u64;
    let mut count = 0u64;
    for cpu in 0..16 {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(khz) = raw.trim().parse::<u64>()
        {
            sum_khz += khz;
            count += 1;
        }
    }
    if count > 0 {
        Some((sum_khz / count / 1000) as u32)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn read_linux_apu_temp_c() -> Option<i32> {
    let entries = fs::read_dir("/sys/class/hwmon").ok()?;
    let mut best: Option<i32> = None;
    for entry in entries.flatten() {
        let p = entry.path();
        let name = fs::read_to_string(p.join("name")).unwrap_or_default();
        let n = name.trim();
        if n == "amdgpu" || n == "k10temp" || n == "acpitz" {
            if let Ok(raw) = fs::read_to_string(p.join("temp1_input"))
                && let Ok(milli) = raw.trim().parse::<i32>()
            {
                let c = milli / 1000;
                if n == "amdgpu" {
                    return Some(c);
                }
                best = Some(c);
            }
        }
    }
    best
}

fn read_linux_hw_1hz_compact() -> String {
    #[cfg(target_os = "linux")]
    {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if let Some(dev) = find_amdgpu_drm_device_dir() {
            let sclk = fs::read_to_string(dev.join("pp_dpm_sclk"))
                .ok()
                .and_then(|s| parse_amdgpu_dpm_active_mhz(&s))
                .and_then(|l| l.split_whitespace().nth(1).map(str::to_string));
            let busy = fs::read_to_string(dev.join("gpu_busy_percent"))
                .ok()
                .map(|s| s.trim().to_string());
            if let Some(clk) = sclk {
                if let Some(b) = busy {
                    parts.push(format!("gpu={clk}({b}%)"));
                } else {
                    parts.push(format!("gpu={clk}"));
                }
            }
            if let Some(mclk) = fs::read_to_string(dev.join("pp_dpm_mclk"))
                .ok()
                .and_then(|s| parse_amdgpu_dpm_active_mhz(&s))
                .and_then(|l| l.split_whitespace().nth(1).map(str::to_string))
            {
                parts.push(format!("mclk={mclk}"));
            }
        }
        if let Some(cpu_mhz) = read_linux_cpu_avg_mhz() {
            parts.push(format!("cpu={cpu_mhz}MHz"));
        }
        if let Some(t) = read_linux_apu_temp_c() {
            parts.push(format!("t={t}C"));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!(" | hw {}", parts.join(" "))
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        String::new()
    }
}

fn write_linux_hardware_snapshot(w: &mut BufWriter<File>) {
    #[cfg(target_os = "linux")]
    {
        // 1. AMD APU / GPU DPM clocks, power level, busy %, and temperatures
        if let Some(dev) = find_amdgpu_drm_device_dir() {
            let perf = fs::read_to_string(dev.join("power_dpm_force_performance_level"))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "n/a".into());
            let busy = fs::read_to_string(dev.join("gpu_busy_percent"))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "n/a".into());
            let sclk = fs::read_to_string(dev.join("pp_dpm_sclk"))
                .ok()
                .and_then(|s| parse_amdgpu_dpm_active_mhz(&s))
                .unwrap_or_else(|| "n/a".into());
            let mclk = fs::read_to_string(dev.join("pp_dpm_mclk"))
                .ok()
                .and_then(|s| parse_amdgpu_dpm_active_mhz(&s))
                .unwrap_or_else(|| "n/a".into());
            let socclk = fs::read_to_string(dev.join("pp_dpm_socclk"))
                .ok()
                .and_then(|s| parse_amdgpu_dpm_active_mhz(&s))
                .unwrap_or_else(|| "n/a".into());
            let fclk = fs::read_to_string(dev.join("pp_dpm_fclk"))
                .ok()
                .and_then(|s| parse_amdgpu_dpm_active_mhz(&s))
                .unwrap_or_else(|| "n/a".into());
            let _ = writeln!(
                w,
                "  hw[amdgpu]: perf={perf} busy={busy}% sclk=[{sclk}] mclk=[{mclk}] socclk=[{socclk}] fclk=[{fclk}]"
            );
        }

        // 2. CPU governor, EPP, cpuidle driver, avg freq, and APU temp
        let gov = fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "n/a".into());
        let epp = fs::read_to_string(
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
        )
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "n/a".into());
        let idle = fs::read_to_string("/sys/devices/system/cpu/cpuidle/current_driver")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "n/a".into());
        let cpu_mhz = read_linux_cpu_avg_mhz()
            .map(|m| format!("{m}MHz"))
            .unwrap_or_else(|| "n/a".into());
        let apu_temp = read_linux_apu_temp_c()
            .map(|t| format!("{t}C"))
            .unwrap_or_else(|| "n/a".into());
        let _ = writeln!(
            w,
            "  hw[cpu]: gov={gov} epp={epp} cpuidle={idle} cur_avg={cpu_mhz} apu_temp={apu_temp}"
        );

        // 3. Wi-Fi kernel driver & DRM connected displays
        if let Ok(link) = fs::read_link("/sys/class/net/wlan0/device/driver")
            && let Some(drv) = link.file_name()
        {
            let _ = writeln!(w, "  hw[wifi_driver]: {}", drv.to_string_lossy());
        }
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let p = entry.path();
                let status = fs::read_to_string(p.join("status")).unwrap_or_default();
                if status.trim() == "connected" {
                    let mode = fs::read_to_string(p.join("modes"))
                        .ok()
                        .and_then(|s| s.lines().next().map(str::to_string))
                        .unwrap_or_else(|| "n/a".into());
                    let _ = writeln!(
                        w,
                        "  hw[drm_conn]: {} status=connected top_mode={mode}",
                        entry.file_name().to_string_lossy()
                    );
                }
            }
        }

        // 4. Gamescope environment variables (refresh rate / VRR / frame limiter)
        let mut gs_vars: Vec<String> = std::env::vars()
            .filter(|(k, _)| k.starts_with("GAMESCOPE") || k.starts_with("STEAM_GAME"))
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        gs_vars.sort();
        if !gs_vars.is_empty() {
            let _ = writeln!(w, "  env[gamescope]: {}", gs_vars.join(" "));
        }

        // 5. Own thread scheduling policy & nice/RT priority (verifies RTKit SCHED_RR / nice=-5)
        if let Ok(tasks) = fs::read_dir("/proc/self/task") {
            let mut thread_info = Vec::new();
            for t in tasks.flatten() {
                let p = t.path();
                let comm = fs::read_to_string(p.join("comm"))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let sched = fs::read_to_string(p.join("stat"))
                    .ok()
                    .and_then(|stat| format_linux_thread_sched(&stat))
                    .unwrap_or_else(|| "nice=?".into());
                if !comm.is_empty() {
                    thread_info.push(format!("{comm}({sched})"));
                }
            }
            thread_info.sort();
            if !thread_info.is_empty() {
                let _ = writeln!(w, "  proc[threads]: {}", thread_info.join(" "));
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = w;
    }
}

fn collect_wifi_compact() -> String {
    #[cfg(target_os = "linux")]
    {
        let mut parts = Vec::new();
        for args in [
            vec!["dev", "wlan0", "link"],
            vec!["dev", "wlan0", "station", "dump"],
        ] {
            if let Ok(out) = std::process::Command::new("iw").args(&args).output()
                && out.status.success()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    let t = line.trim();
                    if t.starts_with("freq:")
                        || t.starts_with("signal:")
                        || t.starts_with("rx bitrate:")
                        || t.starts_with("tx bitrate:")
                        || t.starts_with("tx retries:")
                        || t.starts_with("tx failed:")
                        || t.starts_with("rx drop misc:")
                        || t.starts_with("beacon loss:")
                    {
                        parts.push(t.replace('\t', " "));
                    }
                }
            }
        }
        parts.join(" | ")
    }
    #[cfg(not(target_os = "linux"))]
    {
        String::new()
    }
}

fn ping_gateway_icmp(gw: Ipv4Addr) -> String {
    let gw_str = gw.to_string();
    #[cfg(target_os = "linux")]
    let args = ["-n", "-c", "10", "-i", "0.2", "-W", "1", &gw_str];
    #[cfg(not(target_os = "linux"))]
    let args = ["-n", "-c", "10", "-i", "0.2", "-W", "1000", &gw_str];

    match std::process::Command::new("ping").args(args).output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let mut summary = Vec::new();
            for line in stdout.lines() {
                let t = line.trim();
                if t.contains("packets transmitted")
                    || t.contains("min/avg/max")
                    || t.contains("round-trip")
                {
                    summary.push(t.to_string());
                }
            }
            if summary.is_empty() {
                format!("gateway({gw}): exit={:?}", out.status.code())
            } else {
                format!("gateway({gw}): {}", summary.join(" | "))
            }
        }
        Err(e) => format!("gateway({gw}): ping unavailable ({e})"),
    }
}

/// Runs a ~2.5s concurrent forensic probe during an active lag spike:
/// 1) Router default gateway ICMP ping (10x @ 200ms)
/// 2) Direct Xbox UDP 5050 ping (50x @ 50ms)
/// 3) Linux kernel UDP SNMP deltas (`InErrors`, `RcvbufErrors`, `SndbufErrors`)
/// 4) Before/after `iw dev wlan0` link & station counters
fn run_live_spike_probe(xbox_ip: Ipv4Addr) -> String {
    let mut lines = Vec::new();
    let snmp_before = read_linux_udp_snmp();
    let wifi_before = collect_wifi_compact();
    let gw_ip = read_default_gateway_linux();

    // Run router gateway ICMP ping in parallel with Xbox UDP 5050 probe so both cover
    // the exact same 2.5s window.
    let gw_handle = gw_ip.map(|gw| thread::spawn(move || ping_gateway_icmp(gw)));

    let xbox_line = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => match rt.block_on(ping_xbox_udp(xbox_ip, 50, Duration::from_millis(50))) {
            Ok(s) => {
                let loss_pct = if s.sent > 0 {
                    ((s.sent - s.received) as f64 / s.sent as f64) * 100.0
                } else {
                    0.0
                };
                if s.received > 0 {
                    format!(
                        "xbox_udp5050({xbox_ip}): rx={}/{} loss={loss_pct:.1}% rtt min={:.2} avg={:.2} p95={:.2} max={:.2}ms jit={:.2}ms spikes(>15ms)={}",
                        s.received,
                        s.sent,
                        s.min_ms,
                        s.avg_ms,
                        s.p95_ms,
                        s.max_ms,
                        s.jitter_ms,
                        s.spikes_over_15ms
                    )
                } else {
                    format!("xbox_udp5050({xbox_ip}): rx=0/{} (100% loss)", s.sent)
                }
            }
            Err(e) => format!("xbox_udp5050({xbox_ip}): error ({e})"),
        },
        Err(e) => format!("xbox_udp5050({xbox_ip}): runtime error ({e})"),
    };
    lines.push(xbox_line);

    if let Some(h) = gw_handle {
        if let Ok(gw_line) = h.join() {
            lines.push(gw_line);
        }
    } else {
        lines.push("gateway: default route unavailable".into());
    }

    if let (Some(b), Some(a)) = (snmp_before, read_linux_udp_snmp()) {
        lines.push(format!(
            "udp_snmp_delta: InDatagrams=+{} OutDatagrams=+{} InErrors=+{} RcvbufErrors=+{} SndbufErrors=+{}",
            a.in_datagrams.saturating_sub(b.in_datagrams),
            a.out_datagrams.saturating_sub(b.out_datagrams),
            a.in_errors.saturating_sub(b.in_errors),
            a.rcvbuf_errors.saturating_sub(b.rcvbuf_errors),
            a.sndbuf_errors.saturating_sub(b.sndbuf_errors),
        ));
    }

    if !wifi_before.is_empty() {
        lines.push(format!("wifi_before: {wifi_before}"));
    }
    let wifi_after = collect_wifi_compact();
    if !wifi_after.is_empty() {
        lines.push(format!("wifi_after:  {wifi_after}"));
    }

    lines.join("\n")
}

#[derive(Debug, Clone, Copy, Default)]
struct StatSummary {
    count: usize,
    min: f64,
    avg: f64,
    p95: f64,
    max: f64,
}

impl StatSummary {
    fn from_slice(vals: &[f64]) -> Self {
        if vals.is_empty() {
            return Self::default();
        }
        let mut sorted = vals.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = sorted.iter().sum();
        let p95_idx = ((sorted.len() as f64) * 0.95).ceil() as usize;
        let p95 = sorted[p95_idx.saturating_sub(1).min(sorted.len() - 1)];
        Self {
            count: sorted.len(),
            min: sorted[0],
            avg: sum / sorted.len() as f64,
            p95,
            max: *sorted.last().unwrap(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PacingStats {
    count: usize,
    min: f64,
    p50: f64,
    avg: f64,
    p95: f64,
    p99: f64,
    max: f64,
    stddev: f64,
    mean_abs_delta: f64,
    zigzag_pairs: usize,
    zigzag_pct: f64,
    sawtooth_90hz_pairs: usize,
    sawtooth_90hz_pct: f64,
}

impl PacingStats {
    fn from_slice(vals: &[f64]) -> Self {
        if vals.is_empty() {
            return Self::default();
        }
        let mut sorted = vals.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let sum: f64 = sorted.iter().sum();
        let avg = sum / n as f64;
        let var: f64 = vals.iter().map(|&v| (v - avg) * (v - avg)).sum::<f64>() / n as f64;
        let pct = |q: f64| -> f64 {
            let idx = ((n as f64) * q).ceil() as usize;
            sorted[idx.saturating_sub(1).min(n - 1)]
        };

        let mut delta_sum = 0.0;
        let mut zigzag_pairs = 0usize;
        let mut sawtooth_90hz_pairs = 0usize;
        let pairs = vals.len().saturating_sub(1);
        for w in vals.windows(2) {
            let a = w[0];
            let b = w[1];
            let d = (b - a).abs();
            delta_sum += d;
            // Count consecutive frametime reversals/jumps > 3ms (the visible "zigzag" on overlay graphs)
            if d > 3.0 {
                zigzag_pairs += 1;
            }
            // Detect 60fps-on-90Hz OLED 1-2-1-2 cadence (~11.1ms alternating with ~22.2ms)
            let is_11 = |v: f64| (9.0..=13.5).contains(&v);
            let is_22 = |v: f64| (20.0..=24.5).contains(&v);
            if (is_11(a) && is_22(b)) || (is_22(a) && is_11(b)) {
                sawtooth_90hz_pairs += 1;
            }
        }
        let mean_abs_delta = if pairs > 0 {
            delta_sum / pairs as f64
        } else {
            0.0
        };
        let zigzag_pct = if pairs > 0 {
            (zigzag_pairs as f64 / pairs as f64) * 100.0
        } else {
            0.0
        };
        let sawtooth_90hz_pct = if pairs > 0 {
            (sawtooth_90hz_pairs as f64 / pairs as f64) * 100.0
        } else {
            0.0
        };
        Self {
            count: n,
            min: sorted[0],
            p50: pct(0.50),
            avg,
            p95: pct(0.95),
            p99: pct(0.99),
            max: *sorted.last().unwrap(),
            stddev: var.sqrt(),
            mean_abs_delta,
            zigzag_pairs,
            zigzag_pct,
            sawtooth_90hz_pairs,
            sawtooth_90hz_pct,
        }
    }
}

/// Runs a standalone Steam Deck / LAN optimization audit (`xstream diagnose`).
pub async fn run_diagnose(
    xbox_ip: Option<Ipv4Addr>,
    count: usize,
    interval_ms: u64,
) -> Result<()> {
    let mut report = String::new();
    let mut push = |line: String| {
        println!("{line}");
        report.push_str(&line);
        report.push('\n');
    };

    push("=== XSTREAM NETWORK & HARDWARE OPTIMIZATION AUDIT ===".into());
    push(format!(
        "Platform: {} / {} | UTC: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        Utc::now().to_rfc3339()
    ));

    // 1. Local IPv4 interface order
    push("\n[1/4] Local IPv4 Interfaces (ICE Host Candidate Order):".into());
    let ifaces = discover_local_ipv4_interfaces()?;
    let mut same_subnet_found = false;
    for (idx, iface) in ifaces.iter().enumerate() {
        let same = xbox_ip.is_some_and(|ip| iface.same_subnet(ip));
        if same {
            same_subnet_found = true;
        }
        let tag = if same { " <-- SAME SUBNET AS XBOX" } else { "" };
        push(format!(
            "  {}. {:<10} {:<15} mask={:<15} rfc1918={:<5} virtual={:<5}{tag}",
            idx + 1,
            iface.name,
            iface.ip,
            iface.netmask,
            iface.is_rfc1918,
            iface.is_likely_virtual
        ));
    }
    if xbox_ip.is_some() && !same_subnet_found {
        push("  [WARN] No local IPv4 interface matches Xbox subnet! Direct LAN ICE may fail.".into());
    }

    // 2. Direct Xbox UDP 5050 latency, jitter & spike test
    push("\n[2/4] Direct Xbox UDP Port 5050 Latency & Spike Probe:".into());
    if let Some(ip) = xbox_ip {
        push(format!(
            "  Probing {ip}:5050 ({count} packets @ {interval_ms}ms = {:.1}s)...",
            (count as f64 * interval_ms as f64) / 1000.0
        ));
        let summary = ping_xbox_udp(ip, count, Duration::from_millis(interval_ms)).await?;
        let loss_pct = if summary.sent > 0 {
            ((summary.sent - summary.received) as f64 / summary.sent as f64) * 100.0
        } else {
            0.0
        };
        push(format!(
            "  Received: {}/{} (loss {:.1}%)",
            summary.received, summary.sent, loss_pct
        ));
        if summary.received > 0 {
            push(format!(
                "  RTT:      min={:.2}ms  avg={:.2}ms  p95={:.2}ms  max={:.2}ms",
                summary.min_ms, summary.avg_ms, summary.p95_ms, summary.max_ms
            ));
            push(format!(
                "  Jitter:   avg={:.2}ms  spikes(>15ms)={}",
                summary.jitter_ms, summary.spikes_over_15ms
            ));
            if summary.spikes_over_15ms == 0 && summary.max_ms <= 15.0 && loss_pct == 0.0 {
                push("  [PASS] Rock-solid LAN UDP path (<15ms max, 0% loss)!".into());
            } else {
                push("  [WARN] Wi-Fi / LAN latency spikes or loss detected!".into());
                push("         - On your 5GHz Wi-Fi router: set channel width 160MHz -> 80MHz (non-DFS Ch 36-48)".into());
                push("         - Disable Airtime Fairness, Smart Connect, Adaptive QoS".into());
                push("         - On Steam Deck: Developer > Enable Wi-Fi Power Management = OFF".into());
            }
        } else {
            push("  [WARN] No UDP 5050 replies. Ensure Xbox is On/Sleep and AP Isolation is OFF.".into());
        }
    } else {
        push("  Skipped (pass `--ip <XBOX_LAN_IP>`, e.g. `--ip 192.168.1.50`, to probe your Xbox).".into());
    }

    // 3. Hardware H.264 decoder check
    push("\n[3/4] Hardware Video Decoder Check:".into());
    match VideoDecoder::new(None, false) {
        Ok(dec) => {
            push(format!("  [PASS] Hardware H.264 decode ready: {}", dec.backend().label()));
        }
        Err(e) => {
            push(format!("  [WARN] Hardware H.264 decode init failed: {e}"));
            #[cfg(target_os = "linux")]
            push("         Check `/dev/dri/renderD128` permissions and Mesa VA-API (`radeonsi_drv_video.so`).".into());
        }
    }

    // 4. Linux / Steam Deck Wi-Fi, PipeWire & Power Sensor checks
    push("\n[4/4] System / Handheld Environment Checks:".into());
    #[cfg(target_os = "linux")]
    {
        let drm_ok = std::path::Path::new("/dev/dri/renderD128").exists();
        push(format!(
            "  DRM Render Node (/dev/dri/renderD128): {}",
            if drm_ok { "PRESENT" } else { "MISSING" }
        ));

        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            let pw_sock = std::path::Path::new(&xdg).join("pipewire-0");
            push(format!(
                "  PipeWire Socket: {}",
                if pw_sock.exists() { "RUNNING" } else { "NOT FOUND" }
            ));
        }

        if let Some(w) = read_system_power_watts() {
            push(format!("  Battery Power Sensor: {w:.2} W"));
        } else {
            push("  Battery Power Sensor: n/a (plugged in or desktop)".into());
        }

        // Inspect Wi-Fi link & power-save state on wlan0 via `iw` (best-effort)
        for cmd_args in [
            vec!["dev", "wlan0", "get", "power_save"],
            vec!["dev", "wlan0", "link"],
        ] {
            if let Ok(output) = std::process::Command::new("iw").args(&cmd_args).output()
                && output.status.success()
            {
                let text = String::from_utf8_lossy(&output.stdout);
                for line in text.lines() {
                    let trimmed = line.trim();
                    if trimmed.starts_with("Power save:")
                        || trimmed.starts_with("freq:")
                        || trimmed.starts_with("signal:")
                        || trimmed.starts_with("rx bitrate:")
                        || trimmed.starts_with("tx bitrate:")
                    {
                        push(format!("  Wi-Fi (wlan0): {trimmed}"));
                        if trimmed.contains("Power save: on") {
                            push("  [FIX]  Wi-Fi Power Save is ON! Turn OFF SteamOS Developer > Enable Wi-Fi Power Management.".into());
                        }
                        if trimmed.contains("160MHz") {
                            push("  [HINT] 160MHz channel detected — if you see spikes, switch your 5GHz router to 80MHz for Wi-Fi stability.".into());
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = read_system_power_watts();
        push("  Running on macOS dev host (Linux/Steam Deck sysfs/iw checks activate automatically on SteamOS).".into());
    }

    if let Ok(report_path) = default_report_path() {
        let diag_path = report_path.with_file_name("last_diagnose_report.txt");
        if let Some(parent) = diag_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::write(&diag_path, &report).is_ok() {
            println!("\nSaved full diagnostic output to {}", diag_path.display());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_report_with_percentiles_and_hints() {
        let mut diag = SessionDiagnostics::new(
            "Xbox Series X".into(),
            "VA-API ZERO-COPY".into(),
            true,
            "Vulkan Zero-Copy DMA-BUF (IMMEDIATE)".into(),
            "PipeWire RT (5.3ms)".into(),
        );
        diag.ice_route = "DIRECT-LAN(192.168.1.10 <-> 192.168.1.50)".into();
        diag.is_direct_lan = true;
        diag.video_dims = (2560, 1440);
        for v in [2.1, 2.3, 2.5, 2.8, 3.1, 4.0] {
            SessionDiagnostics::push_sample(&mut diag.rtt_ms, v);
        }
        SessionDiagnostics::push_sample(&mut diag.decode_ms, 1.4);
        SessionDiagnostics::push_sample(&mut diag.present_ms, 0.5);

        let text = diag.format_report();
        assert!(text.contains("XSTREAM SESSION DIAGNOSTIC REPORT"));
        assert!(text.contains("[PASS]"));
        assert!(text.contains("2560x1440"));

        // Zero-frame / negotiating session must emit [FAIL], never [PASS]
        let negotiating = SessionDiagnostics::new(
            "Xbox Series X".into(),
            "VA-API ZERO-COPY".into(),
            true,
            "Vulkan Zero-Copy DMA-BUF (MAILBOX)".into(),
            "PipeWire RT (5.3ms)".into(),
        );
        let fail_text = negotiating.format_report();
        assert!(fail_text.contains("[FAIL]"));
        assert!(!fail_text.contains("[PASS]"));
    }

    #[test]
    fn parses_linux_route_gateway_and_udp_snmp_counters() {
        let route = "\
Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT
wlan0\t00000000\t0100A8C0\t0003\t0\t0\t600\t00000000\t0\t0\t0
wlan0\t0000A8C0\t00000000\t0001\t0\t0\t600\t00FFFFFF\t0\t0\t0
";
        assert_eq!(
            parse_default_gateway_linux(route),
            Some(Ipv4Addr::new(192, 168, 0, 1))
        );

        let snmp = "\
Ip: Forwarding DefaultTTL
Ip: 2 64
Udp: InDatagrams NoPorts InErrors OutDatagrams RcvbufErrors SndbufErrors InCsumErrors IgnoredMulti MemErrors
Udp: 123456 7 12 98765 5 1 0 0 0
UdpLite: InDatagrams NoPorts
UdpLite: 0 0
";
        let parsed = parse_linux_udp_snmp(snmp).expect("should parse Udp SNMP row");
        assert_eq!(parsed.in_datagrams, 123456);
        assert_eq!(parsed.no_ports, 7);
        assert_eq!(parsed.in_errors, 12);
        assert_eq!(parsed.out_datagrams, 98765);
        assert_eq!(parsed.rcvbuf_errors, 5);
        assert_eq!(parsed.sndbuf_errors, 1);
    }

    #[test]
    fn pacing_stats_distinguishes_smooth_60hz_from_90hz_cadence_and_jitter() {
        let smooth: Vec<f64> = (0..120).map(|i| if i % 2 == 0 { 16.5 } else { 16.8 }).collect();
        let s = PacingStats::from_slice(&smooth);
        assert_eq!(s.zigzag_pairs, 0);
        assert_eq!(s.sawtooth_90hz_pairs, 0);
        assert!(s.stddev < 0.25);

        let oled_90hz: Vec<f64> = (0..120)
            .map(|i| if i % 2 == 0 { 11.1 } else { 22.2 })
            .collect();
        let p90 = PacingStats::from_slice(&oled_90hz);
        assert!(p90.zigzag_pct > 95.0);
        assert!(p90.sawtooth_90hz_pct > 95.0);

        let wifi_jitter: Vec<f64> = (0..120)
            .map(|i| if i % 2 == 0 { 13.8 } else { 19.6 })
            .collect();
        let pj = PacingStats::from_slice(&wifi_jitter);
        assert!(pj.zigzag_pct > 95.0);
        assert_eq!(pj.sawtooth_90hz_pairs, 0);
    }

    #[test]
    fn formats_linux_thread_sched_for_cfs_and_rtkit_sched_rr() {
        // Build synthetic /proc/<pid>/task/<tid>/stat tail (fields #0..#38 after ')')
        let mut cfs = vec!["0"; 39];
        cfs[0] = "S";
        cfs[16] = "-5";
        cfs[37] = "0";
        cfs[38] = "0";
        let cfs_stat = format!("1234 (xstream-video-d) {}", cfs.join(" "));
        assert_eq!(format_linux_thread_sched(&cfs_stat).as_deref(), Some("nice=-5"));

        let mut rr = vec!["0"; 39];
        rr[0] = "S";
        rr[16] = "0";
        rr[37] = "10";
        rr[38] = "2";
        let rr_stat = format!("1235 (xstream-webrtc) {}", rr.join(" "));
        assert_eq!(format_linux_thread_sched(&rr_stat).as_deref(), Some("RR/10"));
    }
}
