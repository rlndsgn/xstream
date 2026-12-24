use std::time::{Duration, Instant};

/// Zero-allocation RFC 6184 H.264 RTP packet & frame telemetry tracker.
///
/// Tracks incoming H.264 RTP packets straight out of `str0m` RTP mode, counting:
/// - Sequence gaps / out-of-order packets
/// - Complete Access Units (frames) via RTP Marker bit / timestamp boundaries
/// - SPS (7), PPS (8), and IDR Keyframe (5) NAL units (Single NAL, STAP-A, and FU-A)
/// - Exact bitrate, FPS, and inter-frame arrival jitter
#[derive(Debug)]
pub struct H264RtpAnalyzer {
    last_seq: Option<u16>,
    last_rtp_ts: Option<u32>,
    last_frame_arrival: Option<Instant>,

    // Window counters (reset every reporting interval)
    window_start: Instant,
    window_packets: u64,
    window_bytes: u64,
    window_frames: u64,
    window_gaps: u64,
    window_idr_frames: u64,
    window_jitter_sum_ms: f64,
    window_jitter_samples: u64,
    prev_frame_interval_ms: Option<f64>,

    // Cumulative totals
    pub total_packets: u64,
    pub total_frames: u64,
    pub total_idr_frames: u64,
    pub total_sps: u64,
    pub total_pps: u64,
    pub total_gaps: u64,

    // Tracks whether current Access Unit already counted an IDR slice
    current_au_seen_idr: bool,
    // Tracks whether a gap occurred since last clean IDR (triggers PLI hint)
    needs_pli: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct VideoWindowStats {
    pub fps: f64,
    pub bitrate_mbps: f64,
    pub packets_per_sec: f64,
    pub gaps: u64,
    pub idr_frames: u64,
    pub avg_frame_jitter_ms: f64,
}

impl H264RtpAnalyzer {
    pub fn new(now: Instant) -> Self {
        Self {
            last_seq: None,
            last_rtp_ts: None,
            last_frame_arrival: None,
            window_start: now,
            window_packets: 0,
            window_bytes: 0,
            window_frames: 0,
            window_gaps: 0,
            window_idr_frames: 0,
            window_jitter_sum_ms: 0.0,
            window_jitter_samples: 0,
            prev_frame_interval_ms: None,
            total_packets: 0,
            total_frames: 0,
            total_idr_frames: 0,
            total_sps: 0,
            total_pps: 0,
            total_gaps: 0,
            current_au_seen_idr: false,
            needs_pli: false,
        }
    }

    /// Ingests a single decrypted H.264 RTP packet. Returns `true` if the packet triggered a
    /// sequence gap suggesting a PLI keyframe request may be warranted.
    pub fn on_rtp_packet(
        &mut self,
        now: Instant,
        seq: u16,
        rtp_timestamp: u32,
        marker: bool,
        payload: &[u8],
    ) -> bool {
        self.window_packets += 1;
        self.total_packets += 1;
        self.window_bytes += payload.len() as u64;

        let mut gap_detected = false;
        match self.last_seq {
            None => {
                self.last_seq = Some(seq);
            }
            Some(prev) => {
                let delta = seq.wrapping_sub(prev);
                if delta == 0 || delta >= 32_768 {
                    // Late, duplicate, or RTX-retransmitted packet behind the highest seen seq:
                    // never rewind `last_seq` backwards (which would manufacture phantom gaps
                    // on the very next in-order RTP packet).
                } else {
                    if delta > 1 {
                        let lost = u64::from(delta - 1);
                        self.window_gaps += lost;
                        self.total_gaps += lost;
                        self.needs_pli = true;
                        gap_detected = true;
                    }
                    self.last_seq = Some(seq);
                }
            }
        }

        if self.last_rtp_ts.is_some_and(|prev_ts| prev_ts != rtp_timestamp) {
            self.current_au_seen_idr = false;
        }
        self.last_rtp_ts = Some(rtp_timestamp);

        self.inspect_rfc6184_payload(payload);

        if marker {
            self.window_frames += 1;
            self.total_frames += 1;
            if let Some(prev_arrival) = self.last_frame_arrival {
                let dt_ms = now.saturating_duration_since(prev_arrival).as_secs_f64() * 1000.0;
                if let Some(prev_dt) = self.prev_frame_interval_ms {
                    self.window_jitter_sum_ms += (dt_ms - prev_dt).abs();
                    self.window_jitter_samples += 1;
                }
                self.prev_frame_interval_ms = Some(dt_ms);
            }
            self.last_frame_arrival = Some(now);
            self.current_au_seen_idr = false;
        }

        gap_detected
    }

    pub fn take_pli_request(&mut self) -> bool {
        std::mem::take(&mut self.needs_pli)
    }

    /// Flushes and returns window statistics if at least `min_window` has elapsed.
    pub fn snapshot_and_reset(&mut self, now: Instant, min_window: Duration) -> Option<VideoWindowStats> {
        let elapsed = now.saturating_duration_since(self.window_start);
        if elapsed < min_window {
            return None;
        }
        let secs = elapsed.as_secs_f64().max(0.001);
        let stats = VideoWindowStats {
            fps: self.window_frames as f64 / secs,
            bitrate_mbps: (self.window_bytes as f64 * 8.0) / (secs * 1_000_000.0),
            packets_per_sec: self.window_packets as f64 / secs,
            gaps: self.window_gaps,
            idr_frames: self.window_idr_frames,
            avg_frame_jitter_ms: if self.window_jitter_samples > 0 {
                self.window_jitter_sum_ms / self.window_jitter_samples as f64
            } else {
                0.0
            },
        };

        self.window_start = now;
        self.window_packets = 0;
        self.window_bytes = 0;
        self.window_frames = 0;
        self.window_gaps = 0;
        self.window_idr_frames = 0;
        self.window_jitter_sum_ms = 0.0;
        self.window_jitter_samples = 0;

        Some(stats)
    }

    fn inspect_rfc6184_payload(&mut self, payload: &[u8]) {
        let Some(&first) = payload.first() else {
            return;
        };
        let nal_type = first & 0x1F;
        match nal_type {
            1..=23 => self.record_nal_type(nal_type),
            24 => {
                // STAP-A: sequence of [u16 BE len][NAL bytes...]
                let mut offset = 1usize;
                while offset + 2 <= payload.len() {
                    let len = u16::from_be_bytes([payload[offset], payload[offset + 1]]) as usize;
                    offset += 2;
                    if len == 0 || offset + len > payload.len() {
                        break;
                    }
                    let inner_type = payload[offset] & 0x1F;
                    self.record_nal_type(inner_type);
                    offset += len;
                }
            }
            28 => {
                // FU-A: [FU indicator][FU header (S|E|R|Type)]
                if payload.len() >= 2 {
                    let fu_header = payload[1];
                    let is_start = (fu_header & 0x80) != 0;
                    if is_start {
                        let inner_type = fu_header & 0x1F;
                        self.record_nal_type(inner_type);
                    }
                }
            }
            _ => {}
        }
    }

    fn record_nal_type(&mut self, nal_type: u8) {
        match nal_type {
            5 => {
                if !self.current_au_seen_idr {
                    self.current_au_seen_idr = true;
                    self.window_idr_frames += 1;
                    self.total_idr_frames += 1;
                    self.needs_pli = false;
                }
            }
            7 => self.total_sps += 1,
            8 => self.total_pps += 1,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_stapa_sps_pps_fua_idr_and_seq_gaps() {
        let t0 = Instant::now();
        let mut analyzer = H264RtpAnalyzer::new(t0);

        // STAP-A carrying SPS (7) + PPS (8)
        let stapa = [24, 0, 2, 0x67, 0x4d, 0, 2, 0x68, 0xee];
        assert!(!analyzer.on_rtp_packet(t0, 100, 9000, false, &stapa));
        assert_eq!(analyzer.total_sps, 1);
        assert_eq!(analyzer.total_pps, 1);

        // FU-A start packet carrying IDR (5)
        let fua_start = [0x7c, 0x85, 0x01, 0x02];
        assert!(!analyzer.on_rtp_packet(t0, 101, 9000, false, &fua_start));
        // FU-A end packet with marker=true
        let fua_end = [0x7c, 0x45, 0x03, 0x04];
        assert!(!analyzer.on_rtp_packet(t0 + Duration::from_millis(16), 102, 9000, true, &fua_end));
        assert_eq!(analyzer.total_idr_frames, 1);
        assert_eq!(analyzer.total_frames, 1);

        // Sequence jump 102 -> 105 (2 packets lost)
        let p_slice = [0x41, 0x9a];
        assert!(analyzer.on_rtp_packet(t0 + Duration::from_millis(33), 105, 10500, true, &p_slice));
        assert_eq!(analyzer.total_gaps, 2);
        assert!(analyzer.take_pli_request());

        // Advance smoothly to seq 190
        for s in 106..=190u16 {
            assert!(!analyzer.on_rtp_packet(t0 + Duration::from_millis(40), s, 12000, false, &p_slice));
        }
        assert_eq!(analyzer.total_gaps, 2);

        // Late RTX retransmit for seq 103 arrives after seq 190: must NOT rewind last_seq
        // or manufacture phantom gaps when seq 191 arrives next!
        assert!(!analyzer.on_rtp_packet(t0 + Duration::from_millis(41), 103, 10500, false, &p_slice));
        assert!(!analyzer.on_rtp_packet(t0 + Duration::from_millis(42), 191, 12000, true, &p_slice));
        assert_eq!(analyzer.total_gaps, 2);
    }
}
