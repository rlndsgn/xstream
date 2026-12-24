use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const START_CODE: [u8; 4] = [0x00, 0x00, 0x00, 0x01];

/// Trailing zero bytes appended to every emitted Access Unit to satisfy FFmpeg's
/// `AV_INPUT_BUFFER_PADDING_SIZE` (64 bytes), enabling zero-copy handoff into `libavcodec`.
pub const FFMPEG_INPUT_PADDING: usize = 64;

/// A complete, decoder-ready Annex-B H.264 Access Unit (one video frame).
#[derive(Debug)]
pub struct VideoAccessUnit {
    /// Annex-B H.264 bitstream followed by `FFMPEG_INPUT_PADDING` trailing zero bytes.
    pub annex_b: Vec<u8>,
    /// Exact byte length of the Annex-B bitstream excluding trailing FFmpeg zero padding.
    pub payload_len: usize,
    pub rtp_timestamp: u32,
    pub is_keyframe: bool,
    pub first_packet_at: Instant,
    pub assembled_at: Instant,
}

impl VideoAccessUnit {
    /// Returns the exact Annex-B H.264 bitstream bytes (without trailing FFmpeg zero padding).
    pub fn payload(&self) -> &[u8] {
        &self.annex_b[..self.payload_len]
    }
}

#[derive(Debug)]
struct BufferedRtp {
    rtp_timestamp: u32,
    marker: bool,
    arrival: Instant,
    payload: Vec<u8>,
}

/// Output produced when pushing packets or polling the LAN reorder timeout.
#[derive(Debug, Default)]
pub struct DepacketizerOutput {
    pub frames: Vec<VideoAccessUnit>,
    pub request_pli: bool,
    pub dropped_corrupt_frames: u64,
}

/// Minimal RFC 6184 H.264 Annex-B Access-Unit assembler tuned for direct LAN streaming.
///
/// Key properties:
/// - **0.0 ms added latency** when RTP packets arrive in order (emits immediately on `M=1`).
/// - **Bounded LAN reorder window** (default 7 ms) to absorb single-packet Wi-Fi reordering or
///   LAN RTCP NACK retransmissions without corrupting the decoder state.
/// - **Corruption gating:** drops incomplete/dependent P-frames on unrecoverable loss and signals
///   PLI until a clean IDR arrives (preventing green macroblock smears).
/// - **SPS/PPS caching:** caches latest SPS (7) & PPS (8) and auto-prepends them before any IDR
///   that omits them so hardware decoders (VA-API / VideoToolbox) recover on the very first IDR.
pub struct H264Depacketizer {
    max_reorder_wait: Duration,
    max_reorder_packets: usize,

    /// Monotonically extended next expected RTP sequence number (wrap-safe across `0xFFFF -> 0x0000`).
    expected_ext: Option<u64>,
    gap_started_at: Option<Instant>,
    /// Keyed by monotonically extended sequence number (`u64`) for wrap-safe ordering.
    reorder_buf: BTreeMap<u64, BufferedRtp>,

    // Current Access Unit assembly state (single-copy FU-A written directly into `au_buf`)
    au_buf: Vec<u8>,
    /// Small pool of recycled `au_buf` allocations returned by the decode thread (0 steady-state allocs).
    free_bufs: Vec<Vec<u8>>,
    au_rtp_ts: Option<u32>,
    au_first_arrival: Option<Instant>,
    au_has_idr: bool,
    au_has_sps: bool,
    au_has_pps: bool,
    au_corrupted: bool,

    // In-progress FU-A NAL assembly directly inside `au_buf`
    fua_active: bool,
    fua_nal_type: u8,
    fua_start_offset: usize,

    // Cached parameter sets (with 4-byte Annex-B start codes)
    cached_sps: Option<Vec<u8>>,
    cached_pps: Option<Vec<u8>>,

    // Decoder sync state: start waiting for IDR so decoder never sees orphan P-frames
    waiting_for_idr: bool,
    pending_pli: bool,

    // Telemetry counters
    pub total_frames_emitted: u64,
    pub total_keyframes_emitted: u64,
    pub total_packets_reordered: u64,
    pub total_gaps_unrecovered: u64,
    pub total_corrupt_frames_dropped: u64,
}

impl H264Depacketizer {
    pub fn new(max_reorder_wait: Duration) -> Self {
        Self {
            max_reorder_wait,
            max_reorder_packets: 64,
            expected_ext: None,
            gap_started_at: None,
            reorder_buf: BTreeMap::new(),
            au_buf: Vec::with_capacity(128 * 1024 + FFMPEG_INPUT_PADDING),
            free_bufs: Vec::with_capacity(8),
            au_rtp_ts: None,
            au_first_arrival: None,
            au_has_idr: false,
            au_has_sps: false,
            au_has_pps: false,
            au_corrupted: false,
            fua_active: false,
            fua_nal_type: 0,
            fua_start_offset: 0,
            cached_sps: None,
            cached_pps: None,
            waiting_for_idr: true,
            pending_pli: false,
            total_frames_emitted: 0,
            total_keyframes_emitted: 0,
            total_packets_reordered: 0,
            total_gaps_unrecovered: 0,
            total_corrupt_frames_dropped: 0,
        }
    }

    /// Returns a decoded `VideoAccessUnit::annex_b` allocation to the depacketizer pool so
    /// steady-state 60 fps streaming performs zero per-frame heap allocations.
    pub fn recycle_buffer(&mut self, mut buf: Vec<u8>) {
        if self.free_bufs.len() < 8 && buf.capacity() <= 2 * 1024 * 1024 {
            buf.clear();
            self.free_bufs.push(buf);
        }
    }

    fn take_au_buffer(&mut self) -> Vec<u8> {
        self.free_bufs
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(128 * 1024 + FFMPEG_INPUT_PADDING))
    }

    /// Updates the bounded reorder window and packet capacity dynamically for LAN vs. WAN/5G.
    ///
    /// - **Direct-LAN (`RTT < 12 ms`):** `11 ms / 64 packets` — pairs with our event-driven `2 ms`
    ///   grace + `5 ms` `str0m` NACK patch so single LAN packet drops repair via RTX (~4.5 ms)
    ///   without triggering PLI keyframe stalls.
    /// - **WAN / 5G (`!is_direct_lan` or `RTT >= 12 ms`):** scales to `(12 + 1.8 * RTT)` ms
    ///   (`20..=95 ms`) and `320` packets so fast `str0m` NACK + RTX repairs WAN drops cleanly
    ///   while failing over to PLI 2x faster if unrecoverable.
    ///
    /// In-order packets always bypass this buffer with **0.0 ms** added latency.
    pub fn configure_for_network(&mut self, is_direct_lan: bool, rtt_ms: Option<f64>) {
        let (wait, max_pkts) = compute_reorder_tuning(is_direct_lan, rtt_ms);
        self.max_reorder_wait = wait;
        self.max_reorder_packets = max_pkts;
    }

    /// Forces the depacketizer to gate output until the next clean IDR keyframe.
    pub fn reset_wait_for_idr(&mut self) {
        self.reset_current_au();
        self.waiting_for_idr = true;
        self.pending_pli = true;
    }

    /// Returns the deadline by which `poll_timeout` should be called if waiting on a missing packet.
    pub fn reorder_deadline(&self) -> Option<Instant> {
        self.gap_started_at.map(|t| t + self.max_reorder_wait)
    }

    /// Ingests one decrypted H.264 RTP packet from `str0m`.
    pub fn push_rtp(
        &mut self,
        now: Instant,
        seq: u16,
        rtp_timestamp: u32,
        marker: bool,
        payload: &[u8],
    ) -> DepacketizerOutput {
        let mut out = DepacketizerOutput::default();
        if payload.is_empty() {
            return out;
        }

        match self.expected_ext {
            None => {
                // First RTP packet of the stream
                self.expected_ext = Some(u64::from(seq) + 1);
                self.process_in_order(now, rtp_timestamp, marker, payload, &mut out);
            }
            Some(expected_ext) => {
                let expected = (expected_ext & 0xFFFF) as u16;
                let delta = seq.wrapping_sub(expected);
                if delta == 0 {
                    // Fast path (99.9% on LAN): exact in-order packet -> zero buffering!
                    self.expected_ext = Some(expected_ext + 1);
                    self.process_in_order(now, rtp_timestamp, marker, payload, &mut out);
                    self.drain_ready_buffered(now, &mut out);
                } else if delta < 32_768 {
                    // Ahead of expected_ext: packet arrived early (reorder or loss).
                    if self.gap_started_at.is_none() {
                        self.gap_started_at = Some(now);
                    }
                    let ext = expected_ext + u64::from(delta);
                    self.reorder_buf.entry(ext).or_insert_with(|| BufferedRtp {
                        rtp_timestamp,
                        marker,
                        arrival: now,
                        payload: payload.to_vec(),
                    });
                    self.total_packets_reordered += 1;

                    if self.reorder_buf.len() >= self.max_reorder_packets {
                        self.skip_missing_gap(now, &mut out);
                    } else {
                        self.poll_timeout_into(now, &mut out);
                    }
                } else {
                    // Late duplicate / old packet behind expected_ext -> ignore cleanly.
                }
            }
        }

        if std::mem::take(&mut self.pending_pli) {
            out.request_pli = true;
        }
        out
    }

    /// Must be polled when `reorder_deadline()` expires so a lost packet never stalls recovery.
    pub fn poll_timeout(&mut self, now: Instant) -> DepacketizerOutput {
        let mut out = DepacketizerOutput::default();
        self.poll_timeout_into(now, &mut out);
        if std::mem::take(&mut self.pending_pli) {
            out.request_pli = true;
        }
        out
    }

    fn poll_timeout_into(&mut self, now: Instant, out: &mut DepacketizerOutput) {
        if let Some(started) = self.gap_started_at
            && now.saturating_duration_since(started) >= self.max_reorder_wait
            && !self.reorder_buf.is_empty()
        {
            self.skip_missing_gap(now, out);
        }
    }

    fn drain_ready_buffered(&mut self, now: Instant, out: &mut DepacketizerOutput) {
        while let Some(expected_ext) = self.expected_ext {
            let Some(pkt) = self.reorder_buf.remove(&expected_ext) else {
                break;
            };
            self.expected_ext = Some(expected_ext + 1);
            self.process_in_order(pkt.arrival, pkt.rtp_timestamp, pkt.marker, &pkt.payload, out);
        }
        if self.reorder_buf.is_empty() {
            self.gap_started_at = None;
        } else {
            self.poll_timeout_into(now, out);
        }
    }

    fn skip_missing_gap(&mut self, now: Instant, out: &mut DepacketizerOutput) {
        let Some((&next_ext, _)) = self.reorder_buf.first_key_value() else {
            self.gap_started_at = None;
            return;
        };

        // Mark unrecovered loss -> corrupt current AU, wait for clean IDR, request PLI.
        self.total_gaps_unrecovered += 1;
        self.reset_current_au();
        self.waiting_for_idr = true;
        self.pending_pli = true;

        self.expected_ext = Some(next_ext);
        self.gap_started_at = None;

        self.drain_ready_buffered(now, out);
        if !self.reorder_buf.is_empty() {
            self.gap_started_at = Some(now);
        }
    }

    fn process_in_order(
        &mut self,
        arrival: Instant,
        rtp_timestamp: u32,
        marker: bool,
        payload: &[u8],
        out: &mut DepacketizerOutput,
    ) {
        // Timestamp transition without marker on previous AU -> flush previous AU first
        if let Some(prev_ts) = self.au_rtp_ts
            && prev_ts != rtp_timestamp
        {
            self.finalize_current_au(arrival, out);
        }

        if self.au_rtp_ts.is_none() {
            self.au_rtp_ts = Some(rtp_timestamp);
            self.au_first_arrival = Some(arrival);
        }

        self.depacketize_rfc6184(payload);

        if marker {
            self.finalize_current_au(arrival, out);
        }
    }

    fn depacketize_rfc6184(&mut self, payload: &[u8]) {
        let Some(&first) = payload.first() else {
            return;
        };
        let nal_type = first & 0x1F;
        match nal_type {
            1..=23 => {
                // Single NAL unit packet. Any dangling incomplete FU-A is corrupt.
                if self.fua_active {
                    self.fua_active = false;
                    self.au_corrupted = true;
                }
                self.append_nal(payload);
            }
            24 => {
                // STAP-A: sequence of [u16 BE len][NAL bytes...]
                if self.fua_active {
                    self.fua_active = false;
                    self.au_corrupted = true;
                }
                let mut offset = 1usize;
                while offset + 2 <= payload.len() {
                    let len = u16::from_be_bytes([payload[offset], payload[offset + 1]]) as usize;
                    offset += 2;
                    if len == 0 || offset + len > payload.len() {
                        self.au_corrupted = true;
                        break;
                    }
                    self.append_nal(&payload[offset..offset + len]);
                    offset += len;
                }
            }
            28 => {
                // FU-A: [FU indicator (F|NRI|28)][FU header (S|E|R|Type)][payload...]
                // Written directly into `au_buf` (single copy, zero intermediate `fua_buf`).
                if payload.len() < 2 {
                    self.au_corrupted = true;
                    return;
                }
                let fu_indicator = payload[0];
                let fu_header = payload[1];
                let is_start = (fu_header & 0x80) != 0;
                let is_end = (fu_header & 0x40) != 0;
                let inner_type = fu_header & 0x1F;
                let frag = &payload[2..];

                if is_start {
                    if self.fua_active {
                        // Previous FU-A never received an End packet -> corrupted
                        self.au_corrupted = true;
                    }
                    self.fua_active = true;
                    self.fua_nal_type = inner_type;
                    self.fua_start_offset = self.au_buf.len();
                    let reconstructed_hdr = (fu_indicator & 0xE0) | inner_type;
                    self.au_buf.extend_from_slice(&START_CODE);
                    self.au_buf.push(reconstructed_hdr);
                    self.au_buf.extend_from_slice(frag);
                } else if self.fua_active {
                    self.au_buf.extend_from_slice(frag);
                } else {
                    // Orphan middle/end fragment without start -> corrupted AU
                    self.au_corrupted = true;
                    return;
                }

                if is_end && self.fua_active {
                    self.fua_active = false;
                    match self.fua_nal_type {
                        5 => {
                            self.au_has_idr = true;
                        }
                        7 => {
                            self.cached_sps = Some(self.au_buf[self.fua_start_offset..].to_vec());
                            self.au_has_sps = true;
                        }
                        8 => {
                            self.cached_pps = Some(self.au_buf[self.fua_start_offset..].to_vec());
                            self.au_has_pps = true;
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                // Ignore unsupported packetization types (e.g. STAP-B/MTAP) safely
            }
        }
    }

    fn append_nal(&mut self, nal: &[u8]) {
        let Some(&hdr) = nal.first() else {
            return;
        };
        let nal_type = hdr & 0x1F;
        match nal_type {
            7 => {
                let mut sps = Vec::with_capacity(START_CODE.len() + nal.len());
                sps.extend_from_slice(&START_CODE);
                sps.extend_from_slice(nal);
                self.cached_sps = Some(sps);
                self.au_has_sps = true;
            }
            8 => {
                let mut pps = Vec::with_capacity(START_CODE.len() + nal.len());
                pps.extend_from_slice(&START_CODE);
                pps.extend_from_slice(nal);
                self.cached_pps = Some(pps);
                self.au_has_pps = true;
            }
            5 => {
                self.au_has_idr = true;
            }
            _ => {}
        }

        self.au_buf.extend_from_slice(&START_CODE);
        self.au_buf.extend_from_slice(nal);
    }

    fn finalize_current_au(&mut self, now: Instant, out: &mut DepacketizerOutput) {
        if self.fua_active {
            // Incomplete FU-A at frame boundary -> mark corrupt
            self.au_corrupted = true;
            self.fua_active = false;
        }

        let Some(rtp_ts) = self.au_rtp_ts.take() else {
            self.reset_current_au();
            return;
        };
        let first_arrival = self.au_first_arrival.take().unwrap_or(now);

        if self.au_buf.is_empty() {
            self.reset_current_au();
            return;
        }

        if self.au_corrupted {
            self.total_corrupt_frames_dropped += 1;
            out.dropped_corrupt_frames += 1;
            self.waiting_for_idr = true;
            self.pending_pli = true;
            self.reset_current_au();
            return;
        }

        if self.waiting_for_idr && !self.au_has_idr {
            // Still waiting for a clean IDR keyframe after startup or packet loss.
            // Note: we already cached any SPS/PPS carried in this AU above.
            self.reset_current_au();
            return;
        }

        if self.au_has_idr && (self.cached_sps.is_none() || self.cached_pps.is_none()) {
            // Never feed an IDR without valid SPS + PPS parameter sets; request fresh keyframe.
            self.waiting_for_idr = true;
            self.pending_pli = true;
            self.reset_current_au();
            return;
        }

        // If this is an IDR, ensure SPS + PPS are prepended if omitted from this AU.
        // Always append `FFMPEG_INPUT_PADDING` zero bytes so libavcodec decodes with zero memcpy!
        let (annex_b, payload_len) = if self.au_has_idr && (!self.au_has_sps || !self.au_has_pps) {
            let sps_len = if !self.au_has_sps {
                self.cached_sps.as_ref().map_or(0, Vec::len)
            } else {
                0
            };
            let pps_len = if !self.au_has_pps {
                self.cached_pps.as_ref().map_or(0, Vec::len)
            } else {
                0
            };
            let total_payload = sps_len + pps_len + self.au_buf.len();
            let mut combined = self.take_au_buffer();
            combined.clear();
            combined.reserve(total_payload + FFMPEG_INPUT_PADDING);
            if !self.au_has_sps
                && let Some(ref sps) = self.cached_sps
            {
                combined.extend_from_slice(sps);
            }
            if !self.au_has_pps
                && let Some(ref pps) = self.cached_pps
            {
                combined.extend_from_slice(pps);
            }
            combined.extend_from_slice(&self.au_buf);
            combined.resize(total_payload + FFMPEG_INPUT_PADDING, 0);
            (combined, total_payload)
        } else {
            let payload_len = self.au_buf.len();
            self.au_buf.resize(payload_len + FFMPEG_INPUT_PADDING, 0);
            let next_buf = self.take_au_buffer();
            let owned = std::mem::replace(&mut self.au_buf, next_buf);
            (owned, payload_len)
        };

        let is_keyframe = self.au_has_idr;
        if is_keyframe {
            self.waiting_for_idr = false;
            self.total_keyframes_emitted += 1;
        }
        self.total_frames_emitted += 1;

        out.frames.push(VideoAccessUnit {
            annex_b,
            payload_len,
            rtp_timestamp: rtp_ts,
            is_keyframe,
            first_packet_at: first_arrival,
            assembled_at: now,
        });

        self.reset_current_au();
    }

    fn reset_current_au(&mut self) {
        self.au_buf.clear();
        self.au_rtp_ts = None;
        self.au_first_arrival = None;
        self.au_has_idr = false;
        self.au_has_sps = false;
        self.au_has_pps = false;
        self.au_corrupted = false;
        self.fua_active = false;
        self.fua_start_offset = 0;
    }
}

/// Computes `(max_reorder_wait, max_reorder_packets)` for the active network path.
///
/// Paired with our event-driven `2 ms` grace + `5 ms` NACK `vendor/str0m` patch:
/// - Direct-LAN (`RTT < 12 ms`): `11 ms / 64 packets` (covers 2 ms AMPDU grace + ~2.4 ms LAN RTT
///   + jitter so single LAN drops repair via RTX with 0 PLIs; still 0.0 ms latency in-order!).
/// - Remote WAN / 5G: `(12 + 1.8 * RTT)` ms clamped to `20..=95 ms`, `320` packets (on 5 ms
///   Fiber WAN -> `21 ms`, covering fast NACK + RTT + jitter while recovering 2x faster!).
pub fn compute_reorder_tuning(is_direct_lan: bool, rtt_ms: Option<f64>) -> (Duration, usize) {
    if is_direct_lan && rtt_ms.unwrap_or(0.0) < 12.0 {
        return (Duration::from_millis(11), 64);
    }
    let rtt = rtt_ms.unwrap_or(20.0).max(0.0);
    let wait_ms = (12.0 + rtt * 1.8).clamp(20.0, 95.0).round() as u64;
    (Duration::from_millis(wait_ms), 320)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_stapa_sps_pps_and_fua_idr_with_zero_delay() {
        let t0 = Instant::now();
        let mut dep = H264Depacketizer::new(Duration::from_millis(4));

        // Orphan P-frame before first IDR must be gated out
        let p_slice = [0x41, 0x9a, 0x01];
        let o0 = dep.push_rtp(t0, 10, 1000, true, &p_slice);
        assert!(o0.frames.is_empty());

        // STAP-A with SPS (0x67, 0x64) + PPS (0x68, 0xee)
        let stapa = [24, 0, 2, 0x67, 0x64, 0, 2, 0x68, 0xee];
        let o1 = dep.push_rtp(t0, 11, 2000, false, &stapa);
        assert!(o1.frames.is_empty());

        // FU-A start (IDR=5, NRI=3 -> reconstructed hdr 0x65)
        let fua_s = [0x7c, 0x85, 0xaa, 0xbb];
        let o2 = dep.push_rtp(t0, 12, 2000, false, &fua_s);
        assert!(o2.frames.is_empty());

        // FU-A end with marker=true -> immediately emitted
        let fua_e = [0x7c, 0x45, 0xcc, 0xdd];
        let o3 = dep.push_rtp(t0, 13, 2000, true, &fua_e);
        assert_eq!(o3.frames.len(), 1);
        let au = &o3.frames[0];
        assert!(au.is_keyframe);
        assert_eq!(
            au.payload(),
            &[
                0, 0, 0, 1, 0x67, 0x64, // SPS
                0, 0, 0, 1, 0x68, 0xee, // PPS
                0, 0, 0, 1, 0x65, 0xaa, 0xbb, 0xcc, 0xdd, // IDR
            ]
        );
        assert_eq!(au.annex_b.len(), au.payload_len + FFMPEG_INPUT_PADDING);
        assert!(au.annex_b[au.payload_len..].iter().all(|&b| b == 0));

        // Recycle buffer back to pool and verify next P-frame reuses it cleanly
        let reused_ptr = o3.frames[0].annex_b.as_ptr();
        dep.recycle_buffer(o3.frames.into_iter().next().unwrap().annex_b);

        // Next P-frame now passes through cleanly
        let o4 = dep.push_rtp(t0 + Duration::from_millis(16), 14, 3500, true, &p_slice);
        assert_eq!(o4.frames.len(), 1);
        assert!(!o4.frames[0].is_keyframe);
        assert_eq!(o4.frames[0].payload(), &[0, 0, 0, 1, 0x41, 0x9a, 0x01]);
        // Second frame after recycle reuses the pooled allocation on the next swap
        dep.recycle_buffer(o4.frames.into_iter().next().unwrap().annex_b);
        let o5 = dep.push_rtp(t0 + Duration::from_millis(32), 15, 5000, true, &p_slice);
        assert_eq!(o5.frames[0].annex_b.as_ptr(), reused_ptr);
    }

    #[test]
    fn reorders_single_swapped_packet_within_lan_window() {
        let t0 = Instant::now();
        let mut dep = H264Depacketizer::new(Duration::from_millis(4));

        // Seed SPS/PPS + IDR first
        let stapa = [24, 0, 2, 0x67, 0x64, 0, 2, 0x68, 0xee];
        dep.push_rtp(t0, 100, 1000, false, &stapa);
        dep.push_rtp(t0, 101, 1000, true, &[0x65, 0x11]);

        // Packet 103 arrives 1ms BEFORE packet 102 (FU-A end before FU-A start of a P-frame)
        let fua_e = [0x5c, 0x41, 0x33, 0x44];
        let o1 = dep.push_rtp(t0 + Duration::from_millis(16), 103, 2500, true, &fua_e);
        assert!(o1.frames.is_empty());
        assert!(!o1.request_pli);

        // Packet 102 arrives 1ms later -> reordered cleanly, full P-frame emitted!
        let fua_s = [0x5c, 0x81, 0x11, 0x22];
        let o2 = dep.push_rtp(t0 + Duration::from_millis(17), 102, 2500, false, &fua_s);
        assert_eq!(o2.frames.len(), 1);
        assert!(!o2.request_pli);
        assert_eq!(
            o2.frames[0].payload(),
            &[0, 0, 0, 1, 0x41, 0x11, 0x22, 0x33, 0x44]
        );
    }

    #[test]
    fn reorders_swapped_packet_across_u16_wraparound() {
        let t0 = Instant::now();
        let mut dep = H264Depacketizer::new(Duration::from_millis(7));

        // Seed SPS/PPS at 0xFFFE and IDR at 0xFFFF
        let stapa = [24, 0, 2, 0x67, 0x64, 0, 2, 0x68, 0xee];
        dep.push_rtp(t0, 0xFFFE, 1000, false, &stapa);
        let idr = dep.push_rtp(t0, 0xFFFF, 1000, true, &[0x65, 0x11]);
        assert_eq!(idr.frames.len(), 1);

        // Packet 0x0001 arrives BEFORE 0x0000 across the 16-bit wrap boundary!
        let fua_e = [0x5c, 0x41, 0x33, 0x44];
        let o1 = dep.push_rtp(t0 + Duration::from_millis(16), 0x0001, 2500, true, &fua_e);
        assert!(o1.frames.is_empty());
        assert!(!o1.request_pli);

        // Packet 0x0000 arrives 1ms later -> MUST drain 0x0001 immediately with zero false gap/PLI!
        let fua_s = [0x5c, 0x81, 0x11, 0x22];
        let o2 = dep.push_rtp(t0 + Duration::from_millis(17), 0x0000, 2500, false, &fua_s);
        assert_eq!(o2.frames.len(), 1);
        assert!(!o2.request_pli);
        assert_eq!(dep.total_gaps_unrecovered, 0);
        assert_eq!(
            o2.frames[0].payload(),
            &[0, 0, 0, 1, 0x41, 0x11, 0x22, 0x33, 0x44]
        );
    }

    #[test]
    fn requests_pli_and_gates_until_clean_idr_on_unrecovered_loss() {
        let t0 = Instant::now();
        let mut dep = H264Depacketizer::new(Duration::from_millis(4));

        // Initial clean IDR
        let stapa = [24, 0, 2, 0x67, 0x64, 0, 2, 0x68, 0xee];
        dep.push_rtp(t0, 1, 1000, false, &stapa);
        assert_eq!(dep.push_rtp(t0, 2, 1000, true, &[0x65, 0x01]).frames.len(), 1);

        // Packet 3 is LOST; packet 4 arrives (P-frame)
        let o1 = dep.push_rtp(t0 + Duration::from_millis(16), 4, 2500, true, &[0x41, 0x02]);
        assert!(o1.frames.is_empty());

        // 5ms later timeout expires -> PLI triggered, P-frame dropped
        let o2 = dep.poll_timeout(t0 + Duration::from_millis(21));
        assert!(o2.request_pli);
        assert!(o2.frames.is_empty());

        // Subsequent P-frame (seq 5) is gated out until IDR arrives
        let o3 = dep.push_rtp(t0 + Duration::from_millis(32), 5, 4000, true, &[0x41, 0x03]);
        assert!(o3.frames.is_empty());

        // Fresh IDR (seq 6) without SPS/PPS -> auto-prepends cached SPS/PPS and resumes!
        let o4 = dep.push_rtp(t0 + Duration::from_millis(48), 6, 5500, true, &[0x65, 0x99]);
        assert_eq!(o4.frames.len(), 1);
        assert!(o4.frames[0].is_keyframe);
        assert_eq!(
            o4.frames[0].payload(),
            &[
                0, 0, 0, 1, 0x67, 0x64, // auto-prepended SPS
                0, 0, 0, 1, 0x68, 0xee, // auto-prepended PPS
                0, 0, 0, 1, 0x65, 0x99, // IDR
            ]
        );
    }

    #[test]
    fn reorder_tuning_matches_fast_5ms_nack_for_lan_and_wan_5g() {
        // Direct-LAN stays at 11 ms / 64 packets (covers 2 ms grace + 2.4 ms RTT + jitter)
        assert_eq!(
            compute_reorder_tuning(true, Some(2.5)),
            (Duration::from_millis(11), 64)
        );
        // Low-RTT Fiber WAN (5 ms RTT -> 21 ms covers 2-5 ms NACK + 5 ms RTT + jitter)
        assert_eq!(
            compute_reorder_tuning(false, Some(5.0)),
            (Duration::from_millis(21), 320)
        );
        // Remote 5 GHz Wi-Fi (18 ms RTT -> 44 ms NACK window, 320 packets)
        assert_eq!(
            compute_reorder_tuning(false, Some(18.0)),
            (Duration::from_millis(44), 320)
        );
        // 5G cellular hotspot (40 ms RTT -> 84 ms NACK window, 320 packets)
        assert_eq!(
            compute_reorder_tuning(false, Some(40.0)),
            (Duration::from_millis(84), 320)
        );
        // Extreme WAN clamps safely at 95 ms
        assert_eq!(
            compute_reorder_tuning(false, Some(120.0)),
            (Duration::from_millis(95), 320)
        );
    }
}
