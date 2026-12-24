use std::time::{Duration, Instant};

const WINDOW_LEN: usize = 16;
/// Minimum spread between p85 and p25 ready-offsets (ms) required to recognize Xbox's
/// alternating 2-layer temporal encoding (big base P-frame ~8.5 ms vs small enhancement ~1.0 ms).
/// Below this spread (uniform frame sizes), the pacer stays at 0.0 ms added latency.
const MIN_ALTERNATION_SPREAD_MS: f64 = 2.5;
/// Hard ceiling on the adaptive pacing envelope (ms) so pacing never introduces sluggish feel.
const MAX_ENVELOPE_MS: f64 = 10.5;
/// Hard cap on any single frame hold duration (ms).
const MAX_HOLD_MS: f64 = 10.0;
/// If time since previous present exceeds this (e.g. after a Wi-Fi stall or hitch), bypass pacing
/// and present immediately with 0.0 ms wait.
const POST_HITCH_BYPASS_MS: u64 = 22;

/// Zero-allocation adaptive first-packet micro-pacer that flattens Xbox's 2-layer temporal
/// H.264 pacing sawtooth (`~9 ms / ~24 ms` alternating present intervals) down to a steady
/// `16.67 ms` cadence without adding latency to big frames, uniform streams, or post-hitch frames.
///
/// How it works:
/// - Xbox starts transmitting every frame on a razor-flat `16.67 ± 0.8 ms` beat (`first_packet_at`),
///   but big base-layer P-frames (~95 KB) finish `~8.5 ms` after `first_packet_at` while small
///   enhancement-layer P-frames (~35 KB) finish `~1.0 ms` after `first_packet_at`.
/// - By aligning early small frames to the sliding `p85` ready-offset from `first_packet_at`,
///   big frames present with **0.0 ms** extra delay and every consecutive pair lands `16.67 ms` apart.
/// - When Xbox emits uniform-sized frames (`p85 - p25 < 2.5 ms`), the envelope smoothly decays
///   to `0.0 ms` (pure raw pass-through).
#[derive(Debug, Clone)]
pub struct AdaptiveFramePacer {
    enabled: bool,
    ready_offsets_ms: [f64; WINDOW_LEN],
    len: usize,
    idx: usize,
    envelope_ms: f64,
    last_present_at: Option<Instant>,
}

impl Default for AdaptiveFramePacer {
    fn default() -> Self {
        Self::new(true)
    }
}

impl AdaptiveFramePacer {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ready_offsets_ms: [0.0; WINDOW_LEN],
            len: 0,
            idx: 0,
            envelope_ms: 0.0,
            last_present_at: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.envelope_ms = 0.0;
        }
    }

    pub fn envelope_ms(&self) -> f64 {
        self.envelope_ms
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.idx = 0;
        self.envelope_ms = 0.0;
        self.last_present_at = None;
    }

    pub fn mark_presented(&mut self, at: Instant) {
        self.last_present_at = Some(at);
    }

    /// Evaluates a freshly decoded frame and returns `Some(target_present_at)` if the frame
    /// arrived artificially early (small enhancement layer) and should be held briefly for flat
    /// `16.67 ms` spacing, or `None` if it should be presented immediately (**0.0 ms wait**).
    pub fn plan_present_at(
        &mut self,
        first_packet_at: Instant,
        assembled_at: Instant,
        now: Instant,
        is_keyframe: bool,
    ) -> Option<Instant> {
        let reasm_ms = assembled_at
            .saturating_duration_since(first_packet_at)
            .as_secs_f64()
            * 1000.0;
        let ready_ms = now
            .saturating_duration_since(first_packet_at)
            .as_secs_f64()
            * 1000.0;

        // Only feed clean, non-stalled P-frames into the sliding envelope estimator so
        // 30-second IDRs or Wi-Fi stalls can never inflate steady-state latency.
        if !is_keyframe && reasm_ms <= 14.0 && ready_ms <= 16.0 {
            self.ready_offsets_ms[self.idx] = ready_ms;
            self.idx = (self.idx + 1) % WINDOW_LEN;
            if self.len < WINDOW_LEN {
                self.len += 1;
            }
            self.recompute_envelope();
        }

        if !self.enabled || self.envelope_ms < 0.5 {
            return None;
        }

        // Never delay IDR keyframes or frames arriving right after a hitch/stall.
        if is_keyframe
            || self.last_present_at.is_some_and(|prev| {
                now.saturating_duration_since(prev) >= Duration::from_millis(POST_HITCH_BYPASS_MS)
            })
        {
            return None;
        }

        let target = first_packet_at + Duration::from_secs_f64(self.envelope_ms / 1000.0);
        if target <= now {
            return None;
        }
        let max_deadline = now + Duration::from_secs_f64(MAX_HOLD_MS / 1000.0);
        Some(target.min(max_deadline))
    }

    fn recompute_envelope(&mut self) {
        if self.len < 8 {
            return;
        }
        let mut sorted = [0.0f64; WINDOW_LEN];
        sorted[..self.len].copy_from_slice(&self.ready_offsets_ms[..self.len]);
        sorted[..self.len].sort_by(|a, b| a.total_cmp(b));

        let p25 = sorted[self.len / 4];
        let p85_idx = ((self.len * 85) / 100).min(self.len - 1);
        let p85 = sorted[p85_idx];
        let spread = p85 - p25;

        let raw_target = if spread >= MIN_ALTERNATION_SPREAD_MS {
            p85.clamp(0.0, MAX_ENVELOPE_MS)
        } else {
            0.0
        };

        // Fast attack to lock onto temporal alternation, smooth decay back to 0 when uniform.
        let alpha = if raw_target > self.envelope_ms {
            0.30
        } else {
            0.12
        };
        self.envelope_ms = self.envelope_ms * (1.0 - alpha) + raw_target * alpha;
        if self.envelope_ms < 0.4 && raw_target == 0.0 {
            self.envelope_ms = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flattens_xbox_two_layer_alternating_cadence_with_zero_delay_on_big_frames() {
        let mut pacer = AdaptiveFramePacer::new(true);
        let t0 = Instant::now();
        let mut present_times: Vec<Instant> = Vec::new();

        // Simulate 40 frames of Xbox 2-layer temporal alternation:
        // first_packet_at every 16.67 ms, alternating big (reasm=8.5ms) and small (reasm=1.0ms)
        for i in 0..40u64 {
            let first = t0 + Duration::from_micros(i * 16_667);
            let is_big = i % 2 == 0;
            let reasm_us = if is_big { 8_500 } else { 1_000 };
            let assembled = first + Duration::from_micros(reasm_us);
            let now = assembled + Duration::from_micros(600); // 0.6 ms decode

            let deadline = pacer.plan_present_at(first, assembled, now, false);
            let presented_at = deadline.unwrap_or(now);
            if i >= 20 {
                if is_big {
                    // Big frames must have 0.0 ms added hold!
                    assert!(
                        deadline.is_none()
                            || presented_at.saturating_duration_since(now) < Duration::from_micros(500),
                        "Big frame {i} unexpectedly held by {:?}",
                        presented_at.saturating_duration_since(now)
                    );
                } else {
                    // Small frames are smoothly aligned to the big-frame envelope!
                    assert!(deadline.is_some(), "Small frame {i} should be paced");
                }
            }
            pacer.mark_presented(presented_at);
            present_times.push(presented_at);
        }

        // Verify steady-state spacing (frames 25..40) is razor-flat ~16.67 ms (within 1.5 ms)!
        for w in present_times[25..].windows(2) {
            let dt_ms = w[1].saturating_duration_since(w[0]).as_secs_f64() * 1000.0;
            assert!(
                (dt_ms - 16.667).abs() < 1.5,
                "Expected flat ~16.67 ms spacing, got {dt_ms:.2} ms"
            );
        }
    }

    #[test]
    fn stays_at_zero_hold_for_uniform_frame_sizes() {
        let mut pacer = AdaptiveFramePacer::new(true);
        let t0 = Instant::now();
        for i in 0..24u64 {
            let first = t0 + Duration::from_micros(i * 16_667);
            let assembled = first + Duration::from_micros(1_500);
            let now = assembled + Duration::from_micros(600);
            assert!(pacer.plan_present_at(first, assembled, now, false).is_none());
            pacer.mark_presented(now);
        }
        assert_eq!(pacer.envelope_ms(), 0.0);
    }

    #[test]
    fn bypasses_immediately_on_keyframe_or_post_hitch_frame() {
        let mut pacer = AdaptiveFramePacer::new(true);
        let t0 = Instant::now();
        // Warm up alternating envelope
        for i in 0..24u64 {
            let first = t0 + Duration::from_micros(i * 16_667);
            let reasm_us = if i % 2 == 0 { 8_500 } else { 1_000 };
            let assembled = first + Duration::from_micros(reasm_us);
            let now = assembled + Duration::from_micros(600);
            let p = pacer.plan_present_at(first, assembled, now, false).unwrap_or(now);
            pacer.mark_presented(p);
        }
        assert!(pacer.envelope_ms() > 6.0);

        // IDR keyframe must NEVER be delayed
        let idr_first = t0 + Duration::from_micros(24 * 16_667);
        let idr_now = idr_first + Duration::from_micros(1_500);
        assert!(pacer.plan_present_at(idr_first, idr_now, idr_now, true).is_none());

        // Post-hitch frame (>22 ms after last present) must NEVER be delayed
        let hitch_first = t0 + Duration::from_micros(24 * 16_667 + 50_000);
        let hitch_now = hitch_first + Duration::from_micros(1_200);
        assert!(
            pacer
                .plan_present_at(hitch_first, hitch_now, hitch_now, false)
                .is_none()
        );
    }
}
