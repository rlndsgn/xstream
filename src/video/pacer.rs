use std::time::{Duration, Instant};

const WINDOW_LEN: usize = 48;
/// Minimum spread between p90 and p25 ready-offsets (ms) required to recognize Xbox's
/// alternating 2-layer temporal encoding (big base P-frame ~8.5 ms vs small enhancement ~1.0 ms).
/// Below this spread (uniform frame sizes), the pacer stays at 0.0 ms added latency.
const MIN_ALTERNATION_SPREAD_MS: f64 = 2.5;
/// Hard ceiling on the adaptive pacing envelope (ms) so pacing never introduces sluggish feel.
const MAX_ENVELOPE_MS: f64 = 10.5;
/// Hard cap on any single frame hold duration (ms).
const MAX_HOLD_MS: f64 = 10.0;
/// Slew-rate limit on pacer re-entry after a bypass/IDR: never intentionally stretch pre-present
/// spacing beyond 17.6 ms (~18.3 ms post-present, well inside the 3 ms zigzag band) and never
/// pile pacing hold onto a frame that already arrived >= 17.6 ms after the previous present.
const MAX_PACED_SPACING_MS: f64 = 17.6;
/// Gentle post-burst spacing floor: if a non-IDR frame arrives artificially close (<14.0 ms)
/// after a stall/burst, space it out to 14.5 ms so back-to-back burst frames don't fire 1.8 ms apart.
const MIN_BURST_FLOOR_TRIGGER_MS: f64 = 14.0;
const MIN_BURST_FLOOR_MS: f64 = 14.5;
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

        if !self.enabled {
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

        let mut target = now;
        if self.envelope_ms >= 0.5 {
            let env_target = first_packet_at + Duration::from_secs_f64(self.envelope_ms / 1000.0);
            if env_target > target {
                target = env_target;
            }
        }

        if let Some(prev) = self.last_present_at {
            let since_last_ms = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
            // C: Gentle minimum post-burst spacing floor prevents 1.8 ms double-frame spikes
            // right after a router stall/burst (0.0 ms impact on clean 16.67 ms streams).
            if since_last_ms < MIN_BURST_FLOOR_TRIGGER_MS {
                let floor_target = prev + Duration::from_secs_f64(MIN_BURST_FLOOR_MS / 1000.0);
                if floor_target > target {
                    target = floor_target;
                }
            }
            // A: Slew-rate limit re-entry so we NEVER intentionally push spacing beyond
            // MAX_PACED_SPACING_MS (17.6 ms). If `now` already reached/passed slew_cap (e.g. a
            // frame arrived 20 ms late), clamp to `now` so we add 0.0 ms hold instead of piling
            // pace delay on top of a late frame!
            let slew_cap = prev + Duration::from_secs_f64(MAX_PACED_SPACING_MS / 1000.0);
            if target > slew_cap {
                target = slew_cap.max(now);
            }
        }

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
        let p90_idx = ((self.len * 90) / 100).min(self.len - 1);
        let p90 = sorted[p90_idx];
        let spread = p90 - p25;

        let raw_target = if spread >= MIN_ALTERNATION_SPREAD_MS {
            p90.clamp(0.0, MAX_ENVELOPE_MS)
        } else {
            0.0
        };

        // Fast attack to lock onto temporal alternation, gentle decay so brief still spells
        // don't collapse the envelope and cause re-lock zigzags.
        let alpha = if raw_target > self.envelope_ms {
            0.45
        } else {
            0.05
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
        pacer.mark_presented(hitch_now);

        // Next clean frame 16.67 ms after the bypassed hitch must slew-limit to <= 17.6 ms
        // spacing (preventing a second ~25 ms double-hitch!).
        let next_first = hitch_first + Duration::from_micros(16_667);
        let next_now = next_first + Duration::from_micros(1_200);
        let next_pres = pacer
            .plan_present_at(next_first, next_now, next_now, false)
            .unwrap_or(next_now);
        let dt_ms = next_pres.saturating_duration_since(hitch_now).as_secs_f64() * 1000.0;
        assert!(
            dt_ms <= 17.65,
            "slew-rate limit must prevent post-bypass double-hitch, got {dt_ms:.2} ms"
        );
        pacer.mark_presented(next_pres);

        // Late frame arriving 20 ms after previous present (between 17.6 ms slew cap and 22 ms
        // bypass) must get 0.0 ms hold — never pile pace delay onto an already-late frame!
        let late_first = next_pres + Duration::from_millis(19);
        let late_now = next_pres + Duration::from_millis(20);
        assert!(
            pacer
                .plan_present_at(late_first, late_now, late_now, false)
                .is_none(),
            "already-late frame (>= 17.6 ms) must present immediately with 0.0 ms hold"
        );
    }

    #[test]
    fn enforces_post_burst_min_floor_without_touching_clean_uniform_stream() {
        let mut pacer = AdaptiveFramePacer::new(true);
        let t0 = Instant::now();
        pacer.mark_presented(t0);

        // Back-to-back burst frame arriving 2 ms after previous present -> held to ~12 ms (10 ms cap)
        let burst_now = t0 + Duration::from_millis(2);
        let deadline = pacer
            .plan_present_at(burst_now, burst_now, burst_now, false)
            .expect("burst frame 2ms after previous must be gently spaced");
        assert!(deadline.saturating_duration_since(t0) >= Duration::from_millis(11));

        // Frame arriving 8 ms after previous present -> held to 14.5 ms spacing
        let close_now = t0 + Duration::from_millis(8);
        let deadline2 = pacer
            .plan_present_at(close_now, close_now, close_now, false)
            .expect("burst frame 8ms after previous must be spaced to 14.5ms");
        let dt2 = deadline2.saturating_duration_since(t0).as_secs_f64() * 1000.0;
        assert!((dt2 - 14.5).abs() < 0.1, "expected 14.5 ms floor, got {dt2:.2} ms");
    }
}
