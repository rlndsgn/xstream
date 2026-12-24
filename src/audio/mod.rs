pub mod opus;

use crate::audio::opus::{
    OPUS_CHANNELS, OPUS_DEFAULT_FRAME_SAMPLES_PER_CH, OPUS_MAX_FRAME_SAMPLES_PER_CH,
    OPUS_SAMPLE_RATE, OpusDecoder,
};
use anyhow::Result;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use anyhow::anyhow;
use rtrb::{Consumer, RingBuffer};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::audio::{AudioCallback, AudioDevice, AudioSpecDesired};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use tracing::{debug, warn};

/// Incoming raw Opus RTP audio packet forwarded zero-copy from the `str0m` network thread.
#[derive(Debug)]
pub struct OpusAudioPacket {
    pub seq: u16,
    pub payload: Arc<[u8]>,
}

/// Procedural Xbox Series X / `xbox.com/play`-inspired UI navigation & action sounds (0ms prime).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiSound {
    /// Crisp soft woody-glassy micro-blip as focus jumps between cards or menu items.
    Move,
    /// Airy subtle upward chime when switching tabs or opening filters.
    Tab,
    /// Warm two-note Xbox confirmation chime when launching or selecting.
    Confirm,
    /// Soft descending velvet tone when backing out or closing a menu.
    Back,
    /// Gentle low muted double-knock when clicking a locked/unentitled title.
    Blocked,
}

/// Lock-free SPSC ring capacity (~340 ms @ 48 kHz stereo f32).
const RING_CAPACITY_FLOATS: usize = 32_768;
/// Lock-free SPSC ring capacity for zero-latency procedural UI sounds (~340 ms @ 48 kHz stereo).
const UI_SFX_RING_FLOATS: usize = 32_768;
/// Default Direct-LAN initial prime cushion (~36 ms — keeps a ~22 ms floor beneath Xbox's 20 ms
/// Opus packet sawtooth so minor Wi-Fi/IDR bursts never trigger LAN underruns).
const LAN_PRIME_MS: usize = 36;
/// Default Direct-LAN ceiling above which the RT callback trims oldest frames (~72 ms).
const LAN_MAX_QUEUED_MS: usize = 72;
/// Default Direct-LAN target trim depth (~36 ms).
const LAN_TARGET_TRIM_MS: usize = 36;
/// Margin above `target_trim` that triggers a gentle sustained-excess trim after ~1.5 seconds
/// (~280 callbacks @ 5.33 ms) so post-hitch audio queue settles tightly around 36–44 ms instead
/// of camping at 55–70 ms between periodic router hitches.
const SUSTAINED_EXCESS_MARGIN_MS: usize = 8;
const SUSTAINED_EXCESS_CALLBACKS: u32 = 280;
/// Hardware callback quantum (256 frames @ 48 kHz = 5.33 ms — crisp low-latency PipeWire RT / SDL2).
#[cfg(any(not(any(target_os = "macos", target_os = "android")), test))]
const AUDIO_QUANTUM_FRAMES: u32 = 256;
/// Ignore startup connection handshake blips for the first ~2.5s of callbacks (~460 callbacks @ 5.33ms).
const WARMUP_CALLBACKS: u64 = 460;

const fn ms_to_stereo_floats(ms: usize) -> usize {
    ((OPUS_SAMPLE_RATE as usize * OPUS_CHANNELS * ms) / 1000) & !1usize
}

fn stereo_floats_to_ms(floats: usize) -> f64 {
    (floats as f64) * 1000.0 / (OPUS_SAMPLE_RATE as f64 * OPUS_CHANNELS as f64)
}

/// Computes `(prime_ms, max_queued_ms, target_trim_ms)` for the active network route.
///
/// - Direct-LAN (`RTT < 15 ms`): strictly locked at the tight `38 / 85 / 42 ms` profile.
/// - Low-RTT Fiber Direct-WAN (`!is_relay`, `RTT < 15 ms`, `jitter < 4.5 ms`): keeps lip-sync
///   tight at `42..56 / 88..102 / 48..62 ms` so audio never camps at `110-129 ms` after a blip.
/// - Higher-RTT remote Wi-Fi / 5G hotspot / TURN relay: automatically widens the jitter cushion
///   so cellular/WAN bursts don't oscillate between underruns and trims.
pub fn compute_audio_buffer_ms(
    is_direct_lan: bool,
    is_relay: bool,
    rtt_ms: Option<f64>,
    jitter_ms: f64,
) -> (usize, usize, usize) {
    if is_direct_lan && !is_relay && rtt_ms.unwrap_or(0.0) < 15.0 {
        return (LAN_PRIME_MS, LAN_MAX_QUEUED_MS, LAN_TARGET_TRIM_MS);
    }
    let rtt = rtt_ms.unwrap_or(30.0);
    let jit = jitter_ms.clamp(0.0, 25.0);
    // Fiber-to-fiber Direct P2P WAN (<15 ms RTT, low jitter): stay tight like LAN + small WAN margin
    if !is_relay && rtt < 15.0 && jit < 4.5 {
        let prime_ms = (42.0 + jit * 2.5).clamp(42.0, 56.0).round() as usize;
        let max_ms = (prime_ms + 42).clamp(88, 102);
        let trim_ms = (prime_ms + 6).min(max_ms.saturating_sub(25));
        return (prime_ms, max_ms, trim_ms);
    }
    let base_prime = if is_relay || rtt >= 35.0 || jit >= 3.5 {
        65.0
    } else {
        50.0
    };
    let prime_ms = (base_prime + jit * 3.5).clamp(50.0, 100.0).round() as usize;
    let max_ms = ((prime_ms as f64) * 2.35).clamp(130.0, 240.0).round() as usize;
    let trim_ms = (prime_ms + 12).min(max_ms.saturating_sub(30));
    (prime_ms, max_ms, trim_ms)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AudioTelemetrySnapshot {
    pub packets_decoded: u64,
    pub plc_frames: u64,
    pub underruns: u64,
    pub drift_trims: u64,
    pub queued_ms: f64,
    pub prime_ms: usize,
    pub max_queued_ms: usize,
    pub target_trim_ms: usize,
}

struct AudioCounters {
    packets_decoded: AtomicU64,
    plc_frames: AtomicU64,
    underruns: AtomicU64,
    drift_trims: AtomicU64,
    last_queued_floats: AtomicUsize,
    /// Lock-free adaptive jitter thresholds read by the RT audio callback (initialized to LAN defaults).
    prime_floats: AtomicUsize,
    max_queued_floats: AtomicUsize,
    target_trim_floats: AtomicUsize,
}

impl Default for AudioCounters {
    fn default() -> Self {
        Self {
            packets_decoded: AtomicU64::new(0),
            plc_frames: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            drift_trims: AtomicU64::new(0),
            last_queued_floats: AtomicUsize::new(0),
            prime_floats: AtomicUsize::new(ms_to_stereo_floats(LAN_PRIME_MS)),
            max_queued_floats: AtomicUsize::new(ms_to_stereo_floats(LAN_MAX_QUEUED_MS)),
            target_trim_floats: AtomicUsize::new(ms_to_stereo_floats(LAN_TARGET_TRIM_MS)),
        }
    }
}

/// Shared lock-free pull state owned exclusively by the real-time audio callback thread.
struct RtAudioPuller {
    consumer: Consumer<f32>,
    ui_consumer: Consumer<f32>,
    counters: Arc<AudioCounters>,
    primed: bool,
    callbacks_since_first_prime: u64,
    sustained_excess_callbacks: u32,
}

impl RtAudioPuller {
    fn pull_interleaved_f32(&mut self, out: &mut [f32]) {
        let prime_threshold = self.counters.prime_floats.load(Ordering::Relaxed);
        let max_queued = self.counters.max_queued_floats.load(Ordering::Relaxed);
        let target_trim = self.counters.target_trim_floats.load(Ordering::Relaxed);

        // Wait until the route-appropriate cushion exists on startup or after an underrun
        let available = self.consumer.slots();
        self.counters
            .last_queued_floats
            .store(available, Ordering::Relaxed);
        if !self.primed {
            if available < prime_threshold {
                out.fill(0.0);
                self.mix_ui_sfx_into(out);
                return;
            }
            self.primed = true;
        }
        self.callbacks_since_first_prime = self.callbacks_since_first_prime.saturating_add(1);

        // Shed excess latency if audio drifted above max_queued (immediately) OR camped above
        // target_trim + 8 ms continuously for ~1.5 seconds after a transient Wi-Fi spike.
        // Capture the first 32 stereo frames (0.67 ms) of the discarded head into a stack buffer
        // so we can linearly crossfade into the post-trim audio with zero clicks and zero allocs.
        let sustained_threshold = target_trim
            .saturating_add(ms_to_stereo_floats(SUSTAINED_EXCESS_MARGIN_MS))
            .min(max_queued);
        if available > sustained_threshold {
            self.sustained_excess_callbacks = self.sustained_excess_callbacks.saturating_add(1);
        } else {
            self.sustained_excess_callbacks = 0;
        }
        let should_trim =
            available > max_queued || self.sustained_excess_callbacks >= SUSTAINED_EXCESS_CALLBACKS;

        let mut trim_fade_buf = [0.0f32; 64];
        let mut trim_fade_len = 0usize;
        if should_trim {
            self.sustained_excess_callbacks = 0;
            let mut to_discard = available.saturating_sub(target_trim);
            to_discard &= !1usize; // preserve L/R channel alignment
            if to_discard > 0
                && let Ok(chunk) = self.consumer.read_chunk(to_discard)
            {
                let (a, b) = chunk.as_slices();
                let take_a = a.len().min(trim_fade_buf.len());
                trim_fade_buf[..take_a].copy_from_slice(&a[..take_a]);
                let rem = trim_fade_buf.len() - take_a;
                let take_b = b.len().min(rem);
                if take_b > 0 {
                    trim_fade_buf[take_a..take_a + take_b].copy_from_slice(&b[..take_b]);
                }
                trim_fade_len = (take_a + take_b) & !1usize;
                chunk.commit_all();
                self.counters.drift_trims.fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut written = 0usize;
        while written < out.len() {
            let remaining = out.len() - written;
            let avail = self.consumer.slots();
            if avail == 0 {
                break;
            }
            let take = remaining.min(avail);
            match self.consumer.read_chunk(take) {
                Ok(chunk) => {
                    let (a, b) = chunk.as_slices();
                    out[written..written + a.len()].copy_from_slice(a);
                    written += a.len();
                    if !b.is_empty() {
                        out[written..written + b.len()].copy_from_slice(b);
                        written += b.len();
                    }
                    chunk.commit_all();
                }
                Err(_) => break,
            }
        }

        if trim_fade_len >= 2 {
            let cf_floats = written.min(trim_fade_len) & !1usize;
            let cf_frames = cf_floats / 2;
            for f in 0..cf_frames {
                let alpha = (f + 1) as f32 / (cf_frames + 1) as f32;
                let inv = 1.0 - alpha;
                let idx = f * 2;
                out[idx] = trim_fade_buf[idx] * inv + out[idx] * alpha;
                out[idx + 1] = trim_fade_buf[idx + 1] * inv + out[idx + 1] * alpha;
            }
        }

        if written < out.len() {
            // Underrun: apply gentle fade-out over up to 16 stereo samples at the seam to avoid clicks.
            let fade_len = written.min(32);
            if fade_len >= 2 {
                let start = written - fade_len;
                for (i, sample) in out[start..written].iter_mut().enumerate() {
                    let gain = 1.0 - (i as f32 / fade_len as f32);
                    *sample *= gain;
                }
            }
            out[written..].fill(0.0);
            if self.callbacks_since_first_prime > WARMUP_CALLBACKS {
                self.counters.underruns.fetch_add(1, Ordering::Relaxed);
            }
            if written == 0 {
                self.primed = false;
            }
            self.sustained_excess_callbacks = 0;
        }
        self.mix_ui_sfx_into(out);
    }

    /// Mixes zero-latency procedural UI navigation sounds directly into the RT output buffer.
    fn mix_ui_sfx_into(&mut self, out: &mut [f32]) {
        let mut mixed = 0usize;
        while mixed < out.len() {
            let avail = self.ui_consumer.slots();
            if avail == 0 {
                break;
            }
            let take = (out.len() - mixed).min(avail);
            match self.ui_consumer.read_chunk(take) {
                Ok(chunk) => {
                    let (a, b) = chunk.as_slices();
                    for &s in a {
                        out[mixed] = (out[mixed] + s).clamp(-0.98, 0.98);
                        mixed += 1;
                    }
                    for &s in b {
                        out[mixed] = (out[mixed] + s).clamp(-0.98, 0.98);
                        mixed += 1;
                    }
                    chunk.commit_all();
                }
                Err(_) => break,
            }
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
struct SdlAudioPullCallback {
    puller: RtAudioPuller,
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
impl AudioCallback for SdlAudioPullCallback {
    type Channel = f32;

    fn callback(&mut self, out: &mut [f32]) {
        self.puller.pull_interleaved_f32(out);
    }
}

#[cfg(all(target_os = "linux", xb_has_pipewire))]
mod pipewire_ffi {
    use super::RtAudioPuller;
    use std::ffi::{CStr, c_char, c_void};

    #[repr(C)]
    struct XbPipeWireAudio {
        _private: [u8; 0],
    }

    type XbAudioPullFn =
        unsafe extern "C" fn(userdata: *mut c_void, out_samples: *mut f32, num_floats: usize);

    unsafe extern "C" {
        fn xb_pipewire_audio_start(
            sample_rate: u32,
            channels: u32,
            quantum_frames: u32,
            pull_fn: XbAudioPullFn,
            userdata: *mut c_void,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut XbPipeWireAudio;

        fn xb_pipewire_audio_stop(pw: *mut XbPipeWireAudio);
    }

    unsafe extern "C" fn pull_trampoline(
        userdata: *mut c_void,
        out_samples: *mut f32,
        num_floats: usize,
    ) {
        if userdata.is_null() || out_samples.is_null() || num_floats == 0 {
            return;
        }
        let puller = unsafe { &mut *(userdata as *mut RtAudioPuller) };
        let slice = unsafe { std::slice::from_raw_parts_mut(out_samples, num_floats) };
        puller.pull_interleaved_f32(slice);
    }

    pub struct PipeWireOutput {
        raw: *mut XbPipeWireAudio,
        puller_ptr: *mut RtAudioPuller,
    }

    impl PipeWireOutput {
        pub fn start(
            sample_rate: u32,
            channels: u32,
            quantum_frames: u32,
            puller: RtAudioPuller,
        ) -> std::result::Result<Self, (RtAudioPuller, anyhow::Error)> {
            let puller_ptr = Box::into_raw(Box::new(puller));
            let mut err_buf = [0 as c_char; 256];
            let raw = unsafe {
                xb_pipewire_audio_start(
                    sample_rate,
                    channels,
                    quantum_frames,
                    pull_trampoline,
                    puller_ptr as *mut c_void,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                let recovered = unsafe { *Box::from_raw(puller_ptr) };
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err((recovered, anyhow::anyhow!("PipeWire audio start failed: {msg}")));
            }
            Ok(Self { raw, puller_ptr })
        }
    }

    impl Drop for PipeWireOutput {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { xb_pipewire_audio_stop(self.raw) };
                self.raw = std::ptr::null_mut();
            }
            if !self.puller_ptr.is_null() {
                unsafe { drop(Box::from_raw(self.puller_ptr)) };
                self.puller_ptr = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod coreaudio_ffi {
    use super::RtAudioPuller;
    use std::ffi::{CStr, c_char, c_void};

    #[repr(C)]
    struct XbCoreAudio {
        _private: [u8; 0],
    }

    type XbCoreAudioPullFn =
        unsafe extern "C" fn(userdata: *mut c_void, out_samples: *mut f32, num_floats: usize);

    unsafe extern "C" {
        fn xb_coreaudio_start(
            sample_rate: u32,
            channels: u32,
            preferred_frames: u32,
            pull_fn: XbCoreAudioPullFn,
            userdata: *mut c_void,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut XbCoreAudio;

        fn xb_coreaudio_stop(ca: *mut XbCoreAudio);
    }

    unsafe extern "C" fn pull_trampoline(
        userdata: *mut c_void,
        out_samples: *mut f32,
        num_floats: usize,
    ) {
        if userdata.is_null() || out_samples.is_null() || num_floats == 0 {
            return;
        }
        let puller = unsafe { &mut *(userdata as *mut RtAudioPuller) };
        let slice = unsafe { std::slice::from_raw_parts_mut(out_samples, num_floats) };
        puller.pull_interleaved_f32(slice);
    }

    pub struct CoreAudioOutput {
        raw: *mut XbCoreAudio,
        puller_ptr: *mut RtAudioPuller,
    }

    impl CoreAudioOutput {
        pub fn start(
            sample_rate: u32,
            channels: u32,
            preferred_frames: u32,
            puller: RtAudioPuller,
        ) -> std::result::Result<Self, (RtAudioPuller, anyhow::Error)> {
            let puller_ptr = Box::into_raw(Box::new(puller));
            let mut err_buf = [0 as c_char; 256];
            let raw = unsafe {
                xb_coreaudio_start(
                    sample_rate,
                    channels,
                    preferred_frames,
                    pull_trampoline,
                    puller_ptr as *mut c_void,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                let recovered = unsafe { *Box::from_raw(puller_ptr) };
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err((recovered, anyhow::anyhow!("CoreAudio AudioUnit start failed: {msg}")));
            }
            Ok(Self { raw, puller_ptr })
        }
    }

    impl Drop for CoreAudioOutput {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { xb_coreaudio_stop(self.raw) };
                self.raw = std::ptr::null_mut();
            }
            if !self.puller_ptr.is_null() {
                unsafe { drop(Box::from_raw(self.puller_ptr)) };
                self.puller_ptr = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(target_os = "android")]
mod aaudio_ffi {
    use super::RtAudioPuller;
    use std::ffi::{CStr, c_char, c_void};

    #[repr(C)]
    struct XbAAudio {
        _private: [u8; 0],
    }

    type XbAAudioPullFn =
        unsafe extern "C" fn(userdata: *mut c_void, out_samples: *mut f32, num_floats: usize);

    unsafe extern "C" {
        fn xb_aaudio_start(
            sample_rate: u32,
            channels: u32,
            pull_fn: XbAAudioPullFn,
            userdata: *mut c_void,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut XbAAudio;

        fn xb_aaudio_stop(aa: *mut XbAAudio);
    }

    unsafe extern "C" fn pull_trampoline(
        userdata: *mut c_void,
        out_samples: *mut f32,
        num_floats: usize,
    ) {
        if userdata.is_null() || out_samples.is_null() || num_floats == 0 {
            return;
        }
        let puller = unsafe { &mut *(userdata as *mut RtAudioPuller) };
        let slice = unsafe { std::slice::from_raw_parts_mut(out_samples, num_floats) };
        puller.pull_interleaved_f32(slice);
    }

    pub struct AAudioOutput {
        raw: *mut XbAAudio,
        puller_ptr: *mut RtAudioPuller,
    }

    impl AAudioOutput {
        pub fn start(
            sample_rate: u32,
            channels: u32,
            puller: RtAudioPuller,
        ) -> std::result::Result<Self, (RtAudioPuller, anyhow::Error)> {
            let puller_ptr = Box::into_raw(Box::new(puller));
            let mut err_buf = [0 as c_char; 256];
            let raw = unsafe {
                xb_aaudio_start(
                    sample_rate,
                    channels,
                    pull_trampoline,
                    puller_ptr as *mut c_void,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                let recovered = unsafe { *Box::from_raw(puller_ptr) };
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err((recovered, anyhow::anyhow!("AAudio start failed: {msg}")));
            }
            Ok(Self { raw, puller_ptr })
        }
    }

    impl Drop for AAudioOutput {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { xb_aaudio_stop(self.raw) };
                self.raw = std::ptr::null_mut();
            }
            if !self.puller_ptr.is_null() {
                unsafe { drop(Box::from_raw(self.puller_ptr)) };
                self.puller_ptr = std::ptr::null_mut();
            }
        }
    }
}

#[allow(dead_code)]
enum AudioOutputBackend {
    #[cfg(all(target_os = "linux", xb_has_pipewire))]
    PipeWire(pipewire_ffi::PipeWireOutput),
    #[cfg(target_os = "macos")]
    CoreAudio(coreaudio_ffi::CoreAudioOutput),
    #[cfg(target_os = "android")]
    AAudio(aaudio_ffi::AAudioOutput),
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    Sdl2(AudioDevice<SdlAudioPullCallback>),
}

/// Complete low-latency audio engine: `libopus` decode thread → lock-free SPSC ring → RT playback.
pub struct AudioEngine {
    tx: Option<SyncSender<OpusAudioPacket>>,
    ui_producer: Mutex<rtrb::Producer<f32>>,
    stop_flag: Arc<AtomicBool>,
    decode_thread: Option<JoinHandle<()>>,
    _output: AudioOutputBackend,
    counters: Arc<AudioCounters>,
    backend_name: &'static str,
}

impl AudioEngine {
    /// Starts the decoupled Opus decoder thread and opens the lowest-latency OS audio backend.
    ///
    /// `audio_gain` scales decoded 48 kHz stereo PCM (clamped to `0.0..=3.0`) through a
    /// C1-continuous soft-knee limiter so Xbox's quiet broadcast mix sounds full on speakers
    /// without harsh digital clipping on loud explosions.
    #[cfg(target_os = "macos")]
    pub fn start(audio_gain: f32) -> Result<Self> {
        Self::start_with_opener(audio_gain, |puller| {
            // Pure Apple CoreAudio AudioUnit HALOutput at 128 frames (2.67 ms @ 48 kHz), zero SDL2
            coreaudio_ffi::CoreAudioOutput::start(
                OPUS_SAMPLE_RATE,
                OPUS_CHANNELS as u32,
                128,
                puller,
            )
            .map(|ca| (AudioOutputBackend::CoreAudio(ca), "CoreAudio RT (2.7ms)"))
            .map_err(|(_, e)| e)
        })
    }

    /// Starts the decoupled Opus decoder thread and opens native Android NDK AAudio RT output.
    #[cfg(target_os = "android")]
    pub fn start(audio_gain: f32) -> Result<Self> {
        Self::start_with_opener(audio_gain, |puller| {
            aaudio_ffi::AAudioOutput::start(OPUS_SAMPLE_RATE, OPUS_CHANNELS as u32, puller)
                .map(|aa| (AudioOutputBackend::AAudio(aa), "AAudio RT (Low-Latency)"))
                .map_err(|(_, e)| e)
        })
    }

    /// Starts the decoupled Opus decoder thread and opens the lowest-latency OS audio backend.
    /// On Linux with PipeWire, `sdl.audio()` is initialized LAZILY only if native PipeWire fails
    /// (avoids spawning an unused 2nd PipeWire client + `SDLPwHotplug` thread).
    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    pub fn start(
        sdl: &sdl2::Sdl,
        sdl_audio_slot: &mut Option<sdl2::AudioSubsystem>,
        audio_gain: f32,
    ) -> Result<Self> {
        Self::start_with_opener(audio_gain, |puller| {
            Self::open_output(sdl, sdl_audio_slot, puller)
        })
    }

    fn start_with_opener<F>(audio_gain: f32, open_fn: F) -> Result<Self>
    where
        F: FnOnce(RtAudioPuller) -> Result<(AudioOutputBackend, &'static str)>,
    {
        let gain = audio_gain.clamp(0.0, 3.0);
        let (mut producer, consumer) = RingBuffer::<f32>::new(RING_CAPACITY_FLOATS);
        let (ui_producer, ui_consumer) = RingBuffer::<f32>::new(UI_SFX_RING_FLOATS);
        let counters = Arc::new(AudioCounters::default());
        let puller = RtAudioPuller {
            consumer,
            ui_consumer,
            counters: Arc::clone(&counters),
            primed: false,
            callbacks_since_first_prime: 0,
            sustained_excess_callbacks: 0,
        };

        let (output, backend_name) = open_fn(puller)?;

        let (tx, rx) = mpsc::sync_channel::<OpusAudioPacket>(24);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let dec_counters = Arc::clone(&counters);

        let decode_thread = thread::Builder::new()
            .name("xstream-audio-dec".into())
            .spawn(move || {
                let mut decoder = match OpusDecoder::new(OPUS_SAMPLE_RATE, OPUS_CHANNELS) {
                    Ok(d) => d,
                    Err(e) => {
                        warn!("Failed to initialize libopus decoder: {e}");
                        return;
                    }
                };
                let mut pcm_buf = vec![0.0f32; OPUS_MAX_FRAME_SAMPLES_PER_CH * OPUS_CHANNELS];
                let mut last_seq: Option<u16> = None;
                let mut last_frame_samples_per_ch = OPUS_DEFAULT_FRAME_SAMPLES_PER_CH;

                while let Ok(pkt) = rx.recv() {
                    if stop_clone.load(Ordering::Relaxed) {
                        break;
                    }

                    // Drop duplicate or late/reordered packets behind `last_seq` so a single Wi-Fi
                    // reorder never rewinds `last_seq` and double-decodes +40ms of stale PCM!
                    // Otherwise conceal up to 2 lost consecutive Opus frames via LBRR FEC / PLC.
                    if let Some(prev) = last_seq {
                        match classify_opus_seq_gap(prev, pkt.seq) {
                            OpusSeqAction::DropLateOrDup => {
                                continue;
                            }
                            OpusSeqAction::ConcealMissing(missing) => {
                                for idx in 0..missing {
                                    let is_last_missing = idx + 1 == missing;
                                    let recovered = if is_last_missing && !pkt.payload.is_empty() {
                                        decoder
                                            .decode_fec_float(
                                                &pkt.payload,
                                                last_frame_samples_per_ch,
                                                &mut pcm_buf,
                                            )
                                            .or_else(|_| {
                                                decoder.decode_plc_float(
                                                    last_frame_samples_per_ch,
                                                    &mut pcm_buf,
                                                )
                                            })
                                    } else {
                                        decoder.decode_plc_float(
                                            last_frame_samples_per_ch,
                                            &mut pcm_buf,
                                        )
                                    };
                                    if let Ok(n) = recovered {
                                        apply_audio_gain_and_limiter(&mut pcm_buf[..n], gain);
                                        push_ring_samples(&mut producer, &pcm_buf[..n]);
                                        dec_counters.plc_frames.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            OpusSeqAction::InOrder | OpusSeqAction::ResetJump => {}
                        }
                    }
                    last_seq = Some(pkt.seq);

                    match decoder.decode_float(&pkt.payload, &mut pcm_buf) {
                        Ok(n) if n > 0 => {
                            last_frame_samples_per_ch = (n / OPUS_CHANNELS)
                                .clamp(120, OPUS_MAX_FRAME_SAMPLES_PER_CH);
                            apply_audio_gain_and_limiter(&mut pcm_buf[..n], gain);
                            push_ring_samples(&mut producer, &pcm_buf[..n]);
                            dec_counters.packets_decoded.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(_) => {}
                        Err(e) => {
                            debug!("Opus decode packet error (seq={}): {e}", pkt.seq);
                        }
                    }
                }
            })?;

        Ok(Self {
            tx: Some(tx),
            ui_producer: Mutex::new(ui_producer),
            stop_flag,
            decode_thread: Some(decode_thread),
            _output: output,
            counters,
            backend_name,
        })
    }

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    fn open_output(
        sdl: &sdl2::Sdl,
        sdl_audio_slot: &mut Option<sdl2::AudioSubsystem>,
        puller: RtAudioPuller,
    ) -> Result<(AudioOutputBackend, &'static str)> {
        #[cfg(all(target_os = "linux", xb_has_pipewire))]
        {
            match pipewire_ffi::PipeWireOutput::start(
                OPUS_SAMPLE_RATE,
                OPUS_CHANNELS as u32,
                AUDIO_QUANTUM_FRAMES,
                puller,
            ) {
                Ok(pw) => {
                    return Ok((AudioOutputBackend::PipeWire(pw), "PipeWire RT (5.3ms)"));
                }
                Err((recovered_puller, e)) => {
                    warn!("Native PipeWire audio unavailable ({e}); falling back to SDL2 audio");
                    let subsys = if let Some(existing) = sdl_audio_slot.as_ref() {
                        existing
                    } else {
                        let created = sdl
                            .audio()
                            .map_err(|se| anyhow!("SDL2 audio subsystem init failed: {se}"))?;
                        sdl_audio_slot.insert(created)
                    };
                    return Self::open_sdl_output(subsys, recovered_puller);
                }
            }
        }

        #[cfg(not(all(target_os = "linux", xb_has_pipewire)))]
        {
            let subsys = if let Some(existing) = sdl_audio_slot.as_ref() {
                existing
            } else {
                let created = sdl
                    .audio()
                    .map_err(|se| anyhow!("SDL2 audio subsystem init failed: {se}"))?;
                sdl_audio_slot.insert(created)
            };
            Self::open_sdl_output(subsys, puller)
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    #[cfg_attr(all(target_os = "linux", xb_has_pipewire), allow(dead_code))]
    fn open_sdl_output(
        sdl_audio: &sdl2::AudioSubsystem,
        puller: RtAudioPuller,
    ) -> Result<(AudioOutputBackend, &'static str)> {
        let desired = AudioSpecDesired {
            freq: Some(OPUS_SAMPLE_RATE as i32),
            channels: Some(OPUS_CHANNELS as u8),
            samples: Some(AUDIO_QUANTUM_FRAMES as u16),
        };
        let device = sdl_audio
            .open_playback(None, &desired, |_spec| SdlAudioPullCallback { puller })
            .map_err(|e| anyhow!("SDL2 open_playback failed: {e}"))?;
        device.resume();

        Ok((AudioOutputBackend::Sdl2(device), "SDL2 Audio (5.3ms)"))
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Plays a crisp Xbox Series X / `xbox.com/play`-style UI navigation or action sound
    /// immediately (<3ms) through the active real-time audio backend.
    pub fn play_ui_sound(&self, sound: UiSound) {
        let Ok(mut prod) = self.ui_producer.lock() else {
            return;
        };
        // During rapid held D-Pad scrolling, avoid queuing a long backlog of Move blips
        let queued = UI_SFX_RING_FLOATS.saturating_sub(prod.slots());
        if sound == UiSound::Move && queued > ms_to_stereo_floats(65) {
            return;
        }
        let samples = cached_ui_sound(sound);
        push_ring_samples(&mut prod, samples);
    }

    /// Returns a non-blocking sender for the `str0m` network thread.
    pub fn packet_sender(&self) -> Option<SyncSender<OpusAudioPacket>> {
        self.tx.clone()
    }

    /// Updates the RT audio jitter cushion lock-free from live ICE/RTT telemetry.
    /// Direct-LAN stays locked to `38/85/42 ms`; WAN/5G automatically expands to prevent underrun/trim oscillation.
    pub fn update_network_profile(
        &self,
        is_direct_lan: bool,
        is_relay: bool,
        rtt_ms: Option<f64>,
        jitter_ms: f64,
    ) {
        let (prime_ms, max_ms, trim_ms) =
            compute_audio_buffer_ms(is_direct_lan, is_relay, rtt_ms, jitter_ms);
        let cap_guard = (RING_CAPACITY_FLOATS - 2048) & !1usize;
        let prime = ms_to_stereo_floats(prime_ms).min(cap_guard);
        let max_q = ms_to_stereo_floats(max_ms).min(cap_guard);
        let trim = ms_to_stereo_floats(trim_ms).min(max_q);
        self.counters.prime_floats.store(prime, Ordering::Relaxed);
        self.counters.max_queued_floats.store(max_q, Ordering::Relaxed);
        self.counters.target_trim_floats.store(trim, Ordering::Relaxed);
    }

    pub fn telemetry(&self) -> AudioTelemetrySnapshot {
        AudioTelemetrySnapshot {
            packets_decoded: self.counters.packets_decoded.load(Ordering::Relaxed),
            plc_frames: self.counters.plc_frames.load(Ordering::Relaxed),
            underruns: self.counters.underruns.load(Ordering::Relaxed),
            drift_trims: self.counters.drift_trims.load(Ordering::Relaxed),
            queued_ms: stereo_floats_to_ms(self.counters.last_queued_floats.load(Ordering::Relaxed)),
            prime_ms: stereo_floats_to_ms(self.counters.prime_floats.load(Ordering::Relaxed))
                .round() as usize,
            max_queued_ms: stereo_floats_to_ms(
                self.counters.max_queued_floats.load(Ordering::Relaxed),
            )
            .round() as usize,
            target_trim_ms: stereo_floats_to_ms(
                self.counters.target_trim_floats.load(Ordering::Relaxed),
            )
            .round() as usize,
        }
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.tx.take();
        if let Some(handle) = self.decode_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Applies linear volume gain with a C1-continuous soft-knee limiter above `0.80` (`-1.9 dBFS`)
/// asymptoting smoothly to `0.99`, preventing digital clipping while keeping normal dialogue/music
/// 100% transparent.
pub fn apply_audio_gain_and_limiter(samples: &mut [f32], gain: f32) {
    if (gain - 1.0).abs() < 1e-4 {
        return;
    }
    const KNEE: f32 = 0.80;
    const HEADROOM: f32 = 0.19;
    for s in samples.iter_mut() {
        let scaled = *s * gain;
        let abs = scaled.abs();
        if abs <= KNEE {
            *s = scaled;
        } else {
            let excess = (abs - KNEE) / HEADROOM;
            *s = (KNEE + HEADROOM * excess.tanh()).copysign(scaled);
        }
    }
}

fn push_ring_samples(producer: &mut rtrb::Producer<f32>, samples: &[f32]) {
    let avail = producer.slots();
    if avail == 0 {
        return;
    }
    let to_write = samples.len().min(avail) & !1usize; // keep stereo pairs intact
    if to_write == 0 {
        return;
    }
    if let Ok(mut chunk) = producer.write_chunk(to_write) {
        let (a, b) = chunk.as_mut_slices();
        a.copy_from_slice(&samples[..a.len()]);
        if !b.is_empty() {
            b.copy_from_slice(&samples[a.len()..a.len() + b.len()]);
        }
        chunk.commit_all();
    }
}

/// Synthesizes tasteful, zero-click Xbox Series X / `xbox.com/play`-inspired UI sound effects
/// at 48 kHz interleaved stereo f32.
pub fn synthesize_ui_sound(sound: UiSound) -> Vec<f32> {
    use std::f32::consts::TAU;
    let sr = OPUS_SAMPLE_RATE as f32;
    let dur_ms: usize = match sound {
        UiSound::Move => 38,
        UiSound::Tab => 68,
        UiSound::Confirm => 165,
        UiSound::Back => 72,
        UiSound::Blocked => 105,
    };
    let frames = ((OPUS_SAMPLE_RATE as usize) * dur_ms) / 1000;
    let mut out = Vec::with_capacity(frames * OPUS_CHANNELS);

    let mut phase1 = 0.0f32;
    let mut phase2 = 0.0f32;
    let mut phase3 = 0.0f32;

    for i in 0..frames {
        let t = i as f32 / sr;
        let frac = i as f32 / frames.max(1) as f32;
        // Smooth cosine fade-out over the final 4 ms so there is never an end click
        let tail_fade = if frac > 0.88 {
            let u = (1.0 - frac) / 0.12;
            0.5 - 0.5 * (u * std::f32::consts::PI).cos()
        } else {
            1.0
        };

        let sample = match sound {
            UiSound::Move => {
                // Iconic Xbox woody-glassy micro-blip: smooth pitch glide 540->350 Hz + soft 2nd harmonic
                let attack = (t / 0.0018).min(1.0);
                let env = (0.5 - 0.5 * (attack * std::f32::consts::PI).cos()) * (-t / 0.0095).exp();
                let glide = (-t / 0.014).exp();
                let f1 = 350.0 + 190.0 * glide;
                let f2 = f1 * 2.0;
                let f3 = f1 * 0.5;
                phase1 += TAU * f1 / sr;
                phase2 += TAU * f2 / sr;
                phase3 += TAU * f3 / sr;
                let s = phase1.sin() * 0.68 + phase2.sin() * 0.20 * glide + phase3.sin() * 0.18;
                s * env * 0.17
            }
            UiSound::Tab => {
                // Crisp airy upward Xbox bumper chime (B4 -> E5)
                let attack = (t / 0.0025).min(1.0);
                let env = (0.5 - 0.5 * (attack * std::f32::consts::PI).cos()) * (-t / 0.020).exp();
                let rise = 1.0 - (-t / 0.018).exp();
                let f1 = 493.88 + (659.25 - 493.88) * rise;
                let f2 = f1 * 1.5;
                phase1 += TAU * f1 / sr;
                phase2 += TAU * f2 / sr;
                let s = phase1.sin() * 0.78 + phase2.sin() * 0.22;
                s * env * 0.17
            }
            UiSound::Confirm => {
                // Signature Xbox warm crystalline two-note chime (E5 -> B5)
                let a1 = (t / 0.003).min(1.0);
                let e1 = (0.5 - 0.5 * (a1 * std::f32::consts::PI).cos()) * (-t / 0.048).exp();
                phase1 += TAU * 659.25 / sr;
                phase3 += TAU * 1318.51 / sr;
                let note1 = (phase1.sin() * 0.84 + phase3.sin() * 0.16) * e1;

                let t2 = (t - 0.030).max(0.0);
                let note2 = if t >= 0.030 {
                    let a2 = (t2 / 0.003).min(1.0);
                    let e2 = (0.5 - 0.5 * (a2 * std::f32::consts::PI).cos()) * (-t2 / 0.052).exp();
                    phase2 += TAU * 987.77 / sr;
                    phase2.sin() * e2 * 0.85
                } else {
                    0.0
                };
                (note1 * 0.60 + note2 * 0.65) * 0.20
            }
            UiSound::Back => {
                // Classic Xbox soft descending velvet blip (A4 -> Eb4)
                let attack = (t / 0.0025).min(1.0);
                let env = (0.5 - 0.5 * (attack * std::f32::consts::PI).cos()) * (-t / 0.022).exp();
                let drop = 1.0 - (-t / 0.020).exp();
                let f1 = 440.0 - (440.0 - 311.13) * drop;
                let f2 = f1 * 0.5;
                phase1 += TAU * f1 / sr;
                phase2 += TAU * f2 / sr;
                let s = phase1.sin() * 0.78 + phase2.sin() * 0.22;
                s * env * 0.17
            }
            UiSound::Blocked => {
                // Gentle muted low double-knock
                let p1 = {
                    let a = (t / 0.002).min(1.0);
                    let e = (0.5 - 0.5 * (a * std::f32::consts::PI).cos()) * (-t / 0.013).exp();
                    phase1 += TAU * 195.0 / sr;
                    phase1.sin() * e
                };
                let p2 = if t >= 0.044 {
                    let t2 = t - 0.044;
                    let a = (t2 / 0.002).min(1.0);
                    let e = (0.5 - 0.5 * (a * std::f32::consts::PI).cos()) * (-t2 / 0.015).exp();
                    phase2 += TAU * 155.0 / sr;
                    phase2.sin() * e
                } else {
                    0.0
                };
                (p1 * 0.7 + p2 * 0.85) * 0.18
            }
        };

        let s = (sample * tail_fade).clamp(-0.5, 0.5);
        out.push(s);
        out.push(s);
    }
    out
}

fn cached_ui_sound(sound: UiSound) -> &'static [f32] {
    static CACHE: std::sync::OnceLock<[Vec<f32>; 5]> = std::sync::OnceLock::new();
    let table = CACHE.get_or_init(|| {
        [
            synthesize_ui_sound(UiSound::Move),
            synthesize_ui_sound(UiSound::Tab),
            synthesize_ui_sound(UiSound::Confirm),
            synthesize_ui_sound(UiSound::Back),
            synthesize_ui_sound(UiSound::Blocked),
        ]
    });
    let idx = match sound {
        UiSound::Move => 0,
        UiSound::Tab => 1,
        UiSound::Confirm => 2,
        UiSound::Back => 3,
        UiSound::Blocked => 4,
    };
    &table[idx]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpusSeqAction {
    InOrder,
    DropLateOrDup,
    ConcealMissing(usize),
    ResetJump,
}

fn classify_opus_seq_gap(prev: u16, curr: u16) -> OpusSeqAction {
    let gap = curr.wrapping_sub(prev);
    if gap == 0 || gap >= 32_768 {
        OpusSeqAction::DropLateOrDup
    } else if gap == 1 {
        OpusSeqAction::InOrder
    } else if gap <= 4 {
        OpusSeqAction::ConcealMissing(usize::from(gap - 1).min(2))
    } else {
        OpusSeqAction::ResetJump
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_seq_classifier_drops_late_and_duplicate_packets_across_wrap() {
        assert_eq!(classify_opus_seq_gap(100, 101), OpusSeqAction::InOrder);
        assert_eq!(classify_opus_seq_gap(0xFFFF, 0x0000), OpusSeqAction::InOrder);
        assert_eq!(classify_opus_seq_gap(100, 100), OpusSeqAction::DropLateOrDup);
        assert_eq!(classify_opus_seq_gap(101, 100), OpusSeqAction::DropLateOrDup);
        assert_eq!(classify_opus_seq_gap(0x0000, 0xFFFF), OpusSeqAction::DropLateOrDup);
        assert_eq!(
            classify_opus_seq_gap(100, 102),
            OpusSeqAction::ConcealMissing(1)
        );
        assert_eq!(
            classify_opus_seq_gap(0xFFFF, 0x0002),
            OpusSeqAction::ConcealMissing(2)
        );
        assert_eq!(classify_opus_seq_gap(100, 110), OpusSeqAction::ResetJump);
    }

    #[test]
    fn drift_trim_crossfades_smoothly_without_step_discontinuity() {
        let (mut prod, cons) = RingBuffer::<f32>::new(RING_CAPACITY_FLOATS);
        let (_ui_prod, ui_cons) = RingBuffer::<f32>::new(UI_SFX_RING_FLOATS);
        let counters = Arc::new(AudioCounters::default());
        let mut puller = RtAudioPuller {
            consumer: cons,
            ui_consumer: ui_cons,
            counters: Arc::clone(&counters),
            primed: true,
            callbacks_since_first_prime: WARMUP_CALLBACKS + 1,
            sustained_excess_callbacks: 0,
        };

        // First 60 ms at -0.5, next 60 ms at +0.5 -> triggers drift trim (> 85 ms)
        let half = (OPUS_SAMPLE_RATE as usize * OPUS_CHANNELS * 60) / 1000;
        let mut samples = vec![-0.5f32; half];
        samples.extend(std::iter::repeat_n(0.5f32, half));
        push_ring_samples(&mut prod, &samples);

        let mut out = vec![0.0f32; AUDIO_QUANTUM_FRAMES as usize * OPUS_CHANNELS];
        puller.pull_interleaved_f32(&mut out);
        assert_eq!(counters.drift_trims.load(Ordering::Relaxed), 1);
        // First sample must start near -0.5 and smoothly ramp up toward +0.5 (no hard -0.5 -> +0.5 jump!)
        assert!(out[0] < -0.4, "expected smooth start from old audio, got {}", out[0]);
        assert!((out[64] - 0.5).abs() < 1e-5, "expected steady new audio after crossfade");
    }

    #[test]
    fn rt_puller_streams_and_trims_excess_latency() {
        let (mut prod, cons) = RingBuffer::<f32>::new(RING_CAPACITY_FLOATS);
        let (_ui_prod, ui_cons) = RingBuffer::<f32>::new(UI_SFX_RING_FLOATS);
        let counters = Arc::new(AudioCounters::default());
        let mut puller = RtAudioPuller {
            consumer: cons,
            ui_consumer: ui_cons,
            counters: Arc::clone(&counters),
            primed: false,
            callbacks_since_first_prime: WARMUP_CALLBACKS + 1,
            sustained_excess_callbacks: 0,
        };

        // Push 120ms of non-zero stereo audio (> MAX_QUEUED_FLOATS = 95ms)
        let samples = vec![0.25f32; (OPUS_SAMPLE_RATE as usize * OPUS_CHANNELS * 120) / 1000];
        push_ring_samples(&mut prod, &samples);

        let mut out = vec![0.0f32; AUDIO_QUANTUM_FRAMES as usize * OPUS_CHANNELS];
        puller.pull_interleaved_f32(&mut out);

        assert!(out.iter().all(|&s| (s - 0.25).abs() < 1e-6));
        assert_eq!(counters.drift_trims.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn sustained_excess_trims_tightly_after_1500ms_above_44ms_and_ignores_42ms() {
        let (mut prod, cons) = RingBuffer::<f32>::new(RING_CAPACITY_FLOATS);
        let (_ui_prod, ui_cons) = RingBuffer::<f32>::new(UI_SFX_RING_FLOATS);
        let counters = Arc::new(AudioCounters::default());
        let mut puller = RtAudioPuller {
            consumer: cons,
            ui_consumer: ui_cons,
            counters: Arc::clone(&counters),
            primed: true,
            callbacks_since_first_prime: WARMUP_CALLBACKS + 1,
            sustained_excess_callbacks: 0,
        };

        let quantum = AUDIO_QUANTUM_FRAMES as usize * OPUS_CHANNELS;
        let feed = vec![0.2f32; quantum];
        let mut out = vec![0.0f32; quantum];

        // Hold queue steady at 42 ms (< 44 ms sustained threshold) -> 0 trims even after 400 callbacks
        let seed_42 = vec![0.2f32; ms_to_stereo_floats(42)];
        push_ring_samples(&mut prod, &seed_42);
        for _ in 0..400 {
            puller.pull_interleaved_f32(&mut out);
            push_ring_samples(&mut prod, &feed);
        }
        assert_eq!(counters.drift_trims.load(Ordering::Relaxed), 0);

        // Bump queue to 52 ms (> 44 ms sustained threshold, < 72 ms max) -> must trim after 280 callbacks
        let bump = vec![0.2f32; ms_to_stereo_floats(10)];
        push_ring_samples(&mut prod, &bump);
        for _ in 0..SUSTAINED_EXCESS_CALLBACKS {
            puller.pull_interleaved_f32(&mut out);
            push_ring_samples(&mut prod, &feed);
        }
        assert_eq!(counters.drift_trims.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn ui_sounds_synthesize_clean_click_free_stereo_and_mix_at_zero_latency() {
        let (_prod, cons) = RingBuffer::<f32>::new(RING_CAPACITY_FLOATS);
        let (mut ui_prod, ui_cons) = RingBuffer::<f32>::new(UI_SFX_RING_FLOATS);
        let counters = Arc::new(AudioCounters::default());
        let mut puller = RtAudioPuller {
            consumer: cons,
            ui_consumer: ui_cons,
            counters,
            primed: false,
            callbacks_since_first_prime: 0,
            sustained_excess_callbacks: 0,
        };

        for sound in [
            UiSound::Move,
            UiSound::Tab,
            UiSound::Confirm,
            UiSound::Back,
            UiSound::Blocked,
        ] {
            let pcm = synthesize_ui_sound(sound);
            assert!(pcm.len() >= 1000 && pcm.len() % 2 == 0);
            assert!(pcm[0].abs() < 1e-4, "click at start of {sound:?}");
            assert!(pcm[pcm.len() - 1].abs() < 1e-2, "click at end of {sound:?}");
            assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 0.5));
        }

        let move_pcm = synthesize_ui_sound(UiSound::Move);
        push_ring_samples(&mut ui_prod, &move_pcm);
        let mut out = vec![0.0f32; AUDIO_QUANTUM_FRAMES as usize * OPUS_CHANNELS];
        puller.pull_interleaved_f32(&mut out);
        // Must play immediately even when Opus stream is idle/unprimed!
        assert!(out.iter().any(|&s| s.abs() > 0.01));
    }

    #[test]
    fn adaptive_audio_buffer_keeps_lan_tight_and_widens_for_wan_5g() {
        // Direct LAN must stay strictly at tight 36/72/36ms
        assert_eq!(
            compute_audio_buffer_ms(true, false, Some(2.5), 0.9),
            (36, 72, 36)
        );
        // Fiber-to-fiber Direct P2P WAN (5.7ms RTT, 2.0ms jitter -> tight lip-sync, max <= 102ms)
        let (p_fiber, m_fiber, t_fiber) = compute_audio_buffer_ms(false, false, Some(5.7), 2.0);
        assert!((42..=56).contains(&p_fiber), "got prime={p_fiber}");
        assert!((88..=102).contains(&m_fiber), "got max={m_fiber}");
        assert!(t_fiber > p_fiber && t_fiber < m_fiber);
        // Remote 5 GHz Wi-Fi (18ms RTT, low jitter)
        let (p_wifi, m_wifi, t_wifi) = compute_audio_buffer_ms(false, false, Some(18.0), 1.5);
        assert!((50..=60).contains(&p_wifi), "got prime={p_wifi}");
        assert!(m_wifi >= 130 && t_wifi > p_wifi);
        // 5G cellular hotspot (40ms RTT, 5.8ms jitter)
        let (p_5g, m_5g, t_5g) = compute_audio_buffer_ms(false, false, Some(39.8), 5.8);
        assert!((80..=100).contains(&p_5g), "got prime={p_5g}");
        assert!((180..=240).contains(&m_5g), "got max={m_5g}");
        assert!(t_5g > p_5g && t_5g < m_5g);
    }

    #[test]
    fn audio_gain_stays_linear_below_knee_and_soft_limits_peaks() {
        let mut samples = [0.0f32, 0.2, -0.3, 0.9, -1.0];
        apply_audio_gain_and_limiter(&mut samples, 1.75);
        assert_eq!(samples[0], 0.0);
        // Below 0.80 knee -> exact linear 1.75x boost
        assert!((samples[1] - 0.35).abs() < 1e-5);
        assert!((samples[2] + 0.525).abs() < 1e-5);
        // Loud peaks -> smoothly compressed below 0.99 (zero hard clipping!)
        assert!(samples[3] > 0.80 && samples[3] < 0.99);
        assert!(samples[4] < -0.80 && samples[4] > -0.99);
    }
}
