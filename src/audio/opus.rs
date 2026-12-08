use anyhow::{Result, bail};
use std::ffi::{CStr, c_char, c_int};
use std::ptr;

#[repr(C)]
struct OpusDecoderRaw {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn opus_decoder_create(fs: i32, channels: c_int, error: *mut c_int) -> *mut OpusDecoderRaw;
    fn opus_decode_float(
        st: *mut OpusDecoderRaw,
        data: *const u8,
        len: i32,
        pcm: *mut f32,
        frame_size: c_int,
        decode_fec: c_int,
    ) -> c_int;
    fn opus_decoder_destroy(st: *mut OpusDecoderRaw);
    fn opus_strerror(error: c_int) -> *const c_char;
}

pub const OPUS_SAMPLE_RATE: u32 = 48_000;
pub const OPUS_CHANNELS: usize = 2;
/// Maximum Opus frame duration (120 ms @ 48 kHz = 5760 samples/channel).
pub const OPUS_MAX_FRAME_SAMPLES_PER_CH: usize = 5760;
/// Standard Xbox xHome Opus packet size (20 ms @ 48 kHz = 960 samples/channel).
pub const OPUS_DEFAULT_FRAME_SAMPLES_PER_CH: usize = 960;

/// Thin, zero-overhead safe wrapper around system `libopus` (`48 kHz stereo f32`).
pub struct OpusDecoder {
    raw: *mut OpusDecoderRaw,
    channels: usize,
}

// SAFETY: `OpusDecoderRaw` is owned exclusively by one thread (`AudioDecodeThread`).
unsafe impl Send for OpusDecoder {}

impl OpusDecoder {
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self> {
        let mut err: c_int = 0;
        let raw = unsafe { opus_decoder_create(sample_rate as i32, channels as c_int, &mut err) };
        if raw.is_null() || err != 0 {
            let msg = opus_err_string(err);
            bail!("opus_decoder_create({sample_rate}Hz, {channels}ch) failed: {msg} ({err})");
        }
        Ok(Self { raw, channels })
    }

    /// Decodes one Opus RTP payload into interleaved `f32` samples.
    /// Returns the total number of `f32` values written (`samples_per_ch * channels`).
    pub fn decode_float(&mut self, payload: &[u8], out_pcm: &mut [f32]) -> Result<usize> {
        let max_per_ch = out_pcm.len() / self.channels;
        let ret = unsafe {
            opus_decode_float(
                self.raw,
                payload.as_ptr(),
                payload.len() as i32,
                out_pcm.as_mut_ptr(),
                max_per_ch as c_int,
                0,
            )
        };
        if ret < 0 {
            bail!("opus_decode_float failed: {} ({ret})", opus_err_string(ret));
        }
        Ok((ret as usize) * self.channels)
    }

    /// Recovers one lost Opus frame immediately preceding `next_payload` using Opus LBRR
    /// in-band Forward Error Correction (`decode_fec = 1`). Per libopus API, if `next_payload`
    /// carries no LBRR data, libopus seamlessly falls back to internal PLC.
    pub fn decode_fec_float(
        &mut self,
        next_payload: &[u8],
        samples_per_channel: usize,
        out_pcm: &mut [f32],
    ) -> Result<usize> {
        let needed = samples_per_channel * self.channels;
        if out_pcm.len() < needed {
            bail!("FEC output buffer too small ({} < {needed})", out_pcm.len());
        }
        let ret = unsafe {
            opus_decode_float(
                self.raw,
                next_payload.as_ptr(),
                next_payload.len() as i32,
                out_pcm.as_mut_ptr(),
                samples_per_channel as c_int,
                1,
            )
        };
        if ret < 0 {
            bail!(
                "opus_decode_float(FEC) failed: {} ({ret})",
                opus_err_string(ret)
            );
        }
        Ok((ret as usize) * self.channels)
    }

    /// Generates Packet Loss Concealment (PLC) audio for one missing Opus frame.
    /// Returns the total number of `f32` values written (`samples_per_ch * channels`).
    pub fn decode_plc_float(
        &mut self,
        samples_per_channel: usize,
        out_pcm: &mut [f32],
    ) -> Result<usize> {
        let needed = samples_per_channel * self.channels;
        if out_pcm.len() < needed {
            bail!("PLC output buffer too small ({} < {needed})", out_pcm.len());
        }
        let ret = unsafe {
            opus_decode_float(
                self.raw,
                ptr::null(),
                0,
                out_pcm.as_mut_ptr(),
                samples_per_channel as c_int,
                0,
            )
        };
        if ret < 0 {
            bail!(
                "opus_decode_float(PLC) failed: {} ({ret})",
                opus_err_string(ret)
            );
        }
        Ok((ret as usize) * self.channels)
    }
}

impl Drop for OpusDecoder {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { opus_decoder_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

fn opus_err_string(code: c_int) -> String {
    let ptr = unsafe { opus_strerror(code) };
    if ptr.is_null() {
        return format!("opus error {code}");
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_opus_decoder_and_generates_plc_frame() {
        let mut dec = OpusDecoder::new(OPUS_SAMPLE_RATE, OPUS_CHANNELS).unwrap();
        let mut pcm = vec![0.0f32; OPUS_DEFAULT_FRAME_SAMPLES_PER_CH * OPUS_CHANNELS];
        let written = dec
            .decode_plc_float(OPUS_DEFAULT_FRAME_SAMPLES_PER_CH, &mut pcm)
            .unwrap();
        assert_eq!(written, OPUS_DEFAULT_FRAME_SAMPLES_PER_CH * OPUS_CHANNELS);

        // Calling decode_fec_float with a minimal valid Opus TOC packet (1-byte SILK DTX frame)
        // must cleanly fall back to PLC and emit exactly OPUS_DEFAULT_FRAME_SAMPLES_PER_CH * 2 floats.
        let minimal_opus = [0x00u8];
        let fec_written = dec
            .decode_fec_float(&minimal_opus, OPUS_DEFAULT_FRAME_SAMPLES_PER_CH, &mut pcm)
            .unwrap();
        assert_eq!(fec_written, OPUS_DEFAULT_FRAME_SAMPLES_PER_CH * OPUS_CHANNELS);
    }
}
