#ifndef XSTREAM_AUDIO_COREAUDIO_H
#define XSTREAM_AUDIO_COREAUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbCoreAudio XbCoreAudio;

typedef void (*XbCoreAudioPullFn)(void *userdata, float *out_samples, size_t num_floats);

/**
 * Starts a direct CoreAudio `AudioUnit` (`kAudioUnitSubType_DefaultOutput`) real-time render
 * callback pulling interleaved 48 kHz stereo `f32` PCM straight from Rust's lock-free ring buffer.
 * Returns NULL on error (writing a human-readable message to `err_buf`).
 */
XbCoreAudio *xb_coreaudio_start(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t preferred_frames,
    XbCoreAudioPullFn pull_fn,
    void *userdata,
    char *err_buf,
    size_t err_buf_len
);

/**
 * Stops the AudioUnit cleanly (synchronously draining any in-flight RT callback) and frees it.
 */
void xb_coreaudio_stop(XbCoreAudio *ca);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_AUDIO_COREAUDIO_H */
