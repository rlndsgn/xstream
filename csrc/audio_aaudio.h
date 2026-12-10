#ifndef XSTREAM_AUDIO_AAUDIO_H
#define XSTREAM_AUDIO_AAUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbAAudio XbAAudio;

typedef void (*XbAAudioPullFn)(void *userdata, float *out_samples, size_t num_floats);

/**
 * Starts a native Android NDK AAudio low-latency output stream (48 kHz stereo f32,
 * AAUDIO_PERFORMANCE_MODE_LOW_LATENCY + EXCLUSIVE with automatic SHARED fallback and
 * automatic stream recovery on headset/Bluetooth audio device disconnect).
 */
XbAAudio *xb_aaudio_start(
    uint32_t sample_rate,
    uint32_t channels,
    XbAAudioPullFn pull_fn,
    void *userdata,
    char *err_buf,
    size_t err_buf_len
);

/**
 * Stops and closes the AAudio stream cleanly, waiting for any in-flight callback to finish.
 */
void xb_aaudio_stop(XbAAudio *aa);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_AUDIO_AAUDIO_H */
