#ifndef XBOXSTREAM_AUDIO_PIPEWIRE_H
#define XBOXSTREAM_AUDIO_PIPEWIRE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbPipeWireAudio XbPipeWireAudio;

/*
 * Real-time callback invoked on PipeWire's RT thread to fill `out_samples`
 * (interleaved f32 stereo, `num_floats` total floats = frames * channels).
 * Must be completely lock-free and allocation-free.
 */
typedef void (*XbAudioPullFn)(void *userdata, float *out_samples, size_t num_floats);

XbPipeWireAudio *xb_pipewire_audio_start(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t quantum_frames,
    XbAudioPullFn pull_fn,
    void *userdata,
    char *err_buf,
    size_t err_buf_len
);

void xb_pipewire_audio_stop(XbPipeWireAudio *pw);

#ifdef __cplusplus
}
#endif

#endif /* XBOXSTREAM_AUDIO_PIPEWIRE_H */
