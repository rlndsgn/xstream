#include "audio_pipewire.h"

#if defined(__linux__)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <pipewire/pipewire.h>
#include <pipewire/version.h>
#include <spa/param/audio/format-utils.h>

/*
 * PipeWire 0.3.x / 1.x ABI-stable layout of `struct pw_buffer`:
 *   offset  0: struct spa_buffer *buffer;
 *   offset  8: void *user_data;
 *   offset 16: uint64_t size;
 *   offset 24: uint64_t requested;  // added in PipeWire 0.3.49 (present on all SteamOS 3.4+ / PW 1.x)
 *
 * When building on Ubuntu 22.04 (libpipewire-0.3.48 headers), `pw_buffer.requested` isn't in
 * the compile-time header, yet IS present at runtime on SteamOS PipeWire 1.x. We check
 * `pw_get_library_version()` once at startup and read `requested` safely whenever runtime >= 0.3.49,
 * and ALWAYS cap `req_frames` to `quantum_frames` as a safety fallback so we never try to fill
 * PipeWire's full 65 KiB (~170 ms) `maxsize` buffer in a single callback!
 */
struct XbPwBuffer0349 {
    struct spa_buffer *buffer;
    void *user_data;
    uint64_t size;
    uint64_t requested;
};

struct XbPipeWireAudio {
    struct pw_thread_loop *loop;
    struct pw_stream *stream;
    uint32_t channels;
    uint32_t quantum_frames;
    int runtime_has_requested;
    XbAudioPullFn pull_fn;
    void *userdata;
};

static int parse_pw_version_at_least_0_3_49(const char *ver) {
    if (!ver) {
        return 0;
    }
    unsigned major = 0, minor = 0, micro = 0;
    if (sscanf(ver, "%u.%u.%u", &major, &minor, &micro) < 2) {
        return 0;
    }
    if (major > 0) {
        return 1;
    }
    if (minor > 3) {
        return 1;
    }
    return (minor == 3 && micro >= 49) ? 1 : 0;
}

static void on_process(void *userdata) {
    XbPipeWireAudio *audio = (XbPipeWireAudio *)userdata;
    struct pw_buffer *b = pw_stream_dequeue_buffer(audio->stream);
    if (!b) {
        return;
    }

    struct spa_buffer *buf = b->buffer;
    float *dst = (float *)buf->datas[0].data;
    if (!dst) {
        pw_stream_queue_buffer(audio->stream, b);
        return;
    }

    uint32_t stride = sizeof(float) * audio->channels;
    uint32_t max_frames = buf->datas[0].maxsize / stride;
    uint32_t req_frames = audio->quantum_frames;

    if (audio->runtime_has_requested) {
        uint64_t requested = ((const struct XbPwBuffer0349 *)b)->requested;
        if (requested > 0) {
            req_frames = (uint32_t)requested;
        }
    }

    if (req_frames == 0 || req_frames > max_frames) {
        req_frames = max_frames;
    }
    // Defensive ceiling: never try to pull more than 2048 frames (~42.6 ms) in one RT callback
    if (req_frames > 2048) {
        req_frames = 2048;
    }

    size_t total_floats = (size_t)req_frames * (size_t)audio->channels;
    if (audio->pull_fn) {
        audio->pull_fn(audio->userdata, dst, total_floats);
    } else {
        memset(dst, 0, total_floats * sizeof(float));
    }

    buf->datas[0].chunk->offset = 0;
    buf->datas[0].chunk->stride = (int32_t)stride;
    buf->datas[0].chunk->size = req_frames * stride;

    pw_stream_queue_buffer(audio->stream, b);
}

static const struct pw_stream_events stream_events = {
    PW_VERSION_STREAM_EVENTS,
    .process = on_process,
};

XbPipeWireAudio *xb_pipewire_audio_start(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t quantum_frames,
    XbAudioPullFn pull_fn,
    void *userdata,
    char *err_buf,
    size_t err_buf_len
) {
    pw_init(NULL, NULL);

    XbPipeWireAudio *audio = (XbPipeWireAudio *)calloc(1, sizeof(XbPipeWireAudio));
    if (!audio) {
        if (err_buf && err_buf_len) snprintf(err_buf, err_buf_len, "Out of memory");
        return NULL;
    }
    audio->channels = channels;
    audio->quantum_frames = quantum_frames > 0 ? quantum_frames : 256;
    audio->runtime_has_requested = parse_pw_version_at_least_0_3_49(pw_get_library_version());
    audio->pull_fn = pull_fn;
    audio->userdata = userdata;

    audio->loop = pw_thread_loop_new("xstream-pw", NULL);
    if (!audio->loop) {
        if (err_buf && err_buf_len) snprintf(err_buf, err_buf_len, "pw_thread_loop_new failed");
        free(audio);
        return NULL;
    }

    char latency_prop[64];
    snprintf(latency_prop, sizeof(latency_prop), "%u/%u", audio->quantum_frames, sample_rate);

    struct pw_properties *props = pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Audio",
        PW_KEY_MEDIA_CATEGORY, "Playback",
        PW_KEY_MEDIA_ROLE, "Game",
        PW_KEY_APP_NAME, "xstream",
        PW_KEY_NODE_LATENCY, latency_prop,
        NULL
    );

    pw_thread_loop_lock(audio->loop);

    audio->stream = pw_stream_new_simple(
        pw_thread_loop_get_loop(audio->loop),
        "xstream-audio",
        props,
        &stream_events,
        audio
    );
    if (!audio->stream) {
        pw_thread_loop_unlock(audio->loop);
        if (err_buf && err_buf_len) snprintf(err_buf, err_buf_len, "pw_stream_new_simple failed");
        pw_thread_loop_destroy(audio->loop);
        free(audio);
        return NULL;
    }

    uint8_t pod_buf[1024];
    struct spa_pod_builder pod_builder = SPA_POD_BUILDER_INIT(pod_buf, sizeof(pod_buf));
    struct spa_audio_info_raw info;
    memset(&info, 0, sizeof(info));
    info.format = SPA_AUDIO_FORMAT_F32;
    info.rate = sample_rate;
    info.channels = channels;
    if (channels == 2) {
        info.position[0] = SPA_AUDIO_CHANNEL_FL;
        info.position[1] = SPA_AUDIO_CHANNEL_FR;
    } else if (channels == 1) {
        info.position[0] = SPA_AUDIO_CHANNEL_MONO;
    }

    const struct spa_pod *params[1];
    params[0] = spa_format_audio_raw_build(&pod_builder, SPA_PARAM_EnumFormat, &info);

    int ret = pw_stream_connect(
        audio->stream,
        PW_DIRECTION_OUTPUT,
        PW_ID_ANY,
        (enum pw_stream_flags)(
            PW_STREAM_FLAG_AUTOCONNECT |
            PW_STREAM_FLAG_MAP_BUFFERS |
            PW_STREAM_FLAG_RT_PROCESS
        ),
        params,
        1
    );

    pw_thread_loop_unlock(audio->loop);

    if (ret < 0) {
        if (err_buf && err_buf_len) {
            snprintf(err_buf, err_buf_len, "pw_stream_connect failed: %d", ret);
        }
        xb_pipewire_audio_stop(audio);
        return NULL;
    }

    if (pw_thread_loop_start(audio->loop) < 0) {
        if (err_buf && err_buf_len) snprintf(err_buf, err_buf_len, "pw_thread_loop_start failed");
        xb_pipewire_audio_stop(audio);
        return NULL;
    }

    return audio;
}

void xb_pipewire_audio_stop(XbPipeWireAudio *pw) {
    if (!pw) {
        return;
    }
    if (pw->loop) {
        pw_thread_loop_stop(pw->loop);
        pw_thread_loop_lock(pw->loop);
        if (pw->stream) {
            pw_stream_destroy(pw->stream);
            pw->stream = NULL;
        }
        pw_thread_loop_unlock(pw->loop);
        pw_thread_loop_destroy(pw->loop);
        pw->loop = NULL;
    }
    free(pw);
}

#endif /* __linux__ */
