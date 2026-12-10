#include "audio_aaudio.h"

#if defined(__ANDROID__)

#include <aaudio/AAudio.h>
#include <android/log.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LOG_TAG "xstream-aaudio"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

struct XbAAudio {
    AAudioStream *stream;
    uint32_t sample_rate;
    uint32_t channels;
    XbAAudioPullFn pull_fn;
    void *userdata;
    pthread_mutex_t lock;
    atomic_bool stopping;
    atomic_bool reconnect_pending;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown error");
    }
}

static aaudio_data_callback_result_t aaudio_data_cb(
    AAudioStream *stream,
    void *user_data,
    void *audio_data,
    int32_t num_frames
) {
    (void)stream;
    XbAAudio *aa = (XbAAudio *)user_data;
    if (!aa || atomic_load_explicit(&aa->stopping, memory_order_acquire)) {
        return AAUDIO_CALLBACK_RESULT_STOP;
    }
    if (!audio_data || num_frames <= 0) {
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    size_t num_floats = (size_t)num_frames * (size_t)aa->channels;
    aa->pull_fn(aa->userdata, (float *)audio_data, num_floats);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static int open_aaudio_stream(XbAAudio *aa, char *err_buf, size_t err_buf_len);

static void *reconnect_thread_fn(void *arg) {
    XbAAudio *aa = (XbAAudio *)arg;
    if (!aa) {
        return NULL;
    }
    /* Brief pause so Android AudioFlinger finishes routing to the new output device */
    usleep(80 * 1000);
    pthread_mutex_lock(&aa->lock);
    if (!atomic_load_explicit(&aa->stopping, memory_order_acquire)) {
        if (aa->stream) {
            AAudioStream_close(aa->stream);
            aa->stream = NULL;
        }
        char err[256] = {0};
        if (open_aaudio_stream(aa, err, sizeof(err)) == 0) {
            LOGI("AAudio stream recovered after audio route change");
        } else {
            LOGW("AAudio stream recovery failed: %s", err);
        }
    }
    atomic_store_explicit(&aa->reconnect_pending, false, memory_order_release);
    pthread_mutex_unlock(&aa->lock);
    return NULL;
}

static void aaudio_error_cb(AAudioStream *stream, void *user_data, aaudio_result_t error) {
    (void)stream;
    XbAAudio *aa = (XbAAudio *)user_data;
    if (!aa || atomic_load_explicit(&aa->stopping, memory_order_acquire)) {
        return;
    }
    LOGW("AAudio error callback: %s (%d)", AAudio_convertResultToText(error), (int)error);
    if (error == AAUDIO_ERROR_DISCONNECTED) {
        bool expected = false;
        if (atomic_compare_exchange_strong(&aa->reconnect_pending, &expected, true)) {
            pthread_t th;
            if (pthread_create(&th, NULL, reconnect_thread_fn, aa) == 0) {
                pthread_detach(th);
            } else {
                atomic_store_explicit(&aa->reconnect_pending, false, memory_order_release);
            }
        }
    }
}

static int open_aaudio_stream(XbAAudio *aa, char *err_buf, size_t err_buf_len) {
    AAudioStreamBuilder *builder = NULL;
    aaudio_result_t res = AAudio_createStreamBuilder(&builder);
    if (res != AAUDIO_OK || !builder) {
        snprintf(err_buf, err_buf_len, "AAudio_createStreamBuilder failed: %s",
                 AAudio_convertResultToText(res));
        return -1;
    }

    AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
    AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setChannelCount(builder, (int32_t)aa->channels);
    AAudioStreamBuilder_setSampleRate(builder, (int32_t)aa->sample_rate);
    AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_EXCLUSIVE);
    AAudioStreamBuilder_setUsage(builder, AAUDIO_USAGE_GAME);
    AAudioStreamBuilder_setContentType(builder, AAUDIO_CONTENT_TYPE_MOVIE);
    /* 256 frames @ 48 kHz = 5.33 ms callback cadence (~187 Hz vs 500 Hz burst):
     * cuts RT audio CPU wakeups ~2.5x while remaining 7x tighter than our 38 ms jitter buffer. */
    AAudioStreamBuilder_setFramesPerDataCallback(builder, 256);
    AAudioStreamBuilder_setDataCallback(builder, aaudio_data_cb, aa);
    AAudioStreamBuilder_setErrorCallback(builder, aaudio_error_cb, aa);

    AAudioStream *stream = NULL;
    res = AAudioStreamBuilder_openStream(builder, &stream);
    if (res != AAUDIO_OK || !stream) {
        /* Fallback to shared low-latency if exclusive mode is busy */
        AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
        res = AAudioStreamBuilder_openStream(builder, &stream);
    }
    AAudioStreamBuilder_delete(builder);

    if (res != AAUDIO_OK || !stream) {
        snprintf(err_buf, err_buf_len, "AAudioStreamBuilder_openStream failed: %s (%d)",
                 AAudio_convertResultToText(res), (int)res);
        return -1;
    }

    /* Set tight double-burst buffer (2x hardware burst, typically 192-384 frames = 4-8ms) */
    int32_t burst = AAudioStream_getFramesPerBurst(stream);
    if (burst > 0) {
        AAudioStream_setBufferSizeInFrames(stream, burst * 2);
    }

    res = AAudioStream_requestStart(stream);
    if (res != AAUDIO_OK) {
        snprintf(err_buf, err_buf_len, "AAudioStream_requestStart failed: %s (%d)",
                 AAudio_convertResultToText(res), (int)res);
        AAudioStream_close(stream);
        return -1;
    }

    aa->stream = stream;
    LOGI("AAudio RT started: %dHz %dch burst=%d buf=%d mode=%d sharing=%d",
         AAudioStream_getSampleRate(stream),
         AAudioStream_getChannelCount(stream),
         burst,
         AAudioStream_getBufferSizeInFrames(stream),
         (int)AAudioStream_getPerformanceMode(stream),
         (int)AAudioStream_getSharingMode(stream));
    return 0;
}

XbAAudio *xb_aaudio_start(
    uint32_t sample_rate,
    uint32_t channels,
    XbAAudioPullFn pull_fn,
    void *userdata,
    char *err_buf,
    size_t err_buf_len
) {
    if (!pull_fn || sample_rate == 0 || channels == 0) {
        set_err(err_buf, err_buf_len, "Invalid AAudio parameters");
        return NULL;
    }

    XbAAudio *aa = (XbAAudio *)calloc(1, sizeof(XbAAudio));
    if (!aa) {
        set_err(err_buf, err_buf_len, "Out of memory allocating XbAAudio");
        return NULL;
    }
    aa->sample_rate = sample_rate;
    aa->channels = channels;
    aa->pull_fn = pull_fn;
    aa->userdata = userdata;
    pthread_mutex_init(&aa->lock, NULL);
    atomic_init(&aa->stopping, false);
    atomic_init(&aa->reconnect_pending, false);

    if (open_aaudio_stream(aa, err_buf, err_buf_len) != 0) {
        pthread_mutex_destroy(&aa->lock);
        free(aa);
        return NULL;
    }
    return aa;
}

void xb_aaudio_stop(XbAAudio *aa) {
    if (!aa) {
        return;
    }
    atomic_store_explicit(&aa->stopping, true, memory_order_release);
    /* Wait briefly if a reconnect thread is active */
    for (int i = 0; i < 40 && atomic_load_explicit(&aa->reconnect_pending, memory_order_acquire); ++i) {
        usleep(10 * 1000);
    }
    pthread_mutex_lock(&aa->lock);
    if (aa->stream) {
        AAudioStream_requestStop(aa->stream);
        AAudioStream_close(aa->stream);
        aa->stream = NULL;
    }
    pthread_mutex_unlock(&aa->lock);
    pthread_mutex_destroy(&aa->lock);
    free(aa);
}

#endif /* __ANDROID__ */
