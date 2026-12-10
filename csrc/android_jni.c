/*
 * Thin JNI bridge between `XStreamActivity` (2D panel) / `XStreamXrActivity` (OpenXR)
 * and bare-metal Rust `libxstream.so`.
 *
 * Responsibilities:
 * - Caches `JavaVM*` + global ref to the active foreground Activity (2D or XR) so Rust can
 *   invoke rumble, VR OSK, Hybrid 2D<->XR transitions, power telemetry, and lazy AI depth safely.
 * - Manages `ANativeWindow*` lifecycle cleanly across Horizon OS panel resize and mode switches.
 * - Forwards gamepad, keyboard, laser pointer/hover/scroll, IME text, and AI depth maps into Rust.
 */

#include "android_jni.h"

#if defined(__ANDROID__)

#include <android/log.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <jni.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LOG_TAG "xstream"

/* Rust callbacks implemented in src/android_entry.rs, src/input/android_input.rs, & depth_ai */
extern void xb_android_rust_start(const char *data_dir, const char *apk_path);
extern void xb_android_rust_on_surface_changed(uint32_t w, uint32_t h, int32_t destroyed);
extern void xb_android_rust_on_xr_mode_changed(int32_t in_xr);
extern void xb_android_rust_on_lifecycle(int32_t going_to_sleep);
extern void xb_android_rust_on_quit(void);
extern void xb_android_rust_on_key_event(
    int32_t device_id,
    const char *device_name,
    int32_t is_gamepad,
    int32_t keycode,
    int32_t is_down,
    int32_t repeat,
    uint32_t unicode_char
);
extern void xb_android_rust_on_gamepad_axes(
    int32_t device_id,
    const char *device_name,
    float lx,
    float ly,
    float rx,
    float ry,
    float lt,
    float rt,
    float hat_x,
    float hat_y
);
extern void xb_android_rust_on_pointer_event(int32_t kind, uint32_t norm_x, uint32_t norm_y, int32_t scroll_y);
extern void xb_android_rust_on_text_input(const char *utf8_text);
extern void xb_android_rust_on_depth_map(
    const uint8_t *depth_bytes,
    uint32_t byte_len,
    uint32_t width,
    uint32_t height,
    uint32_t infer_us,
    int32_t ep_code
);

static JavaVM *g_jvm = NULL;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static jobject g_activity = NULL;
static jobject g_xr_activity = NULL;
static jmethodID g_mid_rumble = NULL;
static jmethodID g_mid_stop_rumble = NULL;
static jmethodID g_mid_set_keyboard = NULL;
static jmethodID g_mid_request_xr = NULL;
static jmethodID g_mid_depth_set_enabled = NULL;
static jmethodID g_mid_depth_submit_frame = NULL;
static jmethodID g_mid_read_power = NULL;

static pthread_once_t g_jni_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_jni_tls_key;

static void jni_tls_detach_destructor(void *ptr) {
    if (ptr && g_jvm) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

static void jni_tls_init_key(void) {
    pthread_key_create(&g_jni_tls_key, jni_tls_detach_destructor);
}

static ANativeWindow *g_window = NULL;
static uint32_t g_surface_w = 0;
static uint32_t g_surface_h = 0;
static atomic_uint_fast64_t g_surface_gen = 0;
static atomic_int g_xr_mode = 0;
static atomic_uint_fast64_t g_xr_gen = 0;

jint xb_jni_on_load(JavaVM *vm, void *reserved) {
    (void)reserved;
    g_jvm = vm;
    return JNI_VERSION_1_6;
}

static void clear_methods_locked(void) {
    g_mid_rumble = NULL;
    g_mid_stop_rumble = NULL;
    g_mid_set_keyboard = NULL;
    g_mid_request_xr = NULL;
    g_mid_depth_set_enabled = NULL;
    g_mid_depth_submit_frame = NULL;
    g_mid_read_power = NULL;
}

static void bind_activity_locked(JNIEnv *env, jobject thiz) {
    if (g_activity) {
        (*env)->DeleteGlobalRef(env, g_activity);
        g_activity = NULL;
    }
    clear_methods_locked();
    if (!thiz) {
        return;
    }
    g_activity = (*env)->NewGlobalRef(env, thiz);
    jclass cls = (*env)->GetObjectClass(env, thiz);
    g_mid_rumble = (*env)->GetMethodID(env, cls, "onNativeRumble", "(FFI)V");
    g_mid_stop_rumble = (*env)->GetMethodID(env, cls, "onNativeStopRumble", "()V");
    g_mid_set_keyboard = (*env)->GetMethodID(env, cls, "onNativeSetKeyboardVisible", "(Z)V");
    g_mid_request_xr = (*env)->GetMethodID(env, cls, "onNativeRequestXrMode", "(Z)V");
    g_mid_depth_set_enabled = (*env)->GetMethodID(env, cls, "onNativeDepthSetEnabled", "(Z)V");
    g_mid_depth_submit_frame = (*env)->GetMethodID(env, cls, "onNativeSubmitDepthFrame", "(Ljava/nio/ByteBuffer;II)V");
    g_mid_read_power = (*env)->GetMethodID(env, cls, "onNativeReadPowerTelemetry", "()[I");
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
    (*env)->DeleteLocalRef(env, cls);
}

void *xb_android_get_jvm(void) {
    return (void *)g_jvm;
}

void *xb_android_get_xr_activity(void) {
    pthread_mutex_lock(&g_lock);
    void *act = (void *)g_xr_activity;
    pthread_mutex_unlock(&g_lock);
    return act;
}

int32_t xb_android_is_xr_mode(void) {
    return (int32_t)atomic_load_explicit(&g_xr_mode, memory_order_acquire);
}

uint64_t xb_android_xr_generation(void) {
    return (uint64_t)atomic_load_explicit(&g_xr_gen, memory_order_acquire);
}

void *xb_android_acquire_native_window(uint32_t *out_w, uint32_t *out_h, uint64_t *out_gen) {
    pthread_mutex_lock(&g_lock);
    ANativeWindow *win = g_window;
    if (win) {
        ANativeWindow_acquire(win);
        if (out_w) *out_w = g_surface_w > 0 ? g_surface_w : (uint32_t)ANativeWindow_getWidth(win);
        if (out_h) *out_h = g_surface_h > 0 ? g_surface_h : (uint32_t)ANativeWindow_getHeight(win);
    } else {
        if (out_w) *out_w = 0;
        if (out_h) *out_h = 0;
    }
    if (out_gen) *out_gen = (uint64_t)atomic_load_explicit(&g_surface_gen, memory_order_acquire);
    pthread_mutex_unlock(&g_lock);
    return (void *)win;
}

void xb_android_release_native_window(void *window) {
    if (window) {
        ANativeWindow_release((ANativeWindow *)window);
    }
}

uint64_t xb_android_surface_generation(void) {
    return (uint64_t)atomic_load_explicit(&g_surface_gen, memory_order_acquire);
}

static JNIEnv *attach_jni_env(bool *out_detached) {
    /* Persistent thread-local JNI attachment: attaches each Rust worker thread ONCE
     * and detaches automatically via pthread destructor on thread exit (zero per-frame
     * ART thread-table attach/detach churn!). */
    *out_detached = false;
    if (!g_jvm) {
        return NULL;
    }
    JNIEnv *env = NULL;
    jint rc = (*g_jvm)->GetEnv(g_jvm, (void **)&env, JNI_VERSION_1_6);
    if (rc == JNI_EDETACHED) {
        if ((*g_jvm)->AttachCurrentThread(g_jvm, &env, NULL) == JNI_OK) {
            pthread_once(&g_jni_tls_once, jni_tls_init_key);
            pthread_setspecific(g_jni_tls_key, (void *)1);
            return env;
        }
        return NULL;
    }
    return (rc == JNI_OK) ? env : NULL;
}

void xb_android_request_xr_mode(int32_t enable_xr) {
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_request_xr) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_request_xr;
    }
    pthread_mutex_unlock(&g_lock);
    if (act_local && mid) {
        (*env)->CallVoidMethod(env, act_local, mid, (jboolean)(enable_xr != 0 ? JNI_TRUE : JNI_FALSE));
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

int32_t xb_android_read_power_telemetry(
    int32_t *out_mw,
    int32_t *out_charging,
    int32_t *out_pct,
    int32_t *out_thermal
) {
    if (out_mw) *out_mw = -1;
    if (out_charging) *out_charging = 0;
    if (out_pct) *out_pct = -1;
    if (out_thermal) *out_thermal = 0;

    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return 0;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_read_power) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_read_power;
    }
    pthread_mutex_unlock(&g_lock);
    int32_t ok = 0;
    if (act_local && mid) {
        jintArray arr = (jintArray)(*env)->CallObjectMethod(env, act_local, mid);
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        } else if (arr && (*env)->GetArrayLength(env, arr) >= 4) {
            jint vals[4] = {-1, 0, -1, 0};
            (*env)->GetIntArrayRegion(env, arr, 0, 4, vals);
            if (out_mw) *out_mw = (int32_t)vals[0];
            if (out_charging) *out_charging = (int32_t)vals[1];
            if (out_pct) *out_pct = (int32_t)vals[2];
            if (out_thermal) *out_thermal = (int32_t)vals[3];
            ok = 1;
        }
        if (arr) {
            (*env)->DeleteLocalRef(env, arr);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
    return ok;
}

void xb_android_depth_set_enabled(int32_t enabled) {
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_depth_set_enabled) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_depth_set_enabled;
    }
    pthread_mutex_unlock(&g_lock);
    if (act_local && mid) {
        (*env)->CallVoidMethod(env, act_local, mid, (jboolean)(enabled != 0 ? JNI_TRUE : JNI_FALSE));
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_depth_submit_rgba(const uint8_t *rgba, uint32_t w, uint32_t h) {
    if (!rgba || w == 0 || h == 0) {
        return;
    }
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_depth_submit_frame) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_depth_submit_frame;
    }
    pthread_mutex_unlock(&g_lock);

    if (act_local && mid) {
        /* Zero-copy DirectByteBuffer view over Vulkan's mapped readback_ptr (0 JNI copies!) */
        jlong byte_len = (jlong)w * (jlong)h * 4;
        jobject direct_buf = (*env)->NewDirectByteBuffer(env, (void *)rgba, byte_len);
        if (direct_buf) {
            (*env)->CallVoidMethod(env, act_local, mid, direct_buf, (jint)w, (jint)h);
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
            }
            (*env)->DeleteLocalRef(env, direct_buf);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_rumble(float left, float right, uint32_t duration_ms) {
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_rumble) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_rumble;
    }
    pthread_mutex_unlock(&g_lock);
    if (act_local && mid) {
        (*env)->CallVoidMethod(env, act_local, mid, (jfloat)left, (jfloat)right, (jint)duration_ms);
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_stop_rumble(void) {
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_stop_rumble) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_stop_rumble;
    }
    pthread_mutex_unlock(&g_lock);
    if (act_local && mid) {
        (*env)->CallVoidMethod(env, act_local, mid);
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_set_keyboard_visible(int32_t visible) {
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    jobject act_local = NULL;
    jmethodID mid = NULL;
    pthread_mutex_lock(&g_lock);
    if (g_activity && g_mid_set_keyboard) {
        act_local = (*env)->NewLocalRef(env, g_activity);
        mid = g_mid_set_keyboard;
    }
    pthread_mutex_unlock(&g_lock);
    if (act_local && mid) {
        (*env)->CallVoidMethod(env, act_local, mid, (jboolean)(visible != 0 ? JNI_TRUE : JNI_FALSE));
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
    }
    if (act_local) {
        (*env)->DeleteLocalRef(env, act_local);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_log(int32_t level, const char *msg) {
    if (!msg) {
        return;
    }
    int prio = ANDROID_LOG_INFO;
    if (level <= 0) prio = ANDROID_LOG_DEBUG;
    else if (level == 1) prio = ANDROID_LOG_INFO;
    else if (level == 2) prio = ANDROID_LOG_WARN;
    else prio = ANDROID_LOG_ERROR;
    __android_log_print(prio, LOG_TAG, "%s", msg);
}

/* ==== C JNI helpers invoked by Rust #[no_mangle] JNI exports in src/android_entry.rs ==== */

void xb_jni_native_init(
    JNIEnv *env,
    jobject thiz,
    jstring data_dir,
    jstring apk_path
) {
    pthread_mutex_lock(&g_lock);
    bind_activity_locked(env, thiz);
    if (g_xr_activity) {
        (*env)->DeleteGlobalRef(env, g_xr_activity);
        g_xr_activity = NULL;
    }
    atomic_store_explicit(&g_xr_mode, 0, memory_order_release);
    atomic_fetch_add_explicit(&g_xr_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_lock);

    xb_android_rust_on_xr_mode_changed(0);

    const char *c_data = data_dir ? (*env)->GetStringUTFChars(env, data_dir, NULL) : "";
    const char *c_apk = apk_path ? (*env)->GetStringUTFChars(env, apk_path, NULL) : "";
    xb_android_rust_start(c_data, c_apk);
    if (data_dir && c_data) (*env)->ReleaseStringUTFChars(env, data_dir, c_data);
    if (apk_path && c_apk) (*env)->ReleaseStringUTFChars(env, apk_path, c_apk);
}

void xb_jni_native_enter_xr_mode(JNIEnv *env, jobject thiz) {
    pthread_mutex_lock(&g_lock);
    bind_activity_locked(env, thiz);
    if (g_xr_activity) {
        (*env)->DeleteGlobalRef(env, g_xr_activity);
        g_xr_activity = NULL;
    }
    if (thiz) {
        g_xr_activity = (*env)->NewGlobalRef(env, thiz);
    }
    if (g_window) {
        ANativeWindow_release(g_window);
        g_window = NULL;
        g_surface_w = 0;
        g_surface_h = 0;
        atomic_fetch_add_explicit(&g_surface_gen, 1, memory_order_release);
    }
    atomic_store_explicit(&g_xr_mode, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_xr_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_lock);

    xb_android_rust_on_xr_mode_changed(1);
}

void xb_jni_native_exit_xr_mode(JNIEnv *env, jobject thiz) {
    (void)thiz;
    pthread_mutex_lock(&g_lock);
    atomic_store_explicit(&g_xr_mode, 0, memory_order_release);
    atomic_fetch_add_explicit(&g_xr_gen, 1, memory_order_release);
    if (g_xr_activity) {
        (*env)->DeleteGlobalRef(env, g_xr_activity);
        g_xr_activity = NULL;
    }
    pthread_mutex_unlock(&g_lock);

    xb_android_rust_on_xr_mode_changed(0);
}

void xb_jni_native_set_surface(
    JNIEnv *env,
    jobject thiz,
    jobject surface,
    jint width,
    jint height
) {
    (void)thiz;
    ANativeWindow *new_win = surface ? ANativeWindow_fromSurface(env, surface) : NULL;
    pthread_mutex_lock(&g_lock);
    if (g_window) {
        ANativeWindow_release(g_window);
    }
    g_window = new_win;
    g_surface_w = (width > 0) ? (uint32_t)width : 0;
    g_surface_h = (height > 0) ? (uint32_t)height : 0;
    atomic_fetch_add_explicit(&g_surface_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_lock);

    xb_android_rust_on_surface_changed(
        g_surface_w,
        g_surface_h,
        new_win == NULL ? 1 : 0
    );
}

void xb_jni_native_on_lifecycle(
    JNIEnv *env,
    jobject thiz,
    jboolean going_to_sleep
) {
    (void)env;
    (void)thiz;
    xb_android_rust_on_lifecycle(going_to_sleep ? 1 : 0);
}

void xb_jni_native_on_destroy(JNIEnv *env, jobject thiz) {
    (void)thiz;
    xb_android_rust_on_quit();
    pthread_mutex_lock(&g_lock);
    if (g_window) {
        ANativeWindow_release(g_window);
        g_window = NULL;
    }
    if (g_xr_activity) {
        (*env)->DeleteGlobalRef(env, g_xr_activity);
        g_xr_activity = NULL;
    }
    if (g_activity) {
        (*env)->DeleteGlobalRef(env, g_activity);
        g_activity = NULL;
    }
    clear_methods_locked();
    atomic_store_explicit(&g_xr_mode, 0, memory_order_release);
    atomic_fetch_add_explicit(&g_surface_gen, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_xr_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_lock);
}

void xb_jni_native_on_key_event(
    JNIEnv *env,
    jobject thiz,
    jint device_id,
    jstring device_name,
    jboolean is_gamepad,
    jint keycode,
    jboolean is_down,
    jint repeat,
    jint unicode_char
) {
    (void)thiz;
    const char *c_name = (device_name && (*env)->GetStringLength(env, device_name) > 0)
        ? (*env)->GetStringUTFChars(env, device_name, NULL)
        : NULL;
    xb_android_rust_on_key_event(
        (int32_t)device_id,
        c_name ? c_name : "",
        is_gamepad ? 1 : 0,
        (int32_t)keycode,
        is_down ? 1 : 0,
        (int32_t)repeat,
        (uint32_t)(unicode_char > 0 ? unicode_char : 0)
    );
    if (c_name) {
        (*env)->ReleaseStringUTFChars(env, device_name, c_name);
    }
}

void xb_jni_native_on_gamepad_axes(
    JNIEnv *env,
    jobject thiz,
    jint device_id,
    jstring device_name,
    jfloat lx,
    jfloat ly,
    jfloat rx,
    jfloat ry,
    jfloat lt,
    jfloat rt,
    jfloat hat_x,
    jfloat hat_y
) {
    (void)thiz;
    const char *c_name = (device_name && (*env)->GetStringLength(env, device_name) > 0)
        ? (*env)->GetStringUTFChars(env, device_name, NULL)
        : NULL;
    xb_android_rust_on_gamepad_axes(
        (int32_t)device_id,
        c_name ? c_name : "",
        (float)lx,
        (float)ly,
        (float)rx,
        (float)ry,
        (float)lt,
        (float)rt,
        (float)hat_x,
        (float)hat_y
    );
    if (c_name) {
        (*env)->ReleaseStringUTFChars(env, device_name, c_name);
    }
}

void xb_jni_native_on_pointer_event(
    JNIEnv *env,
    jobject thiz,
    jint kind,
    jint norm_x,
    jint norm_y,
    jint scroll_y
) {
    (void)env;
    (void)thiz;
    xb_android_rust_on_pointer_event(
        (int32_t)kind,
        (uint32_t)(norm_x < 0 ? 0 : norm_x),
        (uint32_t)(norm_y < 0 ? 0 : norm_y),
        (int32_t)scroll_y
    );
}

void xb_jni_native_on_text_input(
    JNIEnv *env,
    jobject thiz,
    jstring text
) {
    (void)thiz;
    if (!text) {
        return;
    }
    const char *c_text = (*env)->GetStringUTFChars(env, text, NULL);
    if (c_text) {
        xb_android_rust_on_text_input(c_text);
        (*env)->ReleaseStringUTFChars(env, text, c_text);
    }
}

void xb_jni_native_submit_depth_map(
    JNIEnv *env,
    jobject thiz,
    jobject depth_buf,
    jint width,
    jint height,
    jint infer_us,
    jint ep_code
) {
    (void)thiz;
    if (ep_code < 0) {
        xb_android_rust_on_depth_map(NULL, 0, 0, 0, 0, (int32_t)ep_code);
        return;
    }
    if (!depth_buf || width <= 0 || height <= 0) {
        return;
    }
    /* Zero-copy direct pointer straight into Kotlin's ByteBuffer.allocateDirect (0 ART pinning/copy!) */
    const uint8_t *ptr = (const uint8_t *)(*env)->GetDirectBufferAddress(env, depth_buf);
    jlong cap = (*env)->GetDirectBufferCapacity(env, depth_buf);
    if (!ptr || cap < (jlong)width * (jlong)height) {
        return;
    }
    xb_android_rust_on_depth_map(
        ptr,
        (uint32_t)cap,
        (uint32_t)width,
        (uint32_t)height,
        (uint32_t)(infer_us > 0 ? infer_us : 0),
        (int32_t)ep_code
    );
}

#endif /* __ANDROID__ */
