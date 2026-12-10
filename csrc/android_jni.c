/*
 * Thin JNI bridge between `com.xstream.quest.XStreamActivity` (Kotlin) and Rust `libxstream.so`.
 *
 * Responsibilities:
 * - Caches `JavaVM*` + global ref to `XStreamActivity` so Rust can invoke rumble & VR OSK
 *   safely from any thread.
 * - Manages `ANativeWindow*` lifecycle cleanly across Horizon OS panel resize and headset sleep.
 * - Forwards gamepad, keyboard, laser pointer/hover/scroll, and IME text events straight into
 *   Rust `extern "C"` hooks.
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

/* Rust callbacks implemented in src/android_entry.rs & src/input/android_input.rs */
extern void xb_android_rust_start(const char *data_dir, const char *apk_path);
extern void xb_android_rust_on_surface_changed(uint32_t w, uint32_t h, int32_t destroyed);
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

static JavaVM *g_jvm = NULL;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static jobject g_activity = NULL;
static jmethodID g_mid_rumble = NULL;
static jmethodID g_mid_stop_rumble = NULL;
static jmethodID g_mid_set_keyboard = NULL;

static ANativeWindow *g_window = NULL;
static uint32_t g_surface_w = 0;
static uint32_t g_surface_h = 0;
static atomic_uint_fast64_t g_surface_gen = 0;

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)reserved;
    g_jvm = vm;
    return JNI_VERSION_1_6;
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
    *out_detached = false;
    if (!g_jvm) {
        return NULL;
    }
    JNIEnv *env = NULL;
    jint rc = (*g_jvm)->GetEnv(g_jvm, (void **)&env, JNI_VERSION_1_6);
    if (rc == JNI_EDETACHED) {
        if ((*g_jvm)->AttachCurrentThread(g_jvm, &env, NULL) == JNI_OK) {
            *out_detached = true;
            return env;
        }
        return NULL;
    }
    return (rc == JNI_OK) ? env : NULL;
}

void xb_android_rumble(float left, float right, uint32_t duration_ms) {
    pthread_mutex_lock(&g_lock);
    jobject act = g_activity;
    jmethodID mid = g_mid_rumble;
    pthread_mutex_unlock(&g_lock);
    if (!act || !mid) {
        return;
    }
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    (*env)->CallVoidMethod(env, act, mid, (jfloat)left, (jfloat)right, (jint)duration_ms);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_stop_rumble(void) {
    pthread_mutex_lock(&g_lock);
    jobject act = g_activity;
    jmethodID mid = g_mid_stop_rumble;
    pthread_mutex_unlock(&g_lock);
    if (!act || !mid) {
        return;
    }
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    (*env)->CallVoidMethod(env, act, mid);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
    if (detach) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

void xb_android_set_keyboard_visible(int32_t visible) {
    pthread_mutex_lock(&g_lock);
    jobject act = g_activity;
    jmethodID mid = g_mid_set_keyboard;
    pthread_mutex_unlock(&g_lock);
    if (!act || !mid) {
        return;
    }
    bool detach = false;
    JNIEnv *env = attach_jni_env(&detach);
    if (!env) {
        return;
    }
    (*env)->CallVoidMethod(env, act, mid, (jboolean)(visible != 0 ? JNI_TRUE : JNI_FALSE));
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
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

/* ==== JNI entry points called from com.xstream.quest.XStreamActivity ==== */

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeInit(
    JNIEnv *env,
    jobject thiz,
    jstring data_dir,
    jstring apk_path
) {
    pthread_mutex_lock(&g_lock);
    if (g_activity) {
        (*env)->DeleteGlobalRef(env, g_activity);
        g_activity = NULL;
    }
    g_activity = (*env)->NewGlobalRef(env, thiz);
    jclass cls = (*env)->GetObjectClass(env, thiz);
    g_mid_rumble = (*env)->GetMethodID(env, cls, "onNativeRumble", "(FFI)V");
    g_mid_stop_rumble = (*env)->GetMethodID(env, cls, "onNativeStopRumble", "()V");
    g_mid_set_keyboard = (*env)->GetMethodID(env, cls, "onNativeSetKeyboardVisible", "(Z)V");
    (*env)->DeleteLocalRef(env, cls);
    pthread_mutex_unlock(&g_lock);

    const char *c_data = data_dir ? (*env)->GetStringUTFChars(env, data_dir, NULL) : "";
    const char *c_apk = apk_path ? (*env)->GetStringUTFChars(env, apk_path, NULL) : "";
    xb_android_rust_start(c_data, c_apk);
    if (data_dir && c_data) (*env)->ReleaseStringUTFChars(env, data_dir, c_data);
    if (apk_path && c_apk) (*env)->ReleaseStringUTFChars(env, apk_path, c_apk);
}

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeSetSurface(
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

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeOnLifecycle(
    JNIEnv *env,
    jobject thiz,
    jboolean going_to_sleep
) {
    (void)env;
    (void)thiz;
    xb_android_rust_on_lifecycle(going_to_sleep ? 1 : 0);
}

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeOnDestroy(JNIEnv *env, jobject thiz) {
    (void)thiz;
    xb_android_rust_on_quit();
    pthread_mutex_lock(&g_lock);
    if (g_window) {
        ANativeWindow_release(g_window);
        g_window = NULL;
    }
    if (g_activity) {
        (*env)->DeleteGlobalRef(env, g_activity);
        g_activity = NULL;
    }
    g_mid_rumble = NULL;
    g_mid_stop_rumble = NULL;
    g_mid_set_keyboard = NULL;
    atomic_fetch_add_explicit(&g_surface_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_lock);
}

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeOnKeyEvent(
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
    const char *c_name = device_name ? (*env)->GetStringUTFChars(env, device_name, NULL) : "";
    xb_android_rust_on_key_event(
        (int32_t)device_id,
        c_name,
        is_gamepad ? 1 : 0,
        (int32_t)keycode,
        is_down ? 1 : 0,
        (int32_t)repeat,
        (uint32_t)(unicode_char > 0 ? unicode_char : 0)
    );
    if (device_name && c_name) {
        (*env)->ReleaseStringUTFChars(env, device_name, c_name);
    }
}

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeOnGamepadAxes(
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
    const char *c_name = device_name ? (*env)->GetStringUTFChars(env, device_name, NULL) : "";
    xb_android_rust_on_gamepad_axes(
        (int32_t)device_id,
        c_name,
        (float)lx,
        (float)ly,
        (float)rx,
        (float)ry,
        (float)lt,
        (float)rt,
        (float)hat_x,
        (float)hat_y
    );
    if (device_name && c_name) {
        (*env)->ReleaseStringUTFChars(env, device_name, c_name);
    }
}

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeOnPointerEvent(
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

JNIEXPORT void JNICALL
Java_com_xstream_quest_XStreamActivity_nativeOnTextInput(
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

#endif /* __ANDROID__ */
