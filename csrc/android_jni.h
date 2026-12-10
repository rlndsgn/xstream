#ifndef XSTREAM_ANDROID_JNI_H
#define XSTREAM_ANDROID_JNI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Returns the current retained ANativeWindow* (or NULL if surface not ready). Caller must NOT release. */
void *xb_android_acquire_native_window(uint32_t *out_w, uint32_t *out_h, uint64_t *out_gen);

/** Releases a window handle previously returned by xb_android_acquire_native_window. */
void xb_android_release_native_window(void *window);

/** Returns the latest surface generation counter (increments on every Surface create/resize/destroy). */
uint64_t xb_android_surface_generation(void);

/** Triggers dual-motor controller rumble via Kotlin InputDevice.getVibratorManager() (Android 12+). */
void xb_android_rumble(float left, float right, uint32_t duration_ms);

/** Immediately stops all controller vibration. */
void xb_android_stop_rumble(void);

/** Shows or hides the Meta Quest floating virtual keyboard (Android InputMethodManager). */
void xb_android_set_keyboard_visible(int32_t visible);

/** Writes a log line to Android logcat (`tag = "xstream"`). */
void xb_android_log(int32_t level, const char *msg);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_ANDROID_JNI_H */
