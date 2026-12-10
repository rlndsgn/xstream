#ifndef XSTREAM_ANDROID_JNI_H
#define XSTREAM_ANDROID_JNI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Returns the current retained ANativeWindow* (or NULL if surface not ready). Caller must release. */
void *xb_android_acquire_native_window(uint32_t *out_w, uint32_t *out_h, uint64_t *out_gen);

/** Releases a window handle previously returned by xb_android_acquire_native_window. */
void xb_android_release_native_window(void *window);

/** Returns the latest surface generation counter (increments on every Surface create/resize/destroy). */
uint64_t xb_android_surface_generation(void);

/** Returns the process JavaVM* (for OpenXR xrInitializeLoaderKHR). */
void *xb_android_get_jvm(void);

/** Returns a global jobject ref to the active XStreamXrActivity (or NULL if not in XR mode). */
void *xb_android_get_xr_activity(void);

/** Returns 1 if XStreamXrActivity is active (OpenXR immersive mode), 0 if 2D panel mode. */
int32_t xb_android_is_xr_mode(void);

/** Monotonic counter incremented on every 2D <-> XR transition. */
uint64_t xb_android_xr_generation(void);

/** Requests the active Android Activity to transition between 2D panel (0) and OpenXR mode (1). */
void xb_android_request_xr_mode(int32_t enable_xr);

/** Reads live Quest 3 battery draw (mW), charging (0/1), battery %, and Android thermal status. */
int32_t xb_android_read_power_telemetry(
    int32_t *out_mw,
    int32_t *out_charging,
    int32_t *out_pct,
    int32_t *out_thermal
);

/** Lazily loads (1) or unloads (0) the on-device ONNX Runtime Depth Anything V2 Small engine. */
void xb_android_depth_set_enabled(int32_t enabled);

/** Posts a downscaled RGBA8888 frame (224x126) to the background AI depth thread (non-blocking). */
void xb_android_depth_submit_rgba(const uint8_t *rgba, uint32_t w, uint32_t h);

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
