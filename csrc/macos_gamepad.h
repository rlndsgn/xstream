#ifndef XSTREAM_MACOS_GAMEPAD_H
#define XSTREAM_MACOS_GAMEPAD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XB_MAX_GAMEPADS 8

typedef struct XbMacosGamepadManager XbMacosGamepadManager;

typedef void (*XbGamepadWakeFn)(void *userdata);

typedef struct XbGamepadSnapshot {
    uint32_t id;
    uint16_t buttons;
    float lx;
    float ly;
    float rx;
    float ry;
    float lt;
    float rt;
    int32_t has_trigger_haptics;
    char name[128];
} XbGamepadSnapshot;

typedef enum XbGamepadEventKind {
    XB_GP_EVENT_ATTACHED = 1,
    XB_GP_EVENT_DETACHED = 2
} XbGamepadEventKind;

typedef struct XbGamepadHotplugEvent {
    int32_t kind;
    uint32_t id;
    int32_t has_trigger_haptics;
    char name[128];
} XbGamepadHotplugEvent;

/**
 * Starts native Apple `GameController.framework` + `CoreHaptics` manager.
 * `wake_fn` is invoked (from an internal USER_INTERACTIVE serial queue) whenever any
 * button, stick, trigger, or controller hot-plug event occurs.
 */
XbMacosGamepadManager *xb_macos_gamepad_create(XbGamepadWakeFn wake_fn, void *wake_userdata);

/**
 * Tears down all CoreHaptics engines, removes NotificationCenter observers, and frees memory.
 */
void xb_macos_gamepad_destroy(XbMacosGamepadManager *mgr);

/**
 * Updates the wake callback (e.g., to wake an active session's FrameMailbox). Pass NULL to clear.
 */
void xb_macos_gamepad_set_wake_cb(
    XbMacosGamepadManager *mgr,
    XbGamepadWakeFn wake_fn,
    void *wake_userdata
);

/**
 * Copies the current state of all connected controllers into `out_snaps` (up to `max_count`).
 * Returns the number of connected controllers copied.
 * If `out_change_gen` is non-NULL, writes the monotonically increasing state revision counter.
 */
size_t xb_macos_gamepad_snapshot(
    XbMacosGamepadManager *mgr,
    XbGamepadSnapshot *out_snaps,
    size_t max_count,
    uint64_t *out_change_gen
);

/**
 * Drains pending attach/detach hotplug notifications (returns number of events copied).
 */
size_t xb_macos_gamepad_drain_hotplug(
    XbMacosGamepadManager *mgr,
    XbGamepadHotplugEvent *out_events,
    size_t max_count
);

/**
 * Plays 4-channel CoreHaptics rumble on controller `target_id` (or first connected if `target_id == 0`).
 * Intensities are in `[0.0, 1.0]`. Duration is in milliseconds.
 * When all 4 intensities are <= 0.001, stops all active rumble immediately across all controllers.
 */
void xb_macos_gamepad_rumble(
    XbMacosGamepadManager *mgr,
    uint32_t target_id,
    float left_handle,
    float right_handle,
    float left_trigger,
    float right_trigger,
    uint32_t duration_ms
);

/**
 * Immediately stops all active CoreHaptics playback across every connected controller.
 */
void xb_macos_gamepad_stop_rumble(XbMacosGamepadManager *mgr);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_MACOS_GAMEPAD_H */
