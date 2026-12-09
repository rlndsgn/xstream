#ifndef XSTREAM_MACOS_WINDOW_H
#define XSTREAM_MACOS_WINDOW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbMacosWindow XbMacosWindow;

typedef enum XbWinEventKind {
    XB_WIN_EVENT_NONE = 0,
    XB_WIN_EVENT_QUIT = 1,
    XB_WIN_EVENT_CLOSE = 2,
    XB_WIN_EVENT_FOCUS_GAINED = 3,
    XB_WIN_EVENT_FOCUS_LOST = 4,
    XB_WIN_EVENT_MINIMIZED = 5,
    XB_WIN_EVENT_RESIZED = 6,
    XB_WIN_EVENT_KEY_DOWN = 7,
    XB_WIN_EVENT_KEY_UP = 8,
    XB_WIN_EVENT_WAKE = 9,
    XB_WIN_EVENT_MOUSE_MOVE = 10,
    XB_WIN_EVENT_MOUSE_DOWN = 11,
    XB_WIN_EVENT_SCROLL = 12
} XbWinEventKind;

typedef enum XbAppKeyCode {
    XB_KEY_UNKNOWN = 0,
    XB_KEY_UP = 1,
    XB_KEY_DOWN = 2,
    XB_KEY_LEFT = 3,
    XB_KEY_RIGHT = 4,
    XB_KEY_W = 5,
    XB_KEY_A = 6,
    XB_KEY_S = 7,
    XB_KEY_D = 8,
    XB_KEY_I = 9,
    XB_KEY_J = 10,
    XB_KEY_K = 11,
    XB_KEY_L = 12,
    XB_KEY_RETURN = 13,
    XB_KEY_SPACE = 14,
    XB_KEY_ESCAPE = 15,
    XB_KEY_BACKSPACE = 16,
    XB_KEY_X = 17,
    XB_KEY_Y = 18,
    XB_KEY_Q = 19,
    XB_KEY_E = 20,
    XB_KEY_1 = 21,
    XB_KEY_3 = 22,
    XB_KEY_P = 23,
    XB_KEY_G = 24,
    XB_KEY_TAB = 25,
    XB_KEY_M = 26,
    XB_KEY_F = 27,
    XB_KEY_BACKQUOTE = 28,
    XB_KEY_F3 = 29,
    XB_KEY_F5 = 30,
    XB_KEY_F11 = 31,
    XB_KEY_2 = 32,
    XB_KEY_F1 = 33
} XbAppKeyCode;

#define XB_KEYMOD_CTRL (1u << 0)
#define XB_KEYMOD_CMD  (1u << 1)

typedef struct XbWinEvent {
    int32_t kind;
    int32_t key;
    uint32_t mods;
    int32_t repeat;
    uint32_t width;
    uint32_t height;
    uint32_t char_code;
} XbWinEvent;

/**
 * Creates a native AppKit `NSWindow` backed by a Retina `CAMetalLayer` view on the main thread.
 * Automatically initializes `NSApplication` and a native macOS menu bar on first call.
 */
XbMacosWindow *xb_macos_window_create(
    const char *title_utf8,
    uint32_t width,
    uint32_t height,
    int32_t fullscreen,
    char *err_buf,
    size_t err_buf_len
);

/**
 * Closes and releases the native NSWindow. Must be called on the main thread.
 */
void xb_macos_window_destroy(XbMacosWindow *win);

/**
 * Returns the borrowed `CAMetalLayer *` backing the window's content view.
 */
void *xb_macos_window_get_metal_layer(XbMacosWindow *win);

/**
 * Queries the current Retina pixel drawable size of the window's Metal view.
 */
void xb_macos_window_get_drawable_size(XbMacosWindow *win, uint32_t *out_w, uint32_t *out_h);

/**
 * Callback fired directly inside AppKit's `windowDidResize:` (including during macOS modal live
 * window-drag resize) so Metal UI can reflow and redraw smoothly at 60fps under the cursor.
 */
typedef void (*XbLiveResizeCallback)(uint32_t drawable_w, uint32_t drawable_h, void *userdata);

void xb_macos_window_set_live_resize_callback(
    XbMacosWindow *win,
    XbLiveResizeCallback cb,
    void *userdata
);

/**
 * Updates the window title bar text (UTF-8).
 */
void xb_macos_window_set_title(XbMacosWindow *win, const char *title_utf8);

/**
 * Toggles native macOS fullscreen (`toggleFullScreen:`) and returns the target fullscreen state (0 or 1).
 */
int32_t xb_macos_window_toggle_fullscreen(XbMacosWindow *win);

/**
 * Non-blocking AppKit event pump: drains NSEvents, dispatches them to AppKit, and copies queued
 * `XbWinEvent` items into `out_events` (up to `max_events`). Returns number of events written.
 */
size_t xb_macos_window_poll_events(
    XbMacosWindow *win,
    XbWinEvent *out_events,
    size_t max_events
);

/**
 * Blocks efficiently in AppKit's run loop for up to `timeout_ms` until at least one event or wake
 * arrives, then drains queued `XbWinEvent` items into `out_events`. Returns number of events written.
 */
size_t xb_macos_window_wait_events(
    XbMacosWindow *win,
    uint32_t timeout_ms,
    XbWinEvent *out_events,
    size_t max_events
);

/**
 * Enables or disables cursor auto-hide after mouse inactivity (enabled during streaming,
 * disabled while navigating pointer-friendly menus such as the Cloud UI).
 */
void xb_macos_window_set_cursor_auto_hide(XbMacosWindow *win, int32_t enabled);

/**
 * Thread-safe wakeup signal: wakes `xb_macos_window_wait_events()` on the main thread immediately.
 */
void xb_macos_window_wake(void);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_MACOS_WINDOW_H */
