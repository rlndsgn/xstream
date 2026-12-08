#ifndef XSTREAM_MACOS_NATIVE_H
#define XSTREAM_MACOS_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Begins an NSProcessInfo latency-critical + idle-display-sleep-disabled activity assertion
 * (prevents macOS App Nap timer throttling and stops the screen from dimming/sleeping during
 * gamepad-only Xbox streaming). Returns an opaque token to release via `xb_macos_activity_end`.
 */
void *xb_macos_activity_begin(const char *reason_utf8);

/**
 * Releases an activity token previously returned by `xb_macos_activity_begin`. Safe on NULL.
 */
void xb_macos_activity_end(void *activity_token);

/**
 * Callback invoked on the dedicated IOKit power monitor CFRunLoop thread:
 *   - `going_to_sleep == 1`: macOS is about to sleep (`kIOMessageSystemWillSleep`).
 *     The callback may briefly pause (<= 2 s) to send Xbox pause + disconnect cleanly;
 *     as soon as it returns, `IOAllowPowerChange` is called automatically so the Mac sleeps.
 *   - `going_to_sleep == 0`: macOS has woken up (`kIOMessageSystemHasPoweredOn`).
 */
typedef void (*XbMacosPowerCallback)(void *userdata, int32_t going_to_sleep);

typedef struct XbMacosPowerMonitor XbMacosPowerMonitor;

/**
 * Starts a background CFRunLoop thread registered with `IORegisterForSystemPower`.
 * Returns NULL if registration fails.
 */
XbMacosPowerMonitor *xb_macos_power_monitor_start(XbMacosPowerCallback cb, void *userdata);

/**
 * Stops the background CFRunLoop, deregisters IOKit power notifications, joins the thread, and frees memory.
 */
void xb_macos_power_monitor_stop(XbMacosPowerMonitor *monitor);

/**
 * Samples macOS battery power status from IOKit (`AppleSmartBattery`).
 * Returns:
 *   - `0`: Unknown / desktop Mac without battery
 *   - `1`: External AC power connected / charging
 *   - `2`: Discharging on battery (`*out_watts` set to discharge draw in Watts)
 */
int32_t xb_macos_read_battery_power(double *out_watts);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_MACOS_NATIVE_H */
