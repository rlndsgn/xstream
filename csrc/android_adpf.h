#ifndef XSTREAM_ANDROID_ADPF_H
#define XSTREAM_ANDROID_ADPF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XbAdpfSession XbAdpfSession;

/**
 * Starts an Android ADPF (`APerformanceHintManager`, API 33+ / Meta Quest 3 Horizon OS)
 * performance hint session for the calling thread with the given target frame work duration (ns).
 * Dynamically resolved via `dlsym`; returns NULL gracefully on older Android versions.
 */
XbAdpfSession *xb_adpf_start_for_current_thread(int64_t target_duration_ns);

/**
 * Reports actual per-frame work duration (ns) so Snapdragon XR2 Gen 2's Power HAL holds
 * exact clocks for steady 60 fps frame pacing without wasting battery or overheating.
 */
void xb_adpf_report_work_ns(XbAdpfSession *sess, int64_t actual_duration_ns);

/**
 * Closes the ADPF session cleanly so the SoC immediately drops back to low-power idle.
 */
void xb_adpf_destroy(XbAdpfSession *sess);

#ifdef __cplusplus
}
#endif

#endif /* XSTREAM_ANDROID_ADPF_H */
