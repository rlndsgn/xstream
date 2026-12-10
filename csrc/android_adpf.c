/*
 * Android ADPF (Android Dynamic Performance Framework / APerformanceHintManager) wrapper
 * for Meta Quest 3 (Snapdragon XR2 Gen 2).
 *
 * Dynamically resolves API 33+ symbols from `libandroid.so` via `dlsym` so our APK stays
 * 100% compatible with minSdk 29 while activating full hardware Power HAL frame-pacing hints
 * automatically on Quest 3 / Horizon OS (Android 14 / API 34).
 */

#include "android_adpf.h"

#if defined(__ANDROID__)

#include <android/log.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

#define LOG_TAG "xstream-adpf"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;

typedef APerformanceHintManager *(*pfn_adpf_get_manager_t)(void);
typedef APerformanceHintSession *(*pfn_adpf_create_session_t)(
    APerformanceHintManager *manager,
    const int32_t *threadIds,
    size_t size,
    int64_t initialTargetWorkDurationNanos
);
typedef int (*pfn_adpf_report_actual_t)(
    APerformanceHintSession *session,
    int64_t actualDurationNanos
);
typedef void (*pfn_adpf_close_session_t)(APerformanceHintSession *session);

static pfn_adpf_get_manager_t g_get_manager = NULL;
static pfn_adpf_create_session_t g_create_session = NULL;
static pfn_adpf_report_actual_t g_report_actual = NULL;
static pfn_adpf_close_session_t g_close_session = NULL;
static pthread_once_t g_adpf_once = PTHREAD_ONCE_INIT;

static void resolve_adpf_symbols(void) {
    g_get_manager = (pfn_adpf_get_manager_t)dlsym(RTLD_DEFAULT, "APerformanceHint_getManager");
    g_create_session = (pfn_adpf_create_session_t)dlsym(RTLD_DEFAULT, "APerformanceHint_createSession");
    g_report_actual = (pfn_adpf_report_actual_t)dlsym(RTLD_DEFAULT, "APerformanceHint_reportActualWorkDuration");
    g_close_session = (pfn_adpf_close_session_t)dlsym(RTLD_DEFAULT, "APerformanceHint_closeSession");
    if (g_get_manager && g_create_session && g_report_actual && g_close_session) {
        LOGI("Android ADPF (APerformanceHintManager) RESOLVED and ready");
    } else {
        LOGI("Android ADPF unavailable on this OS level; using nice(-8) scheduling");
    }
}

struct XbAdpfSession {
    APerformanceHintSession *session;
};

XbAdpfSession *xb_adpf_start_for_current_thread(int64_t target_duration_ns) {
    pthread_once(&g_adpf_once, resolve_adpf_symbols);
    if (!g_get_manager || !g_create_session || !g_report_actual || !g_close_session) {
        return NULL;
    }
    if (target_duration_ns <= 0) {
        target_duration_ns = 16666667; /* 60 Hz default */
    }
    APerformanceHintManager *mgr = g_get_manager();
    if (!mgr) {
        return NULL;
    }
    int32_t tid = (int32_t)syscall(SYS_gettid);
    APerformanceHintSession *raw = g_create_session(mgr, &tid, 1, target_duration_ns);
    if (!raw) {
        return NULL;
    }
    XbAdpfSession *sess = (XbAdpfSession *)calloc(1, sizeof(XbAdpfSession));
    if (!sess) {
        g_close_session(raw);
        return NULL;
    }
    sess->session = raw;
    LOGI("ADPF session started for tid=%d target=%.2fms", tid, (double)target_duration_ns / 1e6);
    return sess;
}

void xb_adpf_report_work_ns(XbAdpfSession *sess, int64_t actual_duration_ns) {
    if (!sess || !sess->session || !g_report_actual) {
        return;
    }
    /* Clamp to valid positive nanosecond range so stalls/zeroes never confuse Power HAL */
    if (actual_duration_ns < 50000) {
        actual_duration_ns = 50000;
    } else if (actual_duration_ns > 100000000) {
        actual_duration_ns = 100000000;
    }
    (void)g_report_actual(sess->session, actual_duration_ns);
}

void xb_adpf_destroy(XbAdpfSession *sess) {
    if (!sess) {
        return;
    }
    if (sess->session && g_close_session) {
        g_close_session(sess->session);
        sess->session = NULL;
    }
    free(sess);
}

#endif /* __ANDROID__ */
