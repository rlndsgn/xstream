#include "macos_native.h"

#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOMessage.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>

void *xb_macos_activity_begin(const char *reason_utf8) {
    @autoreleasepool {
        NSString *reason = reason_utf8
            ? [NSString stringWithUTF8String:reason_utf8]
            : @"xStream low-latency Xbox Remote Play session";
        if (!reason) {
            reason = @"xStream low-latency Xbox Remote Play session";
        }
        NSActivityOptions opts =
            NSActivityUserInitiated |
            NSActivityLatencyCritical |
            NSActivityIdleDisplaySleepDisabled;
        id<NSObject> token = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                            reason:reason];
        if (!token) {
            return NULL;
        }
        return (void *)CFBridgingRetain(token);
    }
}

void xb_macos_activity_end(void *activity_token) {
    if (!activity_token) {
        return;
    }
    @autoreleasepool {
        id<NSObject> token = CFBridgingRelease(activity_token);
        if (token) {
            [[NSProcessInfo processInfo] endActivity:token];
        }
    }
}

struct XbMacosPowerMonitor {
    XbMacosPowerCallback cb;
    void *userdata;
    io_connect_t root_port;
    IONotificationPortRef notify_port;
    io_object_t notifier;
    CFRunLoopRef run_loop;
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t ready_cond;
    int ready;
    int ok;
};

static void power_notification_cb(
    void *refcon,
    io_service_t service,
    natural_t message_type,
    void *message_argument
) {
    (void)service;
    XbMacosPowerMonitor *mon = (XbMacosPowerMonitor *)refcon;
    if (!mon) {
        return;
    }

    switch (message_type) {
        case kIOMessageCanSystemSleep:
            // Never block idle sleep; handle clean Xbox pause during SystemWillSleep.
            IOAllowPowerChange(mon->root_port, (long)message_argument);
            break;

        case kIOMessageSystemWillSleep:
            if (mon->cb) {
                mon->cb(mon->userdata, 1);
            }
            IOAllowPowerChange(mon->root_port, (long)message_argument);
            break;

        case kIOMessageSystemHasPoweredOn:
            if (mon->cb) {
                mon->cb(mon->userdata, 0);
            }
            break;

        default:
            break;
    }
}

static void *power_runloop_thread(void *arg) {
    XbMacosPowerMonitor *mon = (XbMacosPowerMonitor *)arg;
    pthread_setname_np("xstream-iokit-pwr");

    mon->root_port = IORegisterForSystemPower(
        mon,
        &mon->notify_port,
        power_notification_cb,
        &mon->notifier
    );

    if (mon->root_port == MACH_PORT_NULL || !mon->notify_port) {
        pthread_mutex_lock(&mon->mu);
        mon->ok = 0;
        mon->ready = 1;
        pthread_cond_signal(&mon->ready_cond);
        pthread_mutex_unlock(&mon->mu);
        return NULL;
    }

    CFRunLoopRef rl = CFRunLoopGetCurrent();
    CFRetain(rl);
    CFRunLoopAddSource(
        rl,
        IONotificationPortGetRunLoopSource(mon->notify_port),
        kCFRunLoopDefaultMode
    );

    pthread_mutex_lock(&mon->mu);
    mon->run_loop = rl;
    mon->ok = 1;
    mon->ready = 1;
    pthread_cond_signal(&mon->ready_cond);
    pthread_mutex_unlock(&mon->mu);

    CFRunLoopRun();

    pthread_mutex_lock(&mon->mu);
    mon->run_loop = NULL;
    pthread_mutex_unlock(&mon->mu);

    CFRunLoopRemoveSource(
        rl,
        IONotificationPortGetRunLoopSource(mon->notify_port),
        kCFRunLoopDefaultMode
    );
    IODeregisterForSystemPower(&mon->notifier);
    IOServiceClose(mon->root_port);
    IONotificationPortDestroy(mon->notify_port);
    CFRelease(rl);
    return NULL;
}

XbMacosPowerMonitor *xb_macos_power_monitor_start(XbMacosPowerCallback cb, void *userdata) {
    XbMacosPowerMonitor *mon = (XbMacosPowerMonitor *)calloc(1, sizeof(XbMacosPowerMonitor));
    if (!mon) {
        return NULL;
    }
    mon->cb = cb;
    mon->userdata = userdata;
    pthread_mutex_init(&mon->mu, NULL);
    pthread_cond_init(&mon->ready_cond, NULL);

    if (pthread_create(&mon->thread, NULL, power_runloop_thread, mon) != 0) {
        pthread_cond_destroy(&mon->ready_cond);
        pthread_mutex_destroy(&mon->mu);
        free(mon);
        return NULL;
    }

    pthread_mutex_lock(&mon->mu);
    while (!mon->ready) {
        pthread_cond_wait(&mon->ready_cond, &mon->mu);
    }
    int ok = mon->ok;
    pthread_mutex_unlock(&mon->mu);

    if (!ok) {
        pthread_join(mon->thread, NULL);
        pthread_cond_destroy(&mon->ready_cond);
        pthread_mutex_destroy(&mon->mu);
        free(mon);
        return NULL;
    }

    return mon;
}

void xb_macos_power_monitor_stop(XbMacosPowerMonitor *monitor) {
    if (!monitor) {
        return;
    }
    pthread_mutex_lock(&monitor->mu);
    CFRunLoopRef rl = monitor->run_loop;
    if (rl) {
        CFRetain(rl);
    }
    pthread_mutex_unlock(&monitor->mu);

    if (rl) {
        CFRunLoopStop(rl);
        CFRelease(rl);
    }
    pthread_join(monitor->thread, NULL);
    pthread_cond_destroy(&monitor->ready_cond);
    pthread_mutex_destroy(&monitor->mu);
    free(monitor);
}

int32_t xb_macos_read_battery_power(double *out_watts) {
    if (out_watts) {
        *out_watts = 0.0;
    }
    @autoreleasepool {
        io_service_t battery = IOServiceGetMatchingService(
            MACH_PORT_NULL,
            IOServiceMatching("AppleSmartBattery")
        );
        if (battery == IO_OBJECT_NULL) {
            return 0;
        }

        CFMutableDictionaryRef props_cf = NULL;
        kern_return_t kr = IORegistryEntryCreateCFProperties(
            battery,
            &props_cf,
            kCFAllocatorDefault,
            0
        );
        IOObjectRelease(battery);
        if (kr != KERN_SUCCESS || !props_cf) {
            return 0;
        }

        NSDictionary *props = CFBridgingRelease(props_cf);
        NSNumber *ext_conn = props[@"ExternalConnected"];
        NSNumber *is_charging = props[@"IsCharging"];
        if ((ext_conn && ext_conn.boolValue) || (is_charging && is_charging.boolValue)) {
            return 1;
        }

        NSNumber *voltage_mv = props[@"Voltage"];
        NSNumber *inst_ma = props[@"InstantAmperage"];
        if (!inst_ma) {
            inst_ma = props[@"Amperage"];
        }
        if (voltage_mv && inst_ma) {
            double mv = voltage_mv.doubleValue;
            // On Apple Silicon, InstantAmperage is a signed 64-bit integer stored in CFNumber
            // (negative when discharging).
            long long ma_raw = inst_ma.longLongValue;
            double ma = fabs((double)ma_raw);
            double watts = (mv * ma) / 1000000.0;
            if (watts > 0.1 && watts < 200.0) {
                if (out_watts) {
                    *out_watts = watts;
                }
                return 2;
            }
        }
        return 0;
    }
}

#endif /* __APPLE__ */
