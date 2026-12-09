#include "macos_gamepad.h"

#if defined(__APPLE__)

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Exact Xbox xHome wire bitmask constants (matching src/protocol/input.rs::GamepadButtons)
#define XB_BTN_NEXUS          (1u << 1)
#define XB_BTN_MENU           (1u << 2)
#define XB_BTN_VIEW           (1u << 3)
#define XB_BTN_A              (1u << 4)
#define XB_BTN_B              (1u << 5)
#define XB_BTN_X              (1u << 6)
#define XB_BTN_Y              (1u << 7)
#define XB_BTN_DPAD_UP        (1u << 8)
#define XB_BTN_DPAD_DOWN      (1u << 9)
#define XB_BTN_DPAD_LEFT      (1u << 10)
#define XB_BTN_DPAD_RIGHT     (1u << 11)
#define XB_BTN_LEFT_SHOULDER  (1u << 12)
#define XB_BTN_RIGHT_SHOULDER (1u << 13)
#define XB_BTN_LEFT_THUMB     (1u << 14)
#define XB_BTN_RIGHT_THUMB    (1u << 15)

#define XB_HOTPLUG_QUEUE_CAP 32

typedef enum XbHapticChannel {
    XB_HAPTIC_LEFT_HANDLE = 0,
    XB_HAPTIC_RIGHT_HANDLE = 1,
    XB_HAPTIC_LEFT_TRIGGER = 2,
    XB_HAPTIC_RIGHT_TRIGGER = 3,
    XB_HAPTIC_COUNT = 4
} XbHapticChannel;

@interface XbGamepadSlotObj : NSObject
@property (nonatomic, assign) uint32_t slotId;
@property (nonatomic, strong) GCController *controller;
@property (nonatomic, copy) NSString *displayName;
@property (nonatomic, assign) BOOL hasTriggerHaptics;
@property (nonatomic, assign) uint16_t buttons;
@property (nonatomic, assign) float lx;
@property (nonatomic, assign) float ly;
@property (nonatomic, assign) float rx;
@property (nonatomic, assign) float ry;
@property (nonatomic, assign) float lt;
@property (nonatomic, assign) float rt;

// 4 independent CoreHaptics engines + active continuous players (left/right grips + LT/RT impulse triggers)
@property (nonatomic, strong) NSMutableArray *engines;
@property (nonatomic, strong) NSMutableArray *players;
@property (nonatomic, assign) BOOL enginesInitialized;
@end

@implementation XbGamepadSlotObj
- (instancetype)init {
    self = [super init];
    if (self) {
        _engines = [NSMutableArray arrayWithCapacity:XB_HAPTIC_COUNT];
        _players = [NSMutableArray arrayWithCapacity:XB_HAPTIC_COUNT];
        for (int i = 0; i < XB_HAPTIC_COUNT; i++) {
            [_engines addObject:[NSNull null]];
            [_players addObject:[NSNull null]];
        }
    }
    return self;
}
@end

struct XbMacosGamepadManager {
    pthread_mutex_t mu;
    dispatch_queue_t input_queue;
    dispatch_queue_t haptic_queue;
    NSMutableArray<XbGamepadSlotObj *> *slots;
    id connect_observer;
    id disconnect_observer;
    uint32_t next_id;
    uint64_t change_gen;

    XbGamepadWakeFn wake_fn;
    void *wake_userdata;

    XbGamepadHotplugEvent hotplug_q[XB_HOTPLUG_QUEUE_CAP];
    size_t hotplug_len;
};

static void copy_cstr(char *dst, size_t cap, NSString *src) {
    if (!dst || cap == 0) {
        return;
    }
    const char *utf8 = (src && src.length > 0) ? src.UTF8String : "Xbox Controller";
    if (!utf8) {
        utf8 = "Xbox Controller";
    }
    snprintf(dst, cap, "%s", utf8);
}

static void invoke_wake(XbMacosGamepadManager *mgr) {
    pthread_mutex_lock(&mgr->mu);
    XbGamepadWakeFn fn = mgr->wake_fn;
    void *ud = mgr->wake_userdata;
    pthread_mutex_unlock(&mgr->mu);
    if (fn) {
        fn(ud);
    }
}

static void push_hotplug_locked(
    XbMacosGamepadManager *mgr,
    XbGamepadEventKind kind,
    uint32_t slot_id,
    BOOL has_trigger_haptics,
    NSString *name
) {
    if (mgr->hotplug_len >= XB_HOTPLUG_QUEUE_CAP) {
        memmove(
            &mgr->hotplug_q[0],
            &mgr->hotplug_q[1],
            sizeof(XbGamepadHotplugEvent) * (XB_HOTPLUG_QUEUE_CAP - 1)
        );
        mgr->hotplug_len = XB_HOTPLUG_QUEUE_CAP - 1;
    }
    XbGamepadHotplugEvent *ev = &mgr->hotplug_q[mgr->hotplug_len++];
    memset(ev, 0, sizeof(*ev));
    ev->kind = (int32_t)kind;
    ev->id = slot_id;
    ev->has_trigger_haptics = has_trigger_haptics ? 1 : 0;
    copy_cstr(ev->name, sizeof(ev->name), name);
}

static BOOL refresh_slot_from_gamepad(XbGamepadSlotObj *slot, GCExtendedGamepad *pad) {
    if (!pad) {
        return NO;
    }
    uint16_t btns = 0;
    if (pad.buttonA.isPressed) btns |= XB_BTN_A;
    if (pad.buttonB.isPressed) btns |= XB_BTN_B;
    if (pad.buttonX.isPressed) btns |= XB_BTN_X;
    if (pad.buttonY.isPressed) btns |= XB_BTN_Y;
    if (pad.leftShoulder.isPressed) btns |= XB_BTN_LEFT_SHOULDER;
    if (pad.rightShoulder.isPressed) btns |= XB_BTN_RIGHT_SHOULDER;
    if (pad.dpad.up.isPressed) btns |= XB_BTN_DPAD_UP;
    if (pad.dpad.down.isPressed) btns |= XB_BTN_DPAD_DOWN;
    if (pad.dpad.left.isPressed) btns |= XB_BTN_DPAD_LEFT;
    if (pad.dpad.right.isPressed) btns |= XB_BTN_DPAD_RIGHT;
    if (pad.buttonMenu.isPressed) btns |= XB_BTN_MENU;
    if (pad.buttonOptions && pad.buttonOptions.isPressed) btns |= XB_BTN_VIEW;
    BOOL home_pressed = (pad.buttonHome && pad.buttonHome.isPressed);
    if (!home_pressed && slot.controller && slot.controller.physicalInputProfile) {
        GCControllerButtonInput *prof_home =
            slot.controller.physicalInputProfile.buttons[GCInputButtonHome];
        if (prof_home && prof_home.isPressed) {
            home_pressed = YES;
        }
    }
    if (home_pressed) btns |= XB_BTN_NEXUS;
    if (pad.leftThumbstickButton && pad.leftThumbstickButton.isPressed) btns |= XB_BTN_LEFT_THUMB;
    if (pad.rightThumbstickButton && pad.rightThumbstickButton.isPressed) btns |= XB_BTN_RIGHT_THUMB;

    float lx = pad.leftThumbstick.xAxis.value;
    // GCExtendedGamepad yAxis is +1.0 UP / -1.0 DOWN; internal xStream frame uses
    // -1.0 UP / +1.0 DOWN (matching SDL2/W3C, negated again in protocol::input::encode_gamepad_packet).
    float ly = -pad.leftThumbstick.yAxis.value;
    float rx = pad.rightThumbstick.xAxis.value;
    float ry = -pad.rightThumbstick.yAxis.value;
    float lt = pad.leftTrigger.value;
    float rt = pad.rightTrigger.value;

    BOOL changed = (slot.buttons != btns) ||
                   (slot.lx != lx) || (slot.ly != ly) ||
                   (slot.rx != rx) || (slot.ry != ry) ||
                   (slot.lt != lt) || (slot.rt != rt);

    slot.buttons = btns;
    slot.lx = lx;
    slot.ly = ly;
    slot.rx = rx;
    slot.ry = ry;
    slot.lt = lt;
    slot.rt = rt;
    return changed;
}

static CHHapticEngine *create_engine_for_locality(GCController *ctrl, GCHapticsLocality locality) {
    if (!ctrl.haptics) {
        return nil;
    }
    if (![ctrl.haptics.supportedLocalities containsObject:locality]) {
        return nil;
    }
    CHHapticEngine *engine = [ctrl.haptics createEngineWithLocality:locality];
    if (!engine) {
        return nil;
    }
    __weak CHHapticEngine *weak_engine = engine;
    engine.resetHandler = ^{
        CHHapticEngine *strong_engine = weak_engine;
        if (strong_engine) {
            NSError *err = nil;
            [strong_engine startAndReturnError:&err];
        }
    };
    engine.stoppedHandler = ^(CHHapticEngineStoppedReason reason) {
        (void)reason;
    };
    NSError *err = nil;
    if (![engine startAndReturnError:&err]) {
        return nil;
    }
    return engine;
}

static void ensure_slot_haptics_initialized(XbGamepadSlotObj *slot) {
    if (slot.enginesInitialized || !slot.controller || !slot.controller.haptics) {
        return;
    }
    slot.enginesInitialized = YES;

    CHHapticEngine *lh = create_engine_for_locality(slot.controller, GCHapticsLocalityLeftHandle);
    CHHapticEngine *rh = create_engine_for_locality(slot.controller, GCHapticsLocalityRightHandle);
    CHHapticEngine *lt = create_engine_for_locality(slot.controller, GCHapticsLocalityLeftTrigger);
    CHHapticEngine *rt = create_engine_for_locality(slot.controller, GCHapticsLocalityRightTrigger);

    // Fallback for controllers that only expose a single Default haptic motor
    if (!lh && !rh) {
        lh = create_engine_for_locality(slot.controller, GCHapticsLocalityDefault);
    }

    slot.engines[XB_HAPTIC_LEFT_HANDLE] = lh ? (id)lh : [NSNull null];
    slot.engines[XB_HAPTIC_RIGHT_HANDLE] = rh ? (id)rh : [NSNull null];
    slot.engines[XB_HAPTIC_LEFT_TRIGGER] = lt ? (id)lt : [NSNull null];
    slot.engines[XB_HAPTIC_RIGHT_TRIGGER] = rt ? (id)rt : [NSNull null];
    slot.hasTriggerHaptics = (lt != nil || rt != nil);
}

static void stop_slot_channel(XbGamepadSlotObj *slot, XbHapticChannel ch) {
    id p = slot.players[ch];
    if (p != [NSNull null]) {
        id<CHHapticPatternPlayer> player = (id<CHHapticPatternPlayer>)p;
        NSError *err = nil;
        [player stopAtTime:CHHapticTimeImmediate error:&err];
        slot.players[ch] = [NSNull null];
    }
}

static void stop_slot_all_haptics(XbGamepadSlotObj *slot, BOOL teardown_engines) {
    for (int i = 0; i < XB_HAPTIC_COUNT; i++) {
        stop_slot_channel(slot, (XbHapticChannel)i);
        if (teardown_engines) {
            id e = slot.engines[i];
            if (e != [NSNull null]) {
                CHHapticEngine *engine = (CHHapticEngine *)e;
                [engine stopWithCompletionHandler:nil];
                slot.engines[i] = [NSNull null];
            }
        }
    }
    if (teardown_engines) {
        slot.enginesInitialized = NO;
    }
}

static void play_slot_channel(
    XbGamepadSlotObj *slot,
    XbHapticChannel ch,
    float intensity,
    float sharpness,
    double duration_sec
) {
    stop_slot_channel(slot, ch);
    if (intensity <= 0.005f || duration_sec <= 0.0) {
        return;
    }
    id e = slot.engines[ch];
    if (e == [NSNull null]) {
        return;
    }
    CHHapticEngine *engine = (CHHapticEngine *)e;
    float clamped_int = intensity > 1.0f ? 1.0f : intensity;
    float clamped_sharp = sharpness < 0.0f ? 0.0f : (sharpness > 1.0f ? 1.0f : sharpness);

    CHHapticEventParameter *p_int =
        [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity
                                                      value:clamped_int];
    CHHapticEventParameter *p_sharp =
        [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness
                                                      value:clamped_sharp];
    CHHapticEvent *ev = [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                                      parameters:@[p_int, p_sharp]
                                                    relativeTime:0.0
                                                        duration:duration_sec];
    NSError *err = nil;
    CHHapticPattern *pattern = [[CHHapticPattern alloc] initWithEvents:@[ev]
                                                            parameters:@[]
                                                                 error:&err];
    if (!pattern) {
        return;
    }
    id<CHHapticPatternPlayer> player = [engine createPlayerWithPattern:pattern error:&err];
    if (!player) {
        // Engine may have stopped while idle; restart once and retry
        if ([engine startAndReturnError:&err]) {
            player = [engine createPlayerWithPattern:pattern error:&err];
        }
    }
    if (!player) {
        return;
    }
    if (![player startAtTime:CHHapticTimeImmediate error:&err]) {
        if ([engine startAndReturnError:&err]) {
            [player startAtTime:CHHapticTimeImmediate error:&err];
        }
    }
    slot.players[ch] = player;
}

static void attach_controller(XbMacosGamepadManager *mgr, GCController *controller) {
    if (!mgr || !controller || !controller.extendedGamepad) {
        return;
    }

    pthread_mutex_lock(&mgr->mu);
    for (XbGamepadSlotObj *existing in mgr->slots) {
        if (existing.controller == controller) {
            pthread_mutex_unlock(&mgr->mu);
            return;
        }
    }
    if (mgr->slots.count >= XB_MAX_GAMEPADS) {
        pthread_mutex_unlock(&mgr->mu);
        return;
    }

    NSString *name = controller.vendorName;
    if (!name || name.length == 0) {
        name = controller.productCategory ?: @"Game Controller";
    }

    BOOL has_triggers = NO;
    if (controller.haptics) {
        NSSet<GCHapticsLocality> *locs = controller.haptics.supportedLocalities;
        has_triggers = [locs containsObject:GCHapticsLocalityLeftTrigger] ||
                       [locs containsObject:GCHapticsLocalityRightTrigger];
    }

    XbGamepadSlotObj *slot = [[XbGamepadSlotObj alloc] init];
    slot.slotId = mgr->next_id++;
    slot.controller = controller;
    slot.displayName = name;
    slot.hasTriggerHaptics = has_triggers;
    refresh_slot_from_gamepad(slot, controller.extendedGamepad);

    [mgr->slots addObject:slot];
    mgr->change_gen++;
    push_hotplug_locked(mgr, XB_GP_EVENT_ATTACHED, slot.slotId, has_triggers, name);
    pthread_mutex_unlock(&mgr->mu);

    // Deliver all button/stick/trigger updates on our USER_INTERACTIVE serial queue!
    controller.handlerQueue = mgr->input_queue;
    __weak XbGamepadSlotObj *weak_slot = slot;
    controller.extendedGamepad.valueChangedHandler =
        ^(GCExtendedGamepad *gamepad, GCControllerElement *element) {
            (void)element;
            XbGamepadSlotObj *strong_slot = weak_slot;
            if (!strong_slot) {
                return;
            }
            pthread_mutex_lock(&mgr->mu);
            refresh_slot_from_gamepad(strong_slot, gamepad);
            mgr->change_gen++;
            pthread_mutex_unlock(&mgr->mu);
            invoke_wake(mgr);
        };

    // Disable macOS system gesture interception on the Xbox Guide (Home) button so macOS
    // delivers it straight to xStream instead of swallowing it for Launchpad / Game Center!
    GCControllerButtonInput *home_btn = controller.extendedGamepad.buttonHome;
    if (!home_btn && controller.physicalInputProfile) {
        home_btn = controller.physicalInputProfile.buttons[GCInputButtonHome];
    }
    if (home_btn) {
        home_btn.preferredSystemGestureState = GCSystemGestureStateDisabled;
        home_btn.pressedChangedHandler =
            ^(GCControllerButtonInput *button, float value, BOOL pressed) {
                (void)button;
                (void)value;
                (void)pressed;
                XbGamepadSlotObj *strong_slot = weak_slot;
                if (!strong_slot || !strong_slot.controller.extendedGamepad) {
                    return;
                }
                pthread_mutex_lock(&mgr->mu);
                refresh_slot_from_gamepad(strong_slot, strong_slot.controller.extendedGamepad);
                mgr->change_gen++;
                pthread_mutex_unlock(&mgr->mu);
                invoke_wake(mgr);
            };
    }
    if (controller.extendedGamepad.buttonOptions) {
        controller.extendedGamepad.buttonOptions.preferredSystemGestureState =
            GCSystemGestureStateDisabled;
    }
    if (controller.extendedGamepad.buttonMenu) {
        controller.extendedGamepad.buttonMenu.preferredSystemGestureState =
            GCSystemGestureStateDisabled;
    }

    invoke_wake(mgr);
}

static void detach_controller(XbMacosGamepadManager *mgr, GCController *controller) {
    if (!mgr || !controller) {
        return;
    }

    XbGamepadSlotObj *removed = nil;
    pthread_mutex_lock(&mgr->mu);
    for (NSUInteger i = 0; i < mgr->slots.count; i++) {
        XbGamepadSlotObj *s = mgr->slots[i];
        if (s.controller == controller) {
            removed = s;
            [mgr->slots removeObjectAtIndex:i];
            mgr->change_gen++;
            push_hotplug_locked(mgr, XB_GP_EVENT_DETACHED, s.slotId, s.hasTriggerHaptics, s.displayName);
            break;
        }
    }
    pthread_mutex_unlock(&mgr->mu);

    if (removed) {
        controller.extendedGamepad.valueChangedHandler = nil;
        if (controller.extendedGamepad.buttonHome) {
            controller.extendedGamepad.buttonHome.pressedChangedHandler = nil;
        }
        dispatch_async(mgr->haptic_queue, ^{
            @autoreleasepool {
                stop_slot_all_haptics(removed, YES);
            }
        });
        invoke_wake(mgr);
    }
}

XbMacosGamepadManager *xb_macos_gamepad_create(XbGamepadWakeFn wake_fn, void *wake_userdata) {
    @autoreleasepool {
        XbMacosGamepadManager *mgr =
            (XbMacosGamepadManager *)calloc(1, sizeof(XbMacosGamepadManager));
        if (!mgr) {
            return NULL;
        }
        pthread_mutex_init(&mgr->mu, NULL);
        mgr->next_id = 1;
        mgr->wake_fn = wake_fn;
        mgr->wake_userdata = wake_userdata;
        mgr->slots = [NSMutableArray arrayWithCapacity:4];

        dispatch_queue_attr_t input_attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL,
            QOS_CLASS_USER_INTERACTIVE,
            0
        );
        mgr->input_queue = dispatch_queue_create("com.xstream.gamepad.input", input_attr);
        dispatch_queue_attr_t haptic_attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL,
            QOS_CLASS_USER_INITIATED,
            0
        );
        mgr->haptic_queue = dispatch_queue_create("com.xstream.gamepad.haptics", haptic_attr);

        // Keep gamepad events active across momentary focus transitions (matches SDL background hint)
        if (@available(macOS 11.3, *)) {
            [GCController setShouldMonitorBackgroundEvents:YES];
        }

        NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
        mgr->connect_observer = [nc addObserverForName:GCControllerDidConnectNotification
                                                object:nil
                                                 queue:[NSOperationQueue mainQueue]
                                            usingBlock:^(NSNotification *note) {
                                                GCController *ctrl = note.object;
                                                if ([ctrl isKindOfClass:[GCController class]]) {
                                                    attach_controller(mgr, ctrl);
                                                }
                                            }];
        mgr->disconnect_observer = [nc addObserverForName:GCControllerDidDisconnectNotification
                                                   object:nil
                                                    queue:[NSOperationQueue mainQueue]
                                               usingBlock:^(NSNotification *note) {
                                                   GCController *ctrl = note.object;
                                                   if ([ctrl isKindOfClass:[GCController class]]) {
                                                       detach_controller(mgr, ctrl);
                                                   }
                                               }];

        // Give gamecontrollerd XPC a brief main-runloop slice to deliver already-paired controllers
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, false);
        for (GCController *ctrl in [GCController controllers]) {
            attach_controller(mgr, ctrl);
        }

        return mgr;
    }
}

void xb_macos_gamepad_destroy(XbMacosGamepadManager *mgr) {
    if (!mgr) {
        return;
    }
    @autoreleasepool {
        NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
        if (mgr->connect_observer) {
            [nc removeObserver:mgr->connect_observer];
            mgr->connect_observer = nil;
        }
        if (mgr->disconnect_observer) {
            [nc removeObserver:mgr->disconnect_observer];
            mgr->disconnect_observer = nil;
        }

        NSArray<XbGamepadSlotObj *> *snapshot_slots = nil;
        pthread_mutex_lock(&mgr->mu);
        mgr->wake_fn = NULL;
        mgr->wake_userdata = NULL;
        snapshot_slots = [mgr->slots copy];
        [mgr->slots removeAllObjects];
        pthread_mutex_unlock(&mgr->mu);

        for (XbGamepadSlotObj *slot in snapshot_slots) {
            slot.controller.extendedGamepad.valueChangedHandler = nil;
            if (slot.controller.extendedGamepad.buttonHome) {
                slot.controller.extendedGamepad.buttonHome.pressedChangedHandler = nil;
            }
        }

        // Drain input & haptic queues cleanly before freeing manager memory
        dispatch_sync(mgr->input_queue, ^{});
        dispatch_sync(mgr->haptic_queue, ^{
            @autoreleasepool {
                for (XbGamepadSlotObj *slot in snapshot_slots) {
                    stop_slot_all_haptics(slot, YES);
                }
            }
        });

        mgr->slots = nil;
        mgr->input_queue = nil;
        mgr->haptic_queue = nil;
        pthread_mutex_destroy(&mgr->mu);
        free(mgr);
    }
}

void xb_macos_gamepad_set_wake_cb(
    XbMacosGamepadManager *mgr,
    XbGamepadWakeFn wake_fn,
    void *wake_userdata
) {
    if (!mgr) {
        return;
    }
    pthread_mutex_lock(&mgr->mu);
    mgr->wake_fn = wake_fn;
    mgr->wake_userdata = wake_userdata;
    pthread_mutex_unlock(&mgr->mu);
}

size_t xb_macos_gamepad_snapshot(
    XbMacosGamepadManager *mgr,
    XbGamepadSnapshot *out_snaps,
    size_t max_count,
    uint64_t *out_change_gen
) {
    if (!mgr) {
        if (out_change_gen) *out_change_gen = 0;
        return 0;
    }
    @autoreleasepool {
        // Only scan [GCController controllers] when no controller is attached yet
        // (hot-plug connect/disconnect notifications handle subsequent changes with zero overhead).
        pthread_mutex_lock(&mgr->mu);
        BOOL empty = (mgr->slots.count == 0);
        pthread_mutex_unlock(&mgr->mu);
        if (empty) {
            NSArray<GCController *> *live_ctrls = [GCController controllers];
            for (GCController *ctrl in live_ctrls) {
                attach_controller(mgr, ctrl);
            }
        }

        pthread_mutex_lock(&mgr->mu);
        size_t n = mgr->slots.count;
        if (n > max_count) {
            n = max_count;
        }
        for (size_t i = 0; i < n; i++) {
            XbGamepadSlotObj *slot = mgr->slots[i];
            // Also sample live GCExtendedGamepad state directly so input still works at 250 Hz
            // even if a macOS focus/queue policy suppresses valueChangedHandler callbacks!
            if (slot.controller && slot.controller.extendedGamepad) {
                if (refresh_slot_from_gamepad(slot, slot.controller.extendedGamepad)) {
                    mgr->change_gen++;
                }
            }
            XbGamepadSnapshot *dst = &out_snaps[i];
            memset(dst, 0, sizeof(*dst));
            dst->id = slot.slotId;
            dst->buttons = slot.buttons;
            dst->lx = slot.lx;
            dst->ly = slot.ly;
            dst->rx = slot.rx;
            dst->ry = slot.ry;
            dst->lt = slot.lt;
            dst->rt = slot.rt;
            dst->has_trigger_haptics = slot.hasTriggerHaptics ? 1 : 0;
            copy_cstr(dst->name, sizeof(dst->name), slot.displayName);
        }
        if (out_change_gen) {
            *out_change_gen = mgr->change_gen;
        }
        pthread_mutex_unlock(&mgr->mu);
        return n;
    }
}

size_t xb_macos_gamepad_drain_hotplug(
    XbMacosGamepadManager *mgr,
    XbGamepadHotplugEvent *out_events,
    size_t max_count
) {
    if (!mgr || !out_events || max_count == 0) {
        return 0;
    }
    pthread_mutex_lock(&mgr->mu);
    size_t n = mgr->hotplug_len;
    if (n > max_count) {
        n = max_count;
    }
    if (n > 0) {
        memcpy(out_events, mgr->hotplug_q, n * sizeof(XbGamepadHotplugEvent));
        size_t rem = mgr->hotplug_len - n;
        if (rem > 0) {
            memmove(mgr->hotplug_q, &mgr->hotplug_q[n], rem * sizeof(XbGamepadHotplugEvent));
        }
        mgr->hotplug_len = rem;
    }
    pthread_mutex_unlock(&mgr->mu);
    return n;
}

void xb_macos_gamepad_stop_rumble(XbMacosGamepadManager *mgr) {
    if (!mgr) {
        return;
    }
    NSArray<XbGamepadSlotObj *> *snapshot_slots = nil;
    pthread_mutex_lock(&mgr->mu);
    snapshot_slots = [mgr->slots copy];
    pthread_mutex_unlock(&mgr->mu);

    if (snapshot_slots.count == 0) {
        return;
    }
    dispatch_async(mgr->haptic_queue, ^{
        @autoreleasepool {
            for (XbGamepadSlotObj *slot in snapshot_slots) {
                stop_slot_all_haptics(slot, NO);
            }
        }
    });
}

void xb_macos_gamepad_rumble(
    XbMacosGamepadManager *mgr,
    uint32_t target_id,
    float left_handle,
    float right_handle,
    float left_trigger,
    float right_trigger,
    uint32_t duration_ms
) {
    if (!mgr) {
        return;
    }
    if (left_handle <= 0.001f && right_handle <= 0.001f &&
        left_trigger <= 0.001f && right_trigger <= 0.001f) {
        xb_macos_gamepad_stop_rumble(mgr);
        return;
    }

    XbGamepadSlotObj *target = nil;
    pthread_mutex_lock(&mgr->mu);
    if (target_id != 0) {
        for (XbGamepadSlotObj *s in mgr->slots) {
            if (s.slotId == target_id) {
                target = s;
                break;
            }
        }
    }
    if (!target && mgr->slots.count > 0) {
        target = mgr->slots[0];
    }
    pthread_mutex_unlock(&mgr->mu);

    if (!target) {
        return;
    }
    double dur_sec = (double)duration_ms / 1000.0;
    if (dur_sec < 0.014) dur_sec = 0.014;
    if (dur_sec > 2.5) dur_sec = 2.5;

    dispatch_async(mgr->haptic_queue, ^{
        @autoreleasepool {
            ensure_slot_haptics_initialized(target);
            BOOL has_lt = (target.engines[XB_HAPTIC_LEFT_TRIGGER] != [NSNull null]);
            BOOL has_rt = (target.engines[XB_HAPTIC_RIGHT_TRIGGER] != [NSNull null]);
            BOOL has_rh = (target.engines[XB_HAPTIC_RIGHT_HANDLE] != [NSNull null]);

            float lh_eff = left_handle;
            float rh_eff = right_handle;
            if (!has_lt && left_trigger > 0.001f) {
                float mixed = left_trigger * 0.85f;
                if (mixed > lh_eff) lh_eff = mixed;
            }
            if (!has_rt && right_trigger > 0.001f) {
                float mixed = right_trigger * 0.85f;
                if (mixed > rh_eff) rh_eff = mixed;
            }
            if (!has_rh && rh_eff > lh_eff) {
                lh_eff = rh_eff;
            }

            play_slot_channel(target, XB_HAPTIC_LEFT_HANDLE, lh_eff, 0.25f, dur_sec);
            play_slot_channel(target, XB_HAPTIC_RIGHT_HANDLE, rh_eff, 0.85f, dur_sec);
            if (has_lt) {
                play_slot_channel(target, XB_HAPTIC_LEFT_TRIGGER, left_trigger, 0.65f, dur_sec);
            }
            if (has_rt) {
                play_slot_channel(target, XB_HAPTIC_RIGHT_TRIGGER, right_trigger, 0.65f, dur_sec);
            }
        }
    });
}

#endif /* __APPLE__ */
