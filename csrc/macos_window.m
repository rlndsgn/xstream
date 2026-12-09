#include "macos_window.h"

#if defined(__APPLE__)

#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XB_WIN_EVENT_QUEUE_CAP 256
#define XB_CURSOR_AUTOHIDE_MS  2500ULL

// Standard macOS virtual keycodes (matching Carbon HIToolbox Events.h, zero Carbon framework link needed)
enum {
    kVK_ANSI_A = 0x00,
    kVK_ANSI_S = 0x01,
    kVK_ANSI_D = 0x02,
    kVK_ANSI_F = 0x03,
    kVK_ANSI_G = 0x05,
    kVK_ANSI_X = 0x07,
    kVK_ANSI_Q = 0x0C,
    kVK_ANSI_W = 0x0D,
    kVK_ANSI_E = 0x0E,
    kVK_ANSI_Y = 0x10,
    kVK_ANSI_1 = 0x12,
    kVK_ANSI_2 = 0x13,
    kVK_ANSI_3 = 0x14,
    kVK_ANSI_I = 0x22,
    kVK_ANSI_P = 0x23,
    kVK_Return = 0x24,
    kVK_ANSI_L = 0x25,
    kVK_ANSI_J = 0x26,
    kVK_ANSI_K = 0x28,
    kVK_ANSI_M = 0x2E,
    kVK_Tab = 0x30,
    kVK_Space = 0x31,
    kVK_ANSI_Grave = 0x32,
    kVK_Delete = 0x33,
    kVK_Escape = 0x35,
    kVK_F5 = 0x60,
    kVK_F3 = 0x63,
    kVK_F11 = 0x67,
    kVK_F1 = 0x7A,
    kVK_LeftArrow = 0x7B,
    kVK_RightArrow = 0x7C,
    kVK_DownArrow = 0x7D,
    kVK_UpArrow = 0x7E,
    kVK_ANSI_KeypadEnter = 0x4C,
    kVK_ForwardDelete = 0x75
};

static int32_t translate_macos_keycode(unsigned short vk) {
    switch (vk) {
        case kVK_UpArrow: return XB_KEY_UP;
        case kVK_DownArrow: return XB_KEY_DOWN;
        case kVK_LeftArrow: return XB_KEY_LEFT;
        case kVK_RightArrow: return XB_KEY_RIGHT;
        case kVK_ANSI_W: return XB_KEY_W;
        case kVK_ANSI_A: return XB_KEY_A;
        case kVK_ANSI_S: return XB_KEY_S;
        case kVK_ANSI_D: return XB_KEY_D;
        case kVK_ANSI_I: return XB_KEY_I;
        case kVK_ANSI_J: return XB_KEY_J;
        case kVK_ANSI_K: return XB_KEY_K;
        case kVK_ANSI_L: return XB_KEY_L;
        case kVK_Return:
        case kVK_ANSI_KeypadEnter: return XB_KEY_RETURN;
        case kVK_Space: return XB_KEY_SPACE;
        case kVK_Escape: return XB_KEY_ESCAPE;
        case kVK_Delete:
        case kVK_ForwardDelete: return XB_KEY_BACKSPACE;
        case kVK_ANSI_X: return XB_KEY_X;
        case kVK_ANSI_Y: return XB_KEY_Y;
        case kVK_ANSI_Q: return XB_KEY_Q;
        case kVK_ANSI_E: return XB_KEY_E;
        case kVK_ANSI_1: return XB_KEY_1;
        case kVK_ANSI_2: return XB_KEY_2;
        case kVK_ANSI_3: return XB_KEY_3;
        case kVK_ANSI_P: return XB_KEY_P;
        case kVK_ANSI_G: return XB_KEY_G;
        case kVK_Tab: return XB_KEY_TAB;
        case kVK_ANSI_M: return XB_KEY_M;
        case kVK_ANSI_F: return XB_KEY_F;
        case kVK_ANSI_Grave: return XB_KEY_BACKQUOTE;
        case kVK_F1: return XB_KEY_F1;
        case kVK_F3: return XB_KEY_F3;
        case kVK_F5: return XB_KEY_F5;
        case kVK_F11: return XB_KEY_F11;
        default: return XB_KEY_UNKNOWN;
    }
}

static uint32_t translate_mods(NSEventModifierFlags flags) {
    uint32_t m = 0;
    if (flags & NSEventModifierFlagControl) m |= XB_KEYMOD_CTRL;
    if (flags & NSEventModifierFlagCommand) m |= XB_KEYMOD_CMD;
    return m;
}

@class XbWindowDelegate;
@class XbMetalContentView;

struct XbMacosWindow {
    NSWindow *window;
    XbMetalContentView *view;
    XbWindowDelegate *delegate;
    CAMetalLayer *metal_layer;
    BOOL is_fullscreen;
    BOOL cursor_autohide_enabled;
    BOOL cursor_hidden;
    uint64_t last_mouse_activity_ms;

    XbWinEvent events[XB_WIN_EVENT_QUEUE_CAP];
    size_t event_head;
    size_t event_count;

    XbLiveResizeCallback live_resize_cb;
    void *live_resize_userdata;
};

static uint64_t win_monotonic_ms(void) {
    static mach_timebase_info_data_t tb = { 0, 0 };
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    uint64_t t = mach_absolute_time();
    return (t * tb.numer / tb.denom) / 1000000ULL;
}

static void set_cursor_hidden(XbMacosWindow *win, BOOL hide) {
    if (!win) {
        return;
    }
    if (hide && !win->cursor_hidden) {
        [NSCursor hide];
        win->cursor_hidden = YES;
    } else if (!hide && win->cursor_hidden) {
        [NSCursor unhide];
        win->cursor_hidden = NO;
    }
}

static void note_mouse_activity(XbMacosWindow *win) {
    if (!win) {
        return;
    }
    win->last_mouse_activity_ms = win_monotonic_ms();
    set_cursor_hidden(win, NO);
}

static BOOL is_mouse_activity_event(NSEventType type) {
    switch (type) {
        case NSEventTypeMouseMoved:
        case NSEventTypeLeftMouseDown:
        case NSEventTypeRightMouseDown:
        case NSEventTypeOtherMouseDown:
        case NSEventTypeLeftMouseDragged:
        case NSEventTypeRightMouseDragged:
        case NSEventTypeOtherMouseDragged:
        case NSEventTypeScrollWheel:
            return YES;
        default:
            return NO;
    }
}

static void update_cursor_autohide(XbMacosWindow *win) {
    if (!win || !win->window || !win->view) {
        return;
    }
    if (!win->cursor_autohide_enabled || !win->window.isKeyWindow || win->window.isMiniaturized) {
        set_cursor_hidden(win, NO);
        return;
    }
    NSView *content_view = win->window.contentView;
    if (!content_view) {
        set_cursor_hidden(win, NO);
        return;
    }
    NSPoint screen_pt = [NSEvent mouseLocation];
    NSPoint win_pt = [win->window convertPointFromScreen:screen_pt];
    NSPoint view_pt = [content_view convertPoint:win_pt fromView:nil];
    BOOL inside = NSPointInRect(view_pt, content_view.bounds);
    if (!inside) {
        set_cursor_hidden(win, NO);
        return;
    }
    uint64_t now_ms = win_monotonic_ms();
    if (now_ms - win->last_mouse_activity_ms >= XB_CURSOR_AUTOHIDE_MS) {
        set_cursor_hidden(win, YES);
    }
}

static XbMacosWindow *g_active_window = NULL;

static void push_win_event(XbMacosWindow *win, XbWinEvent ev) {
    if (!win) {
        return;
    }
    if (win->event_count >= XB_WIN_EVENT_QUEUE_CAP) {
        // Drop oldest event to stay bounded
        win->event_head = (win->event_head + 1) % XB_WIN_EVENT_QUEUE_CAP;
        win->event_count--;
    }
    size_t tail = (win->event_head + win->event_count) % XB_WIN_EVENT_QUEUE_CAP;
    win->events[tail] = ev;
    win->event_count++;
}

static void push_simple_event(XbMacosWindow *win, XbWinEventKind kind) {
    XbWinEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = (int32_t)kind;
    push_win_event(win, ev);
}

@interface XbAppMenuTarget : NSObject
@end

@implementation XbAppMenuTarget
- (void)onMenuQuit:(id)sender {
    (void)sender;
    if (g_active_window) {
        push_simple_event(g_active_window, XB_WIN_EVENT_QUIT);
    }
}
- (void)onMenuToggleFullscreen:(id)sender {
    (void)sender;
    if (g_active_window && g_active_window->window) {
        [g_active_window->window toggleFullScreen:nil];
    }
}
@end

static XbAppMenuTarget *g_menu_target = nil;
static BOOL g_app_initialized = NO;

static void ensure_nsapp_initialized(void) {
    if (g_app_initialized) {
        return;
    }
    g_app_initialized = YES;

    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

    g_menu_target = [[XbAppMenuTarget alloc] init];

    NSMenu *menubar = [[NSMenu alloc] init];

    // App menu ("xStream")
    NSMenuItem *app_menu_item = [[NSMenuItem alloc] init];
    [menubar addItem:app_menu_item];
    NSMenu *app_menu = [[NSMenu alloc] initWithTitle:@"xStream"];

    NSMenuItem *hide_item = [[NSMenuItem alloc] initWithTitle:@"Hide xStream"
                                                       action:@selector(hide:)
                                                keyEquivalent:@"h"];
    [app_menu addItem:hide_item];
    [app_menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *quit_item = [[NSMenuItem alloc] initWithTitle:@"Quit xStream"
                                                       action:@selector(onMenuQuit:)
                                                keyEquivalent:@"q"];
    quit_item.target = g_menu_target;
    [app_menu addItem:quit_item];
    app_menu_item.submenu = app_menu;

    // Window menu
    NSMenuItem *win_menu_item = [[NSMenuItem alloc] init];
    [menubar addItem:win_menu_item];
    NSMenu *win_menu = [[NSMenu alloc] initWithTitle:@"Window"];
    NSMenuItem *min_item = [[NSMenuItem alloc] initWithTitle:@"Minimize"
                                                      action:@selector(performMiniaturize:)
                                               keyEquivalent:@"m"];
    [win_menu addItem:min_item];
    NSMenuItem *fs_item = [[NSMenuItem alloc] initWithTitle:@"Toggle Full Screen"
                                                     action:@selector(onMenuToggleFullscreen:)
                                              keyEquivalent:@"f"];
    fs_item.target = g_menu_target;
    [win_menu addItem:fs_item];
    win_menu_item.submenu = win_menu;

    [NSApp setMainMenu:menubar];
    [NSApp finishLaunching];
}

@interface XbMetalContentView : NSView
@property (nonatomic, assign) XbMacosWindow *owner;
@property (nonatomic, strong) CAMetalLayer *metalLayer;
- (void)syncMetalDrawableScale;
@end

@implementation XbMetalContentView

- (instancetype)initWithFrame:(NSRect)frameRect owner:(XbMacosWindow *)owner {
    self = [super initWithFrame:frameRect];
    if (self) {
        _owner = owner;
        self.wantsLayer = YES;
        self.layerContentsRedrawPolicy = NSViewLayerContentsRedrawDuringViewResize;
    }
    return self;
}

- (CALayer *)makeBackingLayer {
    CAMetalLayer *layer = [CAMetalLayer layer];
    self.metalLayer = layer;
    return layer;
}

- (BOOL)wantsUpdateLayer {
    return YES;
}

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (BOOL)canBecomeKeyView {
    return YES;
}

- (void)syncMetalDrawableScale {
    if (!self.metalLayer) {
        return;
    }
    CGFloat scale = self.window ? self.window.backingScaleFactor : 2.0;
    if (scale <= 0.0) scale = 1.0;
    self.metalLayer.contentsScale = scale;
    NSSize px = [self convertSizeToBacking:self.bounds.size];
    if (px.width >= 1.0 && px.height >= 1.0) {
        self.metalLayer.drawableSize = CGSizeMake(px.width, px.height);
    }
}

- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    [self syncMetalDrawableScale];
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    [self syncMetalDrawableScale];
}

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    [self syncMetalDrawableScale];
}

- (BOOL)performKeyEquivalent:(NSEvent *)event {
    NSEventModifierFlags flags = event.modifierFlags;
    if (flags & NSEventModifierFlagCommand) {
        int32_t key = translate_macos_keycode(event.keyCode);
        if (key == XB_KEY_Q) {
            push_simple_event(self.owner, XB_WIN_EVENT_QUIT);
            return YES;
        }
        if (key == XB_KEY_F) {
            XbWinEvent ev;
            memset(&ev, 0, sizeof(ev));
            ev.kind = XB_WIN_EVENT_KEY_DOWN;
            ev.key = XB_KEY_F;
            ev.mods = translate_mods(flags);
            ev.repeat = event.isARepeat ? 1 : 0;
            push_win_event(self.owner, ev);
            return YES;
        }
    }
    return [super performKeyEquivalent:event];
}

- (void)keyDown:(NSEvent *)event {
    int32_t key = translate_macos_keycode(event.keyCode);
    uint32_t ch = 0;
    NSString *chars = event.characters;
    if (chars && chars.length > 0) {
        unichar u = [chars characterAtIndex:0];
        if (u >= 32 && u <= 126) {
            ch = (uint32_t)u;
        }
    }
    if (key != XB_KEY_UNKNOWN || ch != 0) {
        XbWinEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.kind = XB_WIN_EVENT_KEY_DOWN;
        ev.key = key;
        ev.mods = translate_mods(event.modifierFlags);
        ev.repeat = event.isARepeat ? 1 : 0;
        ev.char_code = ch;
        push_win_event(self.owner, ev);
    }
    // Intentionally do NOT call [super keyDown:] to prevent macOS NSBeep on game keys!
}

- (void)pushNormalizedMouseEvent:(NSEvent *)event kind:(XbWinEventKind)kind {
    if (!self.owner) {
        return;
    }
    NSRect b = self.bounds;
    if (b.size.width <= 1.0 || b.size.height <= 1.0) {
        return;
    }
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    double nx = pt.x / b.size.width;
    double ny = 1.0 - (pt.y / b.size.height); // top-down normalized 0..1
    if (nx < 0.0) nx = 0.0;
    if (nx > 1.0) nx = 1.0;
    if (ny < 0.0) ny = 0.0;
    if (ny > 1.0) ny = 1.0;
    XbWinEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = (int32_t)kind;
    ev.width = (uint32_t)(nx * 10000.0 + 0.5);
    ev.height = (uint32_t)(ny * 10000.0 + 0.5);
    push_win_event(self.owner, ev);
}

- (void)mouseMoved:(NSEvent *)event {
    [self pushNormalizedMouseEvent:event kind:XB_WIN_EVENT_MOUSE_MOVE];
}

- (void)mouseDown:(NSEvent *)event {
    [self pushNormalizedMouseEvent:event kind:XB_WIN_EVENT_MOUSE_DOWN];
}

- (void)scrollWheel:(NSEvent *)event {
    if (!self.owner) {
        return;
    }
    double dy = event.scrollingDeltaY;
    if (dy == 0.0) {
        return;
    }
    XbWinEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = XB_WIN_EVENT_SCROLL;
    ev.key = (int32_t)(dy > 0.0 ? 1 : -1);
    push_win_event(self.owner, ev);
}

- (void)keyUp:(NSEvent *)event {
    int32_t key = translate_macos_keycode(event.keyCode);
    if (key != XB_KEY_UNKNOWN) {
        XbWinEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.kind = XB_WIN_EVENT_KEY_UP;
        ev.key = key;
        ev.mods = translate_mods(event.modifierFlags);
        ev.repeat = 0;
        push_win_event(self.owner, ev);
    }
}

@end

@interface XbWindowDelegate : NSObject <NSWindowDelegate>
@property (nonatomic, assign) XbMacosWindow *owner;
@end

@implementation XbWindowDelegate

- (BOOL)windowShouldClose:(NSWindow *)sender {
    (void)sender;
    push_simple_event(self.owner, XB_WIN_EVENT_CLOSE);
    // Let Rust shut down WebRTC/Xbox cleanly before destroying the NSWindow
    return NO;
}

- (void)windowDidBecomeKey:(NSNotification *)notification {
    (void)notification;
    push_simple_event(self.owner, XB_WIN_EVENT_FOCUS_GAINED);
}

- (void)windowDidResignKey:(NSNotification *)notification {
    (void)notification;
    set_cursor_hidden(self.owner, NO);
    push_simple_event(self.owner, XB_WIN_EVENT_FOCUS_LOST);
}

- (void)windowDidMiniaturize:(NSNotification *)notification {
    (void)notification;
    set_cursor_hidden(self.owner, NO);
    push_simple_event(self.owner, XB_WIN_EVENT_MINIMIZED);
}

- (void)windowDidDeminiaturize:(NSNotification *)notification {
    (void)notification;
    if (self.owner && self.owner->window && self.owner->window.isKeyWindow) {
        push_simple_event(self.owner, XB_WIN_EVENT_FOCUS_GAINED);
    }
}

- (void)windowDidResize:(NSNotification *)notification {
    (void)notification;
    if (!self.owner || !self.owner->view) {
        return;
    }
    [self.owner->view syncMetalDrawableScale];
    uint32_t w = 0, h = 0;
    xb_macos_window_get_drawable_size(self.owner, &w, &h);
    XbWinEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = XB_WIN_EVENT_RESIZED;
    ev.width = w;
    ev.height = h;
    push_win_event(self.owner, ev);
    if (self.owner->live_resize_cb != NULL && w > 0 && h > 0) {
        self.owner->live_resize_cb(w, h, self.owner->live_resize_userdata);
    }
}

- (void)windowDidChangeBackingProperties:(NSNotification *)notification {
    (void)notification;
    if (self.owner && self.owner->view) {
        [self.owner->view syncMetalDrawableScale];
        uint32_t w = 0, h = 0;
        xb_macos_window_get_drawable_size(self.owner, &w, &h);
        XbWinEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.kind = XB_WIN_EVENT_RESIZED;
        ev.width = w;
        ev.height = h;
        push_win_event(self.owner, ev);
    }
}

- (void)windowDidEnterFullScreen:(NSNotification *)notification {
    (void)notification;
    if (self.owner) {
        self.owner->is_fullscreen = YES;
    }
}

- (void)windowDidExitFullScreen:(NSNotification *)notification {
    (void)notification;
    if (self.owner) {
        self.owner->is_fullscreen = NO;
    }
}

@end

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown AppKit error");
    }
}

XbMacosWindow *xb_macos_window_create(
    const char *title_utf8,
    uint32_t width,
    uint32_t height,
    int32_t fullscreen,
    char *err_buf,
    size_t err_buf_len
) {
    @autoreleasepool {
        ensure_nsapp_initialized();

        XbMacosWindow *win = (XbMacosWindow *)calloc(1, sizeof(XbMacosWindow));
        if (!win) {
            set_err(err_buf, err_buf_len, "Out of memory allocating XbMacosWindow");
            return NULL;
        }

        NSRect rect = NSMakeRect(0.0, 0.0, (CGFloat)(width > 0 ? width : 1280), (CGFloat)(height > 0 ? height : 720));
        NSWindowStyleMask style =
            NSWindowStyleMaskTitled |
            NSWindowStyleMaskClosable |
            NSWindowStyleMaskMiniaturizable |
            NSWindowStyleMaskResizable;

        NSWindow *nswin = [[NSWindow alloc] initWithContentRect:rect
                                                      styleMask:style
                                                        backing:NSBackingStoreBuffered
                                                          defer:NO];
        if (!nswin) {
            free(win);
            set_err(err_buf, err_buf_len, "Failed to create NSWindow");
            return NULL;
        }

        NSString *title = title_utf8 ? [NSString stringWithUTF8String:title_utf8] : @"xStream";
        nswin.title = title ?: @"xStream";
        nswin.backgroundColor = [NSColor colorWithRed:0.031 green:0.043 blue:0.055 alpha:1.0];
        nswin.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;
        nswin.releasedWhenClosed = NO;
        nswin.acceptsMouseMovedEvents = YES;

        XbMetalContentView *view = [[XbMetalContentView alloc] initWithFrame:rect owner:win];
        nswin.contentView = view;
        [nswin makeFirstResponder:view];

        XbWindowDelegate *delegate = [[XbWindowDelegate alloc] init];
        delegate.owner = win;
        nswin.delegate = delegate;

        [nswin center];
        [view syncMetalDrawableScale];

        win->window = nswin;
        win->view = view;
        win->delegate = delegate;
        win->metal_layer = view.metalLayer;
        win->is_fullscreen = NO;
        win->cursor_autohide_enabled = YES;
        win->cursor_hidden = NO;
        win->last_mouse_activity_ms = win_monotonic_ms();
        g_active_window = win;

        [nswin makeKeyAndOrderFront:nil];
        if (@available(macOS 14.0, *)) {
            [NSApp activate];
        } else {
            [NSApp activateIgnoringOtherApps:YES];
        }
        [[NSRunningApplication currentApplication]
            activateWithOptions:NSApplicationActivateAllWindows];

        if (fullscreen) {
            [nswin toggleFullScreen:nil];
            win->is_fullscreen = YES;
        }

        return win;
    }
}

void xb_macos_window_destroy(XbMacosWindow *win) {
    if (!win) {
        return;
    }
    @autoreleasepool {
        set_cursor_hidden(win, NO);
        if (g_active_window == win) {
            g_active_window = NULL;
        }
        if (win->window) {
            win->window.delegate = nil;
            [win->window orderOut:nil];
            [win->window close];
            win->window = nil;
        }
        if (win->view) {
            win->view.owner = NULL;
            win->view = nil;
        }
        if (win->delegate) {
            win->delegate.owner = NULL;
            win->delegate = nil;
        }
        win->metal_layer = nil;
        free(win);
    }
}

void *xb_macos_window_get_metal_layer(XbMacosWindow *win) {
    if (!win || !win->metal_layer) {
        return NULL;
    }
    return (__bridge void *)win->metal_layer;
}

void xb_macos_window_get_drawable_size(XbMacosWindow *win, uint32_t *out_w, uint32_t *out_h) {
    uint32_t w = 1, h = 1;
    if (win && win->view) {
        NSSize px = [win->view convertSizeToBacking:win->view.bounds.size];
        if (px.width >= 1.0) w = (uint32_t)(px.width + 0.5);
        if (px.height >= 1.0) h = (uint32_t)(px.height + 0.5);
    }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
}

void xb_macos_window_set_live_resize_callback(
    XbMacosWindow *win,
    XbLiveResizeCallback cb,
    void *userdata
) {
    if (!win) {
        return;
    }
    win->live_resize_cb = cb;
    win->live_resize_userdata = userdata;
}

void xb_macos_window_set_title(XbMacosWindow *win, const char *title_utf8) {
    if (!win || !win->window || !title_utf8) {
        return;
    }
    @autoreleasepool {
        NSString *s = [NSString stringWithUTF8String:title_utf8];
        if (s) {
            win->window.title = s;
        }
    }
}

int32_t xb_macos_window_toggle_fullscreen(XbMacosWindow *win) {
    if (!win || !win->window) {
        return 0;
    }
    @autoreleasepool {
        [win->window toggleFullScreen:nil];
        win->is_fullscreen = !win->is_fullscreen;
        return win->is_fullscreen ? 1 : 0;
    }
}

static size_t drain_queue(XbMacosWindow *win, XbWinEvent *out_events, size_t max_events) {
    if (!win || !out_events || max_events == 0) {
        return 0;
    }
    size_t n = 0;
    while (n < max_events && win->event_count > 0) {
        out_events[n++] = win->events[win->event_head];
        win->event_head = (win->event_head + 1) % XB_WIN_EVENT_QUEUE_CAP;
        win->event_count--;
    }
    return n;
}

static void pump_nsapp_nonblocking(XbMacosWindow *win) {
    // Service CFRunLoop sources/XPC (including Apple gamecontrollerd HID updates) with zero wait
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, true);
    for (;;) {
        NSEvent *ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                         untilDate:[NSDate distantPast]
                                            inMode:NSDefaultRunLoopMode
                                           dequeue:YES];
        if (!ev) {
            break;
        }
        if (is_mouse_activity_event(ev.type)) {
            note_mouse_activity(win);
        }
        if (ev.type != NSEventTypeApplicationDefined) {
            [NSApp sendEvent:ev];
        }
    }
    [NSApp updateWindows];
    update_cursor_autohide(win);
}

size_t xb_macos_window_poll_events(
    XbMacosWindow *win,
    XbWinEvent *out_events,
    size_t max_events
) {
    if (!win) {
        return 0;
    }
    @autoreleasepool {
        pump_nsapp_nonblocking(win);
        return drain_queue(win, out_events, max_events);
    }
}

size_t xb_macos_window_wait_events(
    XbMacosWindow *win,
    uint32_t timeout_ms,
    XbWinEvent *out_events,
    size_t max_events
) {
    if (!win) {
        return 0;
    }
    @autoreleasepool {
        if (win->event_count == 0) {
            NSDate *deadline = (timeout_ms == 0)
                ? [NSDate distantPast]
                : [NSDate dateWithTimeIntervalSinceNow:((double)timeout_ms / 1000.0)];
            NSEvent *first = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                untilDate:deadline
                                                   inMode:NSDefaultRunLoopMode
                                                  dequeue:YES];
            if (first) {
                if (is_mouse_activity_event(first.type)) {
                    note_mouse_activity(win);
                }
                if (first.type == NSEventTypeApplicationDefined) {
                    push_simple_event(win, XB_WIN_EVENT_WAKE);
                } else {
                    [NSApp sendEvent:first];
                }
            }
        }
        pump_nsapp_nonblocking(win);
        return drain_queue(win, out_events, max_events);
    }
}

void xb_macos_window_set_cursor_auto_hide(XbMacosWindow *win, int32_t enabled) {
    if (!win) {
        return;
    }
    win->cursor_autohide_enabled = (enabled != 0) ? YES : NO;
    if (!win->cursor_autohide_enabled) {
        set_cursor_hidden(win, NO);
    } else {
        win->last_mouse_activity_ms = win_monotonic_ms();
    }
}

void xb_macos_window_wake(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            if (!NSApp) {
                return;
            }
            NSEvent *wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                               location:NSMakePoint(0.0, 0.0)
                                          modifierFlags:0
                                              timestamp:0.0
                                           windowNumber:0
                                                context:nil
                                                subtype:0
                                                  data1:0
                                                  data2:0];
            if (wake) {
                [NSApp postEvent:wake atStart:YES];
            }
        }
    });
}

#endif /* __APPLE__ */
