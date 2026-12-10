//! Native Android / Meta Quest 3 input, Quest Touch pointer, dual-motor rumble, and VR keyboard backend.
//!
//! Zero SDL2 dependency: receives gamepad (`MotionEvent`/`KeyEvent`), Bluetooth keyboard, Quest
//! laser pointer (`ACTION_HOVER_MOVE`/`ACTION_DOWN`/`ACTION_SCROLL`), and Horizon OS floating VR
//! keyboard (`InputMethodManager`) events directly from `XStreamActivity.kt` via `csrc/android_jni.c`.

use super::{
    AppAction, MenuNav, MenuNavTracker, PadRawState, QUICK_MENU_HOLD_MS, merge_pad_states,
    pick_stronger_axis,
};
use crate::protocol::input::{GamepadButtons, GamepadInputFrame, VibrationReport};
use crate::render::vulkan_android::{
    KEYMOD_CMD, KEYMOD_CTRL, RawAndroidWinEvent, WIN_EVENT_CLOSE, WIN_EVENT_FOCUS_GAINED,
    WIN_EVENT_FOCUS_LOST, WIN_EVENT_KEY_DOWN, WIN_EVENT_KEY_UP, WIN_EVENT_MOUSE_DOWN,
    WIN_EVENT_MOUSE_MOVE, WIN_EVENT_QUIT, WIN_EVENT_RESIZED, WIN_EVENT_SCROLL,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, c_char};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tracing::info;

// Keycode constants matching macos_gc.rs verbatim so play.rs & gui_prompt.rs share one unified path
pub const KEY_UP: i32 = 1;
pub const KEY_DOWN: i32 = 2;
pub const KEY_LEFT: i32 = 3;
pub const KEY_RIGHT: i32 = 4;
pub const KEY_W: i32 = 5;
pub const KEY_A: i32 = 6;
pub const KEY_S: i32 = 7;
pub const KEY_D: i32 = 8;
pub const KEY_I: i32 = 9;
pub const KEY_J: i32 = 10;
pub const KEY_K: i32 = 11;
pub const KEY_L: i32 = 12;
pub const KEY_RETURN: i32 = 13;
pub const KEY_SPACE: i32 = 14;
pub const KEY_ESCAPE: i32 = 15;
pub const KEY_BACKSPACE: i32 = 16;
pub const KEY_X: i32 = 17;
pub const KEY_Y: i32 = 18;
pub const KEY_Q: i32 = 19;
pub const KEY_E: i32 = 20;
pub const KEY_1: i32 = 21;
pub const KEY_3: i32 = 22;
pub const KEY_P: i32 = 23;
pub const KEY_G: i32 = 24;
pub const KEY_TAB: i32 = 25;
pub const KEY_M: i32 = 26;
pub const KEY_F: i32 = 27;
pub const KEY_BACKQUOTE: i32 = 28;
pub const KEY_F3: i32 = 29;
pub const KEY_F5: i32 = 30;
pub const KEY_F11: i32 = 31;
pub const KEY_2: i32 = 32;
pub const KEY_F1: i32 = 33;

unsafe extern "C" {
    fn xb_android_rumble(left: f32, right: f32, duration_ms: u32);
    fn xb_android_stop_rumble();
    fn xb_android_set_keyboard_visible(visible: i32);
}

pub fn set_virtual_keyboard_visible(visible: bool) {
    unsafe { xb_android_set_keyboard_visible(i32::from(visible)) };
}

#[derive(Debug, Clone)]
struct AndroidPadSlot {
    id: i32,
    name: String,
    key_buttons: GamepadButtons,
    hat_buttons: GamepadButtons,
    lx: f32,
    ly: f32,
    rx: f32,
    ry: f32,
    lt: f32,
    rt: f32,
}

impl AndroidPadSlot {
    fn to_raw_state(&self) -> PadRawState {
        PadRawState {
            buttons: self.key_buttons.union(self.hat_buttons),
            lx: self.lx,
            ly: self.ly,
            rx: self.rx,
            ry: self.ry,
            lt: self.lt,
            rt: self.rt,
        }
    }
}

struct SharedState {
    win_events: VecDeque<RawAndroidWinEvent>,
    pads: HashMap<i32, AndroidPadSlot>,
    change_gen: u64,
    wake_seq: u64,
    pending_logs: Vec<String>,
    wake_cb: Option<Arc<dyn Fn() + Send + Sync>>,
}

struct InputHub {
    state: Mutex<SharedState>,
    cvar: Condvar,
}

fn hub() -> &'static InputHub {
    static HUB: OnceLock<InputHub> = OnceLock::new();
    HUB.get_or_init(|| InputHub {
        state: Mutex::new(SharedState {
            win_events: VecDeque::with_capacity(64),
            pads: HashMap::new(),
            change_gen: 0,
            wake_seq: 0,
            pending_logs: Vec::new(),
            wake_cb: None,
        }),
        cvar: Condvar::new(),
    })
}

pub fn wake_window_events() {
    let h = hub();
    if let Ok(mut g) = h.state.lock() {
        g.wake_seq = g.wake_seq.wrapping_add(1);
    }
    h.cvar.notify_all();
}

pub fn poll_window_events(out: &mut Vec<RawAndroidWinEvent>) {
    out.clear();
    if let Ok(mut g) = hub().state.lock() {
        while let Some(ev) = g.win_events.pop_front() {
            out.push(ev);
        }
    }
}

pub fn wait_window_events(timeout_ms: u32, out: &mut Vec<RawAndroidWinEvent>) {
    out.clear();
    let h = hub();
    let Ok(mut g) = h.state.lock() else {
        return;
    };
    if g.win_events.is_empty() {
        let start_seq = g.wake_seq;
        let dur = Duration::from_millis(u64::from(timeout_ms));
        let (guard, _) = h
            .cvar
            .wait_timeout_while(g, dur, |s| s.win_events.is_empty() && s.wake_seq == start_seq)
            .unwrap_or_else(|e| e.into_inner());
        g = guard;
    }
    while let Some(ev) = g.win_events.pop_front() {
        out.push(ev);
    }
}

fn c_str_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn map_android_gamepad_button(keycode: i32, is_gamepad: bool) -> Option<GamepadButtons> {
    match keycode {
        96 => Some(GamepadButtons::A),               // KEYCODE_BUTTON_A
        97 => Some(GamepadButtons::B),               // KEYCODE_BUTTON_B
        4 if is_gamepad => Some(GamepadButtons::B),  // KEYCODE_BACK on Bluetooth gamepads
        99 => Some(GamepadButtons::X),               // KEYCODE_BUTTON_X
        100 => Some(GamepadButtons::Y),              // KEYCODE_BUTTON_Y
        102 => Some(GamepadButtons::LEFT_SHOULDER),  // KEYCODE_BUTTON_L1
        103 => Some(GamepadButtons::RIGHT_SHOULDER), // KEYCODE_BUTTON_R1
        106 => Some(GamepadButtons::LEFT_THUMB),     // KEYCODE_BUTTON_THUMBL
        107 => Some(GamepadButtons::RIGHT_THUMB),    // KEYCODE_BUTTON_THUMBR
        108 => Some(GamepadButtons::MENU),           // KEYCODE_BUTTON_START
        109 => Some(GamepadButtons::VIEW),           // KEYCODE_BUTTON_SELECT
        110 => Some(GamepadButtons::NEXUS),          // KEYCODE_BUTTON_MODE (Xbox Guide / PS)
        19 if is_gamepad => Some(GamepadButtons::DPAD_UP),
        20 if is_gamepad => Some(GamepadButtons::DPAD_DOWN),
        21 if is_gamepad => Some(GamepadButtons::DPAD_LEFT),
        22 if is_gamepad => Some(GamepadButtons::DPAD_RIGHT),
        23 if is_gamepad => Some(GamepadButtons::A), // KEYCODE_DPAD_CENTER
        _ => None,
    }
}

fn map_android_keyboard_code(keycode: i32) -> i32 {
    match keycode {
        19 => KEY_UP,         // DPAD_UP
        20 => KEY_DOWN,       // DPAD_DOWN
        21 => KEY_LEFT,       // DPAD_LEFT
        22 => KEY_RIGHT,      // DPAD_RIGHT
        51 => KEY_W,          // W
        29 => KEY_A,          // A
        47 => KEY_S,          // S
        32 => KEY_D,          // D
        37 => KEY_I,          // I
        38 => KEY_J,          // J
        39 => KEY_K,          // K
        40 => KEY_L,          // L
        66 | 160 => KEY_RETURN, // ENTER / NUMPAD_ENTER
        62 => KEY_SPACE,      // SPACE
        111 | 4 => KEY_ESCAPE, // ESCAPE / BACK
        67 => KEY_BACKSPACE,  // DEL
        52 => KEY_X,          // X
        53 => KEY_Y,          // Y
        45 => KEY_Q,          // Q
        33 => KEY_E,          // E
        8 => KEY_1,           // 1
        9 => KEY_2,           // 2
        10 => KEY_3,          // 3
        44 => KEY_P,          // P
        35 => KEY_G,          // G
        61 => KEY_TAB,        // TAB
        41 => KEY_M,          // M
        34 => KEY_F,          // F
        68 => KEY_BACKQUOTE,  // GRAVE
        131 => KEY_F1,
        133 => KEY_F3,
        135 => KEY_F5,
        141 => KEY_F11,
        _ => 0,
    }
}

/* ==== extern "C" hooks called by csrc/android_jni.c ==== */

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_surface_changed(w: u32, h: u32, destroyed: i32) {
    let h_ref = hub();
    if let Ok(mut g) = h_ref.state.lock() {
        if destroyed == 0 && w > 0 && h > 0 {
            g.win_events.push_back(RawAndroidWinEvent {
                kind: WIN_EVENT_RESIZED,
                width: w,
                height: h,
                ..Default::default()
            });
        }
        g.wake_seq = g.wake_seq.wrapping_add(1);
    }
    h_ref.cvar.notify_all();
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_xr_mode_changed(_in_xr: i32) {
    let h_ref = hub();
    let cb = if let Ok(mut g) = h_ref.state.lock() {
        g.wake_seq = g.wake_seq.wrapping_add(1);
        g.wake_cb.clone()
    } else {
        None
    };
    h_ref.cvar.notify_all();
    if let Some(f) = cb {
        f();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_lifecycle(going_to_sleep: i32) {
    let sleeping = going_to_sleep != 0;
    crate::power::notify_android_lifecycle(sleeping);
    let h_ref = hub();
    let cb = if let Ok(mut g) = h_ref.state.lock() {
        g.win_events.push_back(RawAndroidWinEvent {
            kind: if sleeping {
                WIN_EVENT_FOCUS_LOST
            } else {
                WIN_EVENT_FOCUS_GAINED
            },
            ..Default::default()
        });
        g.wake_seq = g.wake_seq.wrapping_add(1);
        g.wake_cb.clone()
    } else {
        None
    };
    h_ref.cvar.notify_all();
    if let Some(f) = cb {
        f();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_quit() {
    let h_ref = hub();
    let cb = if let Ok(mut g) = h_ref.state.lock() {
        g.win_events.push_back(RawAndroidWinEvent {
            kind: WIN_EVENT_QUIT,
            ..Default::default()
        });
        g.wake_seq = g.wake_seq.wrapping_add(1);
        g.wake_cb.clone()
    } else {
        None
    };
    h_ref.cvar.notify_all();
    if let Some(f) = cb {
        f();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_key_event(
    device_id: i32,
    device_name: *const c_char,
    is_gamepad: i32,
    keycode: i32,
    is_down: i32,
    repeat: i32,
    unicode_char: u32,
) {
    let gp = is_gamepad != 0;
    let down = is_down != 0;
    let h_ref = hub();

    if let Some(btn) = map_android_gamepad_button(keycode, gp) {
        let cb = if let Ok(mut g) = h_ref.state.lock() {
            let is_new = !g.pads.contains_key(&device_id);
            let name_str = if is_new {
                let n = c_str_lossy(device_name);
                if n.is_empty() {
                    format!("Controller #{device_id}")
                } else {
                    n
                }
            } else {
                String::new()
            };
            if is_new {
                info!("[INPUT] Attached Android controller #{device_id}: {name_str}");
                g.pending_logs
                    .push(format!("attached id={device_id} name={name_str}"));
                g.pads.insert(
                    device_id,
                    AndroidPadSlot {
                        id: device_id,
                        name: name_str,
                        key_buttons: GamepadButtons::NONE,
                        hat_buttons: GamepadButtons::NONE,
                        lx: 0.0,
                        ly: 0.0,
                        rx: 0.0,
                        ry: 0.0,
                        lt: 0.0,
                        rt: 0.0,
                    },
                );
            }
            if let Some(slot) = g.pads.get_mut(&device_id) {
                if down {
                    slot.key_buttons = slot.key_buttons.union(btn);
                } else {
                    slot.key_buttons = GamepadButtons(slot.key_buttons.0 & !btn.0);
                }
            }
            g.change_gen = g.change_gen.wrapping_add(1);
            g.wake_seq = g.wake_seq.wrapping_add(1);
            g.wake_cb.clone()
        } else {
            None
        };
        h_ref.cvar.notify_all();
        if let Some(f) = cb {
            f();
        }
        return;
    }

    // Handle digital L2/R2 fallback for controllers that send keycodes instead of analog axes
    if gp && matches!(keycode, 104 | 105) {
        let cb = if let Ok(mut g) = h_ref.state.lock() {
            if let Some(slot) = g.pads.get_mut(&device_id) {
                let val = if down { 1.0 } else { 0.0 };
                if keycode == 104 {
                    slot.lt = val;
                } else {
                    slot.rt = val;
                }
                g.change_gen = g.change_gen.wrapping_add(1);
                g.wake_seq = g.wake_seq.wrapping_add(1);
            }
            g.wake_cb.clone()
        } else {
            None
        };
        h_ref.cvar.notify_all();
        if let Some(f) = cb {
            f();
        }
        return;
    }

    let mapped = map_android_keyboard_code(keycode);
    if mapped != 0 || (down && (32..=126).contains(&unicode_char)) {
        if let Ok(mut g) = h_ref.state.lock() {
            g.win_events.push_back(RawAndroidWinEvent {
                kind: if down {
                    WIN_EVENT_KEY_DOWN
                } else {
                    WIN_EVENT_KEY_UP
                },
                key: mapped,
                mods: 0,
                repeat,
                width: 0,
                height: 0,
                char_code: if down { unicode_char } else { 0 },
            });
            g.wake_seq = g.wake_seq.wrapping_add(1);
        }
        h_ref.cvar.notify_all();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_gamepad_axes(
    device_id: i32,
    device_name: *const c_char,
    lx: f32,
    ly: f32,
    rx: f32,
    ry: f32,
    lt: f32,
    rt: f32,
    hat_x: f32,
    hat_y: f32,
) {
    let h_ref = hub();
    let cb = if let Ok(mut g) = h_ref.state.lock() {
        if !g.pads.contains_key(&device_id) {
            let n = c_str_lossy(device_name);
            let name = if n.is_empty() {
                format!("Controller #{device_id}")
            } else {
                n
            };
            info!("[INPUT] Attached Android controller #{device_id}: {name}");
            g.pending_logs
                .push(format!("attached id={device_id} name={name}"));
            g.pads.insert(
                device_id,
                AndroidPadSlot {
                    id: device_id,
                    name,
                    key_buttons: GamepadButtons::NONE,
                    hat_buttons: GamepadButtons::NONE,
                    lx: 0.0,
                    ly: 0.0,
                    rx: 0.0,
                    ry: 0.0,
                    lt: 0.0,
                    rt: 0.0,
                },
            );
        }
        if let Some(slot) = g.pads.get_mut(&device_id) {
            slot.lx = lx.clamp(-1.0, 1.0);
            slot.ly = ly.clamp(-1.0, 1.0);
            slot.rx = rx.clamp(-1.0, 1.0);
            slot.ry = ry.clamp(-1.0, 1.0);
            slot.lt = lt.clamp(0.0, 1.0);
            slot.rt = rt.clamp(0.0, 1.0);

            let mut hat = GamepadButtons::NONE;
            if hat_x < -0.5 {
                hat = hat.union(GamepadButtons::DPAD_LEFT);
            } else if hat_x > 0.5 {
                hat = hat.union(GamepadButtons::DPAD_RIGHT);
            }
            if hat_y < -0.5 {
                hat = hat.union(GamepadButtons::DPAD_UP);
            } else if hat_y > 0.5 {
                hat = hat.union(GamepadButtons::DPAD_DOWN);
            }
            slot.hat_buttons = hat;
        }
        g.change_gen = g.change_gen.wrapping_add(1);
        g.wake_seq = g.wake_seq.wrapping_add(1);
        g.wake_cb.clone()
    } else {
        None
    };
    h_ref.cvar.notify_all();
    if let Some(f) = cb {
        f();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_pointer_event(
    kind: i32,
    norm_x: u32,
    norm_y: u32,
    scroll_y: i32,
) {
    let win_kind = match kind {
        1 => WIN_EVENT_MOUSE_MOVE,
        2 => WIN_EVENT_MOUSE_DOWN,
        3 => WIN_EVENT_SCROLL,
        _ => return,
    };
    let h_ref = hub();
    if let Ok(mut g) = h_ref.state.lock() {
        let ev = RawAndroidWinEvent {
            kind: win_kind,
            key: scroll_y,
            mods: 0,
            repeat: 0,
            width: norm_x.min(10_000),
            height: norm_y.min(10_000),
            char_code: 0,
        };
        // Coalesce rapid 72-90 Hz Quest laser hover events in-place so the queue never floods
        if win_kind == WIN_EVENT_MOUSE_MOVE
            && let Some(back) = g.win_events.back_mut()
            && back.kind == WIN_EVENT_MOUSE_MOVE
        {
            *back = ev;
        } else {
            g.win_events.push_back(ev);
        }
        g.wake_seq = g.wake_seq.wrapping_add(1);
    }
    h_ref.cvar.notify_all();
}

#[unsafe(no_mangle)]
pub extern "C" fn xb_android_rust_on_text_input(utf8_text: *const c_char) {
    let text = c_str_lossy(utf8_text);
    if text.is_empty() {
        return;
    }
    let h_ref = hub();
    if let Ok(mut g) = h_ref.state.lock() {
        for ch in text.chars() {
            let code = ch as u32;
            if (32..=126).contains(&code) {
                g.win_events.push_back(RawAndroidWinEvent {
                    kind: WIN_EVENT_KEY_DOWN,
                    key: 0,
                    char_code: code,
                    ..Default::default()
                });
            }
        }
        g.wake_seq = g.wake_seq.wrapping_add(1);
    }
    h_ref.cvar.notify_all();
}

/* ==== Public InputManager matching macos_gc::InputManager ==== */

pub struct InputManager {
    deadzone: f32,
    rumble_gain: f32,
    held_keys: HashSet<i32>,
    chord_pressed_at: Option<Instant>,
    chord_long_fired: bool,
    menu_nav: MenuNavTracker,
    last_pad_buttons: GamepadButtons,
    rumble_active: bool,
    last_change_gen: u64,
    cached_pads: Vec<AndroidPadSlot>,
    last_merged: GamepadInputFrame,
}

impl InputManager {
    pub fn new(deadzone: f32, rumble_gain: f32) -> Self {
        let mut mgr = Self {
            deadzone: deadzone.clamp(0.0, 0.45),
            rumble_gain: rumble_gain.clamp(0.0, 4.0),
            held_keys: HashSet::new(),
            chord_pressed_at: None,
            chord_long_fired: false,
            menu_nav: MenuNavTracker::default(),
            last_pad_buttons: GamepadButtons::NONE,
            rumble_active: false,
            last_change_gen: 0,
            cached_pads: Vec::new(),
            last_merged: GamepadInputFrame::neutral(0),
        };
        mgr.refresh_snapshot();
        mgr
    }

    pub fn set_wake_callback<F>(&mut self, cb: Option<F>)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if let Ok(mut g) = hub().state.lock() {
            g.wake_cb = cb.map(|f| Arc::new(f) as Arc<dyn Fn() + Send + Sync>);
        }
    }

    pub fn controller_name(&self) -> Option<String> {
        if self.cached_pads.is_empty() {
            return None;
        }
        if self.cached_pads.len() == 1 {
            Some(self.cached_pads[0].name.clone())
        } else {
            let joined = self
                .cached_pads
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>()
                .join(" + ");
            Some(format!("{joined} ({})", self.cached_pads.len()))
        }
    }

    pub fn drain_log_events(&mut self) -> Vec<String> {
        if let Ok(mut g) = hub().state.lock() {
            std::mem::take(&mut g.pending_logs)
        } else {
            Vec::new()
        }
    }

    fn refresh_snapshot(&mut self) -> bool {
        let Ok(g) = hub().state.lock() else {
            return false;
        };
        if g.change_gen == self.last_change_gen {
            // Fast path: 0 String heap clones & 0 sorts when controller state is unchanged!
            return false;
        }
        self.last_change_gen = g.change_gen;
        self.cached_pads.clear();
        self.cached_pads.extend(g.pads.values().cloned());
        self.cached_pads.sort_by_key(|p| p.id);
        true
    }

    pub fn tick_chord_timer(&mut self) -> AppAction {
        if let Some(started) = self.chord_pressed_at
            && !self.chord_long_fired
            && started.elapsed() >= Duration::from_millis(QUICK_MENU_HOLD_MS)
        {
            self.chord_long_fired = true;
            return AppAction::OpenQuickMenu;
        }
        AppAction::None
    }

    pub fn poll_gamepad(&mut self) -> (AppAction, Option<GamepadInputFrame>, bool) {
        let changed = self.refresh_snapshot();
        if !changed {
            return (self.tick_chord_timer(), None, false);
        }

        let mut combined_buttons = GamepadButtons::NONE;
        for p in &self.cached_pads {
            combined_buttons = combined_buttons.union(p.key_buttons.union(p.hat_buttons));
        }

        let prev_b = (self.last_pad_buttons.0 & GamepadButtons::B.0) != 0;
        let now_b = (combined_buttons.0 & GamepadButtons::B.0) != 0;
        let b_edge_down = now_b && !prev_b;
        self.last_pad_buttons = combined_buttons;

        let hud_chord = GamepadButtons::VIEW.union(GamepadButtons::MENU);
        let chord_held = (combined_buttons.0 & hud_chord.0) == hud_chord.0;
        let mut action = AppAction::None;
        if chord_held {
            if self.chord_pressed_at.is_none() {
                self.chord_pressed_at = Some(Instant::now());
                self.chord_long_fired = false;
            } else {
                action = self.tick_chord_timer();
            }
        } else if self.chord_pressed_at.take().is_some() {
            let was_long = self.chord_long_fired;
            self.chord_long_fired = false;
            if !was_long {
                action = AppAction::ToggleHud;
            }
        }

        let merged = self.build_merged_frame();
        let changed_frame = if merged != self.last_merged {
            self.last_merged = merged;
            Some(merged)
        } else {
            None
        };

        (action, changed_frame, b_edge_down)
    }

    pub fn poll_menu_nav_edges(&mut self) -> MenuNav {
        let _ = self.refresh_snapshot();
        let mut btns = GamepadButtons::NONE;
        let mut lx = 0.0f32;
        let mut ly = 0.0f32;
        for p in &self.cached_pads {
            btns = btns.union(p.key_buttons.union(p.hat_buttons));
            lx = pick_stronger_axis(lx, p.lx);
            // Android AXIS_Y is positive-down; invert to positive-up for MenuNavTracker
            ly = pick_stronger_axis(ly, -p.ly);
        }
        self.last_pad_buttons = btns;
        self.menu_nav.update(btns, lx, ly)
    }

    pub fn reset_menu_nav(&mut self) {
        self.menu_nav.reset();
    }

    pub fn poll_modal_pad_edges(&mut self) -> (bool, bool) {
        if !self.refresh_snapshot() {
            return (false, false);
        }
        let mut btns = GamepadButtons::NONE;
        for p in &self.cached_pads {
            btns = btns.union(p.key_buttons.union(p.hat_buttons));
        }
        let a_edge = (btns.0 & GamepadButtons::A.0) != 0
            && (self.last_pad_buttons.0 & GamepadButtons::A.0) == 0;
        let b_edge = (btns.0 & GamepadButtons::B.0) != 0
            && (self.last_pad_buttons.0 & GamepadButtons::B.0) == 0;
        self.last_pad_buttons = btns;
        (a_edge, b_edge)
    }

    pub fn handle_window_event(
        &mut self,
        ev: &RawAndroidWinEvent,
    ) -> (AppAction, Option<GamepadInputFrame>) {
        match ev.kind {
            WIN_EVENT_QUIT | WIN_EVENT_CLOSE => return (AppAction::Quit, None),
            WIN_EVENT_RESIZED => return (AppAction::WindowResized(ev.width, ev.height), None),
            WIN_EVENT_FOCUS_LOST => {
                if !self.held_keys.is_empty() {
                    self.held_keys.clear();
                    let merged = self.build_merged_frame();
                    if merged != self.last_merged {
                        self.last_merged = merged;
                        return (AppAction::None, Some(merged));
                    }
                }
                return (AppAction::None, None);
            }
            WIN_EVENT_KEY_DOWN => {
                let repeat = ev.repeat != 0;
                if !repeat {
                    let cmd_or_ctrl = (ev.mods & (KEYMOD_CTRL | KEYMOD_CMD)) != 0;
                    if cmd_or_ctrl && ev.key == KEY_Q {
                        return (AppAction::Quit, None);
                    }
                    if ev.key == KEY_F1 {
                        return (AppAction::OpenQuickMenu, None);
                    }
                    if ev.key == KEY_F3 || ev.key == KEY_BACKQUOTE {
                        return (AppAction::ToggleHud, None);
                    }
                    if ev.key == KEY_F5 {
                        return (AppAction::RequestKeyframe, None);
                    }
                }
                if ev.key != 0 {
                    self.held_keys.insert(ev.key);
                }
            }
            WIN_EVENT_KEY_UP => {
                if ev.key != 0 {
                    self.held_keys.remove(&ev.key);
                }
            }
            _ => return (AppAction::None, None),
        }

        let merged = self.build_merged_frame();
        if merged != self.last_merged {
            self.last_merged = merged;
            (AppAction::None, Some(merged))
        } else {
            (AppAction::None, None)
        }
    }

    pub fn stop_rumble(&mut self) {
        self.rumble_active = false;
        unsafe { xb_android_stop_rumble() };
    }

    pub fn pulse_ui_haptic(&mut self, kind: super::UiHaptic) {
        if self.cached_pads.is_empty() || self.rumble_gain <= 0.0 {
            return;
        }
        let (left_pct, right_pct, dur_ms): (f32, f32, u32) = match kind {
            super::UiHaptic::Move => (0.06, 0.16, 20),
            super::UiHaptic::Tab => (0.09, 0.22, 28),
            super::UiHaptic::Confirm => (0.16, 0.26, 44),
            super::UiHaptic::Back => (0.12, 0.12, 26),
            super::UiHaptic::Blocked => (0.20, 0.14, 38),
        };
        let gain = self.rumble_gain.clamp(0.0, 1.5);
        let left = (left_pct * gain).clamp(0.0, 0.45);
        let right = (right_pct * gain).clamp(0.0, 0.50);
        self.rumble_active = true;
        unsafe { xb_android_rumble(left, right, dur_ms) };
    }

    pub fn apply_vibration(&mut self, vib: VibrationReport) {
        if self.cached_pads.is_empty() {
            return;
        }
        let all_zero = vib.left_motor_percent <= 0.001
            && vib.right_motor_percent <= 0.001
            && vib.left_trigger_motor_percent <= 0.001
            && vib.right_trigger_motor_percent <= 0.001;
        if all_zero || self.rumble_gain <= 0.0 {
            if self.rumble_active {
                self.stop_rumble();
            }
            return;
        }

        let cycles = u32::from(vib.repeat_count).saturating_add(1);
        let raw_duration_ms = if vib.duration_ms == 0 {
            2000
        } else {
            u32::from(vib.duration_ms).saturating_mul(cycles)
        };
        let duration_ms = raw_duration_ms.clamp(40, 2500);

        let left_raw = vib
            .left_motor_percent
            .max(vib.left_trigger_motor_percent * 0.85);
        let right_raw = vib
            .right_motor_percent
            .max(vib.right_trigger_motor_percent * 0.85);
        let scale = |p: f32| -> f32 {
            let c = p.clamp(0.0, 1.0);
            if c <= 0.001 {
                0.0
            } else {
                (c.powf(0.75) * self.rumble_gain).clamp(0.0, 1.0)
            }
        };
        self.rumble_active = true;
        unsafe { xb_android_rumble(scale(left_raw), scale(right_raw), duration_ms) };
    }

    fn build_merged_frame(&self) -> GamepadInputFrame {
        let (mut buttons, pad_lx, pad_ly, pad_rx, pad_ry, pad_lt, pad_rt) = merge_pad_states(
            self.cached_pads.iter().map(AndroidPadSlot::to_raw_state),
            self.deadzone,
        );

        let nexus_chord = GamepadButtons::VIEW
            .union(GamepadButtons::LEFT_SHOULDER)
            .union(GamepadButtons::RIGHT_SHOULDER);
        if (buttons.0 & nexus_chord.0) == nexus_chord.0 {
            buttons = GamepadButtons((buttons.0 & !nexus_chord.0) | GamepadButtons::NEXUS.0);
        }

        let mut kb_lx = 0.0f32;
        let mut kb_ly = 0.0f32;
        let mut kb_rx = 0.0f32;
        let mut kb_ry = 0.0f32;
        let mut kb_lt = 0.0f32;
        let mut kb_rt = 0.0f32;

        for &key in &self.held_keys {
            match key {
                KEY_UP => buttons = buttons.union(GamepadButtons::DPAD_UP),
                KEY_DOWN => buttons = buttons.union(GamepadButtons::DPAD_DOWN),
                KEY_LEFT => buttons = buttons.union(GamepadButtons::DPAD_LEFT),
                KEY_RIGHT => buttons = buttons.union(GamepadButtons::DPAD_RIGHT),
                KEY_RETURN | KEY_SPACE => buttons = buttons.union(GamepadButtons::A),
                KEY_BACKSPACE | KEY_ESCAPE => buttons = buttons.union(GamepadButtons::B),
                KEY_X => buttons = buttons.union(GamepadButtons::X),
                KEY_Y => buttons = buttons.union(GamepadButtons::Y),
                KEY_Q => buttons = buttons.union(GamepadButtons::LEFT_SHOULDER),
                KEY_E => buttons = buttons.union(GamepadButtons::RIGHT_SHOULDER),
                KEY_TAB => buttons = buttons.union(GamepadButtons::VIEW),
                KEY_M => buttons = buttons.union(GamepadButtons::MENU),
                KEY_P | KEY_G => buttons = buttons.union(GamepadButtons::NEXUS),
                KEY_W => kb_ly -= 1.0,
                KEY_S => kb_ly += 1.0,
                KEY_A => kb_lx -= 1.0,
                KEY_D => kb_lx += 1.0,
                KEY_I => kb_ry -= 1.0,
                KEY_K => kb_ry += 1.0,
                KEY_J => kb_rx -= 1.0,
                KEY_L => kb_rx += 1.0,
                KEY_1 => kb_lt = 1.0,
                KEY_3 => kb_rt = 1.0,
                _ => {}
            }
        }

        GamepadInputFrame {
            gamepad_index: 0,
            buttons,
            left_thumb_x: pick_stronger_axis(pad_lx, kb_lx),
            left_thumb_y: pick_stronger_axis(pad_ly, kb_ly),
            right_thumb_x: pick_stronger_axis(pad_rx, kb_rx),
            right_thumb_y: pick_stronger_axis(pad_ry, kb_ry),
            left_trigger: pad_lt.max(kb_lt),
            right_trigger: pad_rt.max(kb_rt),
        }
    }
}

impl Drop for InputManager {
    fn drop(&mut self) {
        self.set_wake_callback::<fn()>(None);
    }
}
