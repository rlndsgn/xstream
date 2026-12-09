//! Native Apple `GameController.framework` + 4-channel `CoreHaptics` input backend for macOS.
//!
//! Zero SDL2 dependency: receives event-driven controller updates directly from macOS on a
//! `USER_INTERACTIVE` queue, drives true 4-motor Xbox impulse-trigger haptics (Left/Right Handle
//! + Left/Right Trigger via `CHHapticEngine`), and merges keyboard controls from AppKit `NSWindow`.

use super::{
    AppAction, MenuNav, MenuNavTracker, PadRawState, QUICK_MENU_HOLD_MS, merge_pad_states,
    pick_stronger_axis,
};
use crate::protocol::input::{GamepadButtons, GamepadInputFrame, VibrationReport};
use crate::render::metal_macos::{
    KEYMOD_CMD, KEYMOD_CTRL, RawMacosWinEvent, WIN_EVENT_CLOSE, WIN_EVENT_FOCUS_LOST,
    WIN_EVENT_KEY_DOWN, WIN_EVENT_KEY_UP, WIN_EVENT_QUIT, WIN_EVENT_RESIZED,
};
use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::time::{Duration, Instant};
use tracing::{debug, info};

const XB_MAX_GAMEPADS: usize = 8;
const XB_GP_EVENT_ATTACHED: i32 = 1;
const XB_GP_EVENT_DETACHED: i32 = 2;

// Keycode enum matching csrc/macos_window.h::XbAppKeyCode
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

#[repr(C)]
struct XbMacosGamepadManager {
    _private: [u8; 0],
}

type XbGamepadWakeFn = extern "C" fn(userdata: *mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
struct XbGamepadSnapshot {
    id: u32,
    buttons: u16,
    lx: f32,
    ly: f32,
    rx: f32,
    ry: f32,
    lt: f32,
    rt: f32,
    has_trigger_haptics: i32,
    name: [c_char; 128],
}

impl Default for XbGamepadSnapshot {
    fn default() -> Self {
        Self {
            id: 0,
            buttons: 0,
            lx: 0.0,
            ly: 0.0,
            rx: 0.0,
            ry: 0.0,
            lt: 0.0,
            rt: 0.0,
            has_trigger_haptics: 0,
            name: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct XbGamepadHotplugEvent {
    kind: i32,
    id: u32,
    has_trigger_haptics: i32,
    name: [c_char; 128],
}

impl Default for XbGamepadHotplugEvent {
    fn default() -> Self {
        Self {
            kind: 0,
            id: 0,
            has_trigger_haptics: 0,
            name: [0; 128],
        }
    }
}

unsafe extern "C" {
    fn xb_macos_gamepad_create(
        wake_fn: Option<XbGamepadWakeFn>,
        wake_userdata: *mut c_void,
    ) -> *mut XbMacosGamepadManager;
    fn xb_macos_gamepad_destroy(mgr: *mut XbMacosGamepadManager);
    fn xb_macos_gamepad_set_wake_cb(
        mgr: *mut XbMacosGamepadManager,
        wake_fn: Option<XbGamepadWakeFn>,
        wake_userdata: *mut c_void,
    );
    fn xb_macos_gamepad_snapshot(
        mgr: *mut XbMacosGamepadManager,
        out_snaps: *mut XbGamepadSnapshot,
        max_count: usize,
        out_change_gen: *mut u64,
    ) -> usize;
    fn xb_macos_gamepad_drain_hotplug(
        mgr: *mut XbMacosGamepadManager,
        out_events: *mut XbGamepadHotplugEvent,
        max_count: usize,
    ) -> usize;
    fn xb_macos_gamepad_rumble(
        mgr: *mut XbMacosGamepadManager,
        target_id: u32,
        left_handle: f32,
        right_handle: f32,
        left_trigger: f32,
        right_trigger: f32,
        duration_ms: u32,
    );
    fn xb_macos_gamepad_stop_rumble(mgr: *mut XbMacosGamepadManager);
}

struct WakeBox {
    cb: Box<dyn Fn() + Send + Sync>,
}

extern "C" fn wake_trampoline(userdata: *mut c_void) {
    if userdata.is_null() {
        return;
    }
    let holder = unsafe { &*(userdata as *const WakeBox) };
    (holder.cb)();
}

pub struct InputManager {
    raw: *mut XbMacosGamepadManager,
    wake_box: *mut WakeBox,
    active_slot_id: Option<u32>,
    deadzone: f32,
    rumble_gain: f32,

    held_keys: HashSet<i32>,
    chord_pressed_at: Option<Instant>,
    chord_long_fired: bool,
    menu_nav: MenuNavTracker,
    last_pad_buttons: GamepadButtons,
    last_change_gen: u64,
    cached_snaps: Vec<XbGamepadSnapshot>,
    last_merged: GamepadInputFrame,
    pending_log_events: Vec<String>,
}

impl InputManager {
    pub fn new(deadzone: f32, rumble_gain: f32) -> Self {
        let raw = unsafe { xb_macos_gamepad_create(None, ptr::null_mut()) };
        let mut mgr = Self {
            raw,
            wake_box: ptr::null_mut(),
            active_slot_id: None,
            deadzone: deadzone.clamp(0.0, 0.45),
            rumble_gain: rumble_gain.clamp(0.0, 4.0),
            held_keys: HashSet::new(),
            chord_pressed_at: None,
            chord_long_fired: false,
            menu_nav: MenuNavTracker::default(),
            last_pad_buttons: GamepadButtons::NONE,
            last_change_gen: 0,
            cached_snaps: Vec::with_capacity(XB_MAX_GAMEPADS),
            last_merged: GamepadInputFrame::neutral(0),
            pending_log_events: Vec::new(),
        };
        mgr.drain_hotplug_events();
        mgr.refresh_snapshot();
        mgr
    }

    /// Registers a thread-safe callback invoked immediately whenever a GameController event occurs.
    pub fn set_wake_callback<F>(&mut self, cb: Option<F>)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if self.raw.is_null() {
            return;
        }
        // Clear old callback first so no background callback races with Box drop
        unsafe { xb_macos_gamepad_set_wake_cb(self.raw, None, ptr::null_mut()) };
        if !self.wake_box.is_null() {
            unsafe { drop(Box::from_raw(self.wake_box)) };
            self.wake_box = ptr::null_mut();
        }
        if let Some(f) = cb {
            let boxed = Box::into_raw(Box::new(WakeBox { cb: Box::new(f) }));
            self.wake_box = boxed;
            unsafe {
                xb_macos_gamepad_set_wake_cb(
                    self.raw,
                    Some(wake_trampoline),
                    boxed as *mut c_void,
                );
            }
        }
    }

    pub fn controller_name(&self) -> Option<String> {
        if self.cached_snaps.is_empty() {
            return None;
        }
        if self.cached_snaps.len() == 1 {
            let s = &self.cached_snaps[0];
            let name = c_name(&s.name);
            if s.has_trigger_haptics != 0 {
                Some(format!("{name} (CoreHaptics 4ch)"))
            } else {
                Some(format!("{name} (CoreHaptics)"))
            }
        } else {
            let joined = self
                .cached_snaps
                .iter()
                .map(|s| c_name(&s.name))
                .collect::<Vec<_>>()
                .join(" + ");
            Some(format!("{joined} ({})", self.cached_snaps.len()))
        }
    }

    pub fn drain_log_events(&mut self) -> Vec<String> {
        self.drain_hotplug_events();
        std::mem::take(&mut self.pending_log_events)
    }

    fn drain_hotplug_events(&mut self) {
        if self.raw.is_null() {
            return;
        }
        let mut evs = [XbGamepadHotplugEvent::default(); 16];
        loop {
            let n = unsafe { xb_macos_gamepad_drain_hotplug(self.raw, evs.as_mut_ptr(), evs.len()) };
            if n == 0 {
                break;
            }
            for ev in &evs[..n] {
                let name = c_name(&ev.name);
                if ev.kind == XB_GP_EVENT_ATTACHED {
                    let haptics = if ev.has_trigger_haptics != 0 {
                        "CoreHaptics 4ch impulse triggers"
                    } else {
                        "CoreHaptics"
                    };
                    info!("[INPUT] Attached Apple GameController #{}: {name} ({haptics})", ev.id);
                    println!("[INPUT] Controller connected (#{}): {name} [{haptics}]", ev.id);
                    self.pending_log_events.push(format!(
                        "attached id={} name={name} triggers={}",
                        ev.id,
                        ev.has_trigger_haptics != 0
                    ));
                    if self.active_slot_id.is_none() {
                        self.active_slot_id = Some(ev.id);
                    }
                } else if ev.kind == XB_GP_EVENT_DETACHED {
                    info!("[INPUT] Detached Apple GameController #{}: {name}", ev.id);
                    println!("[INPUT] Controller disconnected (#{}): {name}", ev.id);
                    self.pending_log_events
                        .push(format!("detached id={} name={name}", ev.id));
                    if self.active_slot_id == Some(ev.id) {
                        self.active_slot_id = None;
                    }
                }
            }
            if n < evs.len() {
                break;
            }
        }
    }

    fn refresh_snapshot(&mut self) -> bool {
        if self.raw.is_null() {
            return false;
        }
        let mut snaps = [XbGamepadSnapshot::default(); XB_MAX_GAMEPADS];
        let mut change_gen = 0u64;
        let n = unsafe {
            xb_macos_gamepad_snapshot(self.raw, snaps.as_mut_ptr(), snaps.len(), &mut change_gen)
        };
        let changed = change_gen != self.last_change_gen;
        self.last_change_gen = change_gen;
        self.cached_snaps.clear();
        self.cached_snaps.extend_from_slice(&snaps[..n]);

        // Track whichever connected pad is actively receiving input for rumble routing
        for s in &self.cached_snaps {
            if s.buttons != 0
                || s.lx.abs() > 0.25
                || s.ly.abs() > 0.25
                || s.rx.abs() > 0.25
                || s.ry.abs() > 0.25
                || s.lt > 0.25
                || s.rt > 0.25
            {
                self.active_slot_id = Some(s.id);
            }
        }
        if self.active_slot_id.is_none()
            && let Some(first) = self.cached_snaps.first()
        {
            self.active_slot_id = Some(first.id);
        }
        changed
    }

    /// Checks whether a currently held `View + Menu` chord has crossed the long-press threshold
    /// (~450ms) to open the in-game Quick Stream Menu.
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

    /// Polls event-driven `GCController` changes.
    /// Returns `(AppAction, Option<GamepadInputFrame>, boot_cancel_b_pressed)`.
    pub fn poll_gamepad(&mut self) -> (AppAction, Option<GamepadInputFrame>, bool) {
        self.drain_hotplug_events();
        let changed = self.refresh_snapshot();
        if !changed {
            return (self.tick_chord_timer(), None, false);
        }

        let mut combined_pad_buttons = GamepadButtons::NONE;
        for s in &self.cached_snaps {
            combined_pad_buttons = combined_pad_buttons.union(GamepadButtons(s.buttons));
        }

        let prev_b = (self.last_pad_buttons.0 & GamepadButtons::B.0) != 0;
        let now_b = (combined_pad_buttons.0 & GamepadButtons::B.0) != 0;
        let b_edge_down = now_b && !prev_b;
        if combined_pad_buttons != self.last_pad_buttons {
            debug!(
                "[INPUT] GameController buttons=0x{:04x} (pads={})",
                combined_pad_buttons.0,
                self.cached_snaps.len()
            );
        }
        self.last_pad_buttons = combined_pad_buttons;

        let hud_chord = GamepadButtons::VIEW.union(GamepadButtons::MENU);
        let chord_held = (combined_pad_buttons.0 & hud_chord.0) == hud_chord.0;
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

    /// Polls edge-triggered D-Pad / Left-Stick / A / B / X / Y / LB / RB navigation for menus.
    pub fn poll_menu_nav_edges(&mut self) -> MenuNav {
        self.drain_hotplug_events();
        let _ = self.refresh_snapshot();
        let mut btns = GamepadButtons::NONE;
        let mut lx = 0.0f32;
        let mut ly = 0.0f32;
        for s in &self.cached_snaps {
            btns = btns.union(GamepadButtons(s.buttons));
            lx = pick_stronger_axis(lx, s.lx);
            ly = pick_stronger_axis(ly, s.ly);
        }
        self.last_pad_buttons = btns;
        self.menu_nav.update(btns, lx, ly)
    }

    pub fn reset_menu_nav(&mut self) {
        self.menu_nav.reset();
    }

    /// Returns `(a_edge, b_edge)` for lightweight modal screens (`gui_prompt.rs`).
    pub fn poll_modal_pad_edges(&mut self) -> (bool, bool) {
        self.drain_hotplug_events();
        if !self.refresh_snapshot() {
            return (false, false);
        }
        let mut btns = GamepadButtons::NONE;
        for s in &self.cached_snaps {
            btns = btns.union(GamepadButtons(s.buttons));
        }
        let a_edge = (btns.0 & GamepadButtons::A.0) != 0
            && (self.last_pad_buttons.0 & GamepadButtons::A.0) == 0;
        let b_edge = (btns.0 & GamepadButtons::B.0) != 0
            && (self.last_pad_buttons.0 & GamepadButtons::B.0) == 0;
        self.last_pad_buttons = btns;
        (a_edge, b_edge)
    }

    /// Processes a single AppKit window/keyboard event.
    pub fn handle_window_event(
        &mut self,
        ev: &RawMacosWinEvent,
    ) -> (AppAction, Option<GamepadInputFrame>) {
        match ev.kind {
            WIN_EVENT_QUIT | WIN_EVENT_CLOSE => return (AppAction::Quit, None),
            WIN_EVENT_RESIZED => return (AppAction::WindowResized(ev.width, ev.height), None),
            WIN_EVENT_FOCUS_LOST => {
                // Release any held keyboard keys so Cmd+Tab never leaves a stuck key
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
                    if ev.key == KEY_F11 || (cmd_or_ctrl && ev.key == KEY_F) {
                        return (AppAction::ToggleFullscreen, None);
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
                self.held_keys.insert(ev.key);
            }
            WIN_EVENT_KEY_UP => {
                self.held_keys.remove(&ev.key);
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
        if !self.raw.is_null() {
            unsafe { xb_macos_gamepad_stop_rumble(self.raw) };
        }
    }

    /// Fires a subtle, crisp CoreHaptics tactile tick for UI navigation, tab switches, and presses.
    pub fn pulse_ui_haptic(&mut self, kind: super::UiHaptic) {
        if self.raw.is_null() || self.cached_snaps.is_empty() || self.rumble_gain <= 0.0 {
            return;
        }
        let (left_pct, right_pct, dur_ms): (f32, f32, u32) = match kind {
            super::UiHaptic::Move => (0.0, 0.15, 18),
            super::UiHaptic::Tab => (0.06, 0.21, 26),
            super::UiHaptic::Confirm => (0.14, 0.25, 42),
            super::UiHaptic::Back => (0.10, 0.10, 24),
            super::UiHaptic::Blocked => (0.18, 0.12, 36),
        };
        let gain = self.rumble_gain.clamp(0.0, 1.5);
        let left = (left_pct * gain).clamp(0.0, 0.40);
        let right = (right_pct * gain).clamp(0.0, 0.45);
        let target_id = self.active_slot_id.unwrap_or(0);
        unsafe {
            xb_macos_gamepad_rumble(self.raw, target_id, left, right, 0.0, 0.0, dur_ms);
        }
    }

    /// Routes all 4 Xbox rumble motors (Left/Right Handles + Left/Right Impulse Triggers)
    /// directly to native macOS `CoreHaptics` (`CHHapticEngine`).
    pub fn apply_vibration(&mut self, vib: VibrationReport) {
        if self.raw.is_null() || self.cached_snaps.is_empty() {
            return;
        }
        let all_zero = vib.left_motor_percent <= 0.001
            && vib.right_motor_percent <= 0.001
            && vib.left_trigger_motor_percent <= 0.001
            && vib.right_trigger_motor_percent <= 0.001;
        if all_zero || self.rumble_gain <= 0.0 {
            self.stop_rumble();
            return;
        }

        let cycles = u32::from(vib.repeat_count).saturating_add(1);
        let raw_duration_ms = if vib.duration_ms == 0 {
            2000
        } else {
            u32::from(vib.duration_ms).saturating_mul(cycles)
        };
        let duration_ms = raw_duration_ms.clamp(40, 2500);

        let scale = |p: f32| -> f32 {
            let c = p.clamp(0.0, 1.0);
            if c <= 0.001 {
                0.0
            } else {
                (c.powf(0.75) * self.rumble_gain).clamp(0.0, 1.0)
            }
        };

        let target_id = self.active_slot_id.unwrap_or(0);
        unsafe {
            xb_macos_gamepad_rumble(
                self.raw,
                target_id,
                scale(vib.left_motor_percent),
                scale(vib.right_motor_percent),
                scale(vib.left_trigger_motor_percent),
                scale(vib.right_trigger_motor_percent),
                duration_ms,
            );
        }
    }

    fn build_merged_frame(&self) -> GamepadInputFrame {
        let pad_states = self.cached_snaps.iter().map(|s| PadRawState {
            buttons: GamepadButtons(s.buttons),
            lx: s.lx,
            ly: s.ly,
            rx: s.rx,
            ry: s.ry,
            lt: s.lt,
            rt: s.rt,
        });
        let (mut buttons, pad_lx, pad_ly, pad_rx, pad_ry, pad_lt, pad_rt) =
            merge_pad_states(pad_states, self.deadzone);

        // Same universal chord as Steam Deck: View + LB + RB -> Xbox Guide (Nexus)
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
        if !self.raw.is_null() {
            unsafe { xb_macos_gamepad_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
        if !self.wake_box.is_null() {
            unsafe { drop(Box::from_raw(self.wake_box)) };
            self.wake_box = ptr::null_mut();
        }
    }
}

fn c_name(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initializes_and_drops_native_macos_gamepad_manager_cleanly() {
        let mut mgr = InputManager::new(0.08, 1.0);
        let _ = mgr.controller_name();
        let _ = mgr.poll_gamepad();
        mgr.stop_rumble();
    }

    #[test]
    fn maps_macos_appkit_keys_to_xbox_buttons_and_hotkeys() {
        let mut mgr = InputManager::new(0.08, 1.0);

        let f3 = RawMacosWinEvent {
            kind: WIN_EVENT_KEY_DOWN,
            key: KEY_F3,
            ..Default::default()
        };
        assert_eq!(mgr.handle_window_event(&f3).0, AppAction::ToggleHud);

        let cmd_q = RawMacosWinEvent {
            kind: WIN_EVENT_KEY_DOWN,
            key: KEY_Q,
            mods: KEYMOD_CMD,
            ..Default::default()
        };
        assert_eq!(mgr.handle_window_event(&cmd_q).0, AppAction::Quit);

        let space = RawMacosWinEvent {
            kind: WIN_EVENT_KEY_DOWN,
            key: KEY_SPACE,
            ..Default::default()
        };
        let (_, frame) = mgr.handle_window_event(&space);
        let frame = frame.expect("Space should press Xbox A");
        assert!((frame.buttons.0 & GamepadButtons::A.0) != 0);

        // Focus loss clears held keys cleanly
        let blur = RawMacosWinEvent {
            kind: WIN_EVENT_FOCUS_LOST,
            ..Default::default()
        };
        let (_, released) = mgr.handle_window_event(&blur);
        assert_eq!(released, Some(GamepadInputFrame::neutral(0)));
    }
}
