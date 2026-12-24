#[cfg(target_os = "linux")]
pub mod linux_evdev_wake;

#[cfg(target_os = "macos")]
pub mod macos_gc;
#[cfg(target_os = "macos")]
pub use macos_gc::InputManager;

#[cfg(target_os = "android")]
pub mod android_input;
#[cfg(target_os = "android")]
pub use android_input::InputManager;

#[cfg(not(any(target_os = "macos", target_os = "android")))]
use crate::protocol::input::{GamepadInputFrame, VibrationReport};
use crate::protocol::input::GamepadButtons;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::GameControllerSubsystem;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::controller::{Axis, Button, GameController};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::event::Event;
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use sdl2::keyboard::{Keycode, Mod};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};
#[cfg(not(any(target_os = "macos", target_os = "android")))]
use tracing::{debug, info};

/// Hold duration for `View + Menu` chord before opening the Quick Stream Menu instead of toggling HUD.
pub(crate) const QUICK_MENU_HOLD_MS: u64 = 450;

/// High-level application control action intercepted from window/keyboard events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppAction {
    None,
    Quit,
    ToggleFullscreen,
    ToggleHud,
    OpenQuickMenu,
    RequestKeyframe,
    WindowResized(u32, u32),
}

/// Subtle controller haptic pulse kind for dashboard / menu feedback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiHaptic {
    Move,
    Tab,
    Confirm,
    Back,
    Blocked,
}

/// Edge-triggered controller navigation events used by the BIOS selector, Cloud UI, and Quick Menu.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MenuNav {
    pub up: bool,
    pub down: bool,
    pub left: bool,
    pub right: bool,
    pub confirm: bool,
    pub back: bool,
    pub x: bool,
    pub y: bool,
    pub lb: bool,
    pub rb: bool,
}

impl MenuNav {
    pub fn any(self) -> bool {
        self.up
            || self.down
            || self.left
            || self.right
            || self.confirm
            || self.back
            || self.x
            || self.y
            || self.lb
            || self.rb
    }
}

/// Shared D-Pad + Left-Stick directional repeater & button edge tracker for menus.
#[derive(Debug, Default)]
pub(crate) struct MenuNavTracker {
    prev_buttons: GamepadButtons,
    prev_dir: (i8, i8),
    dir_held_since: Option<Instant>,
    dir_last_repeat: Option<Instant>,
}

impl MenuNavTracker {
    pub(crate) fn update(&mut self, buttons: GamepadButtons, lx: f32, ly: f32) -> MenuNav {
        let mut nav = MenuNav::default();

        let dx: i8 = if (buttons.0 & GamepadButtons::DPAD_LEFT.0) != 0 || lx < -0.55 {
            -1
        } else if (buttons.0 & GamepadButtons::DPAD_RIGHT.0) != 0 || lx > 0.55 {
            1
        } else {
            0
        };
        let dy: i8 = if (buttons.0 & GamepadButtons::DPAD_UP.0) != 0 || ly > 0.55 {
            -1
        } else if (buttons.0 & GamepadButtons::DPAD_DOWN.0) != 0 || ly < -0.55 {
            1
        } else {
            0
        };

        let cur_dir = (dx, dy);
        let now = Instant::now();
        let fire_dir = if cur_dir == (0, 0) {
            self.dir_held_since = None;
            self.dir_last_repeat = None;
            false
        } else if cur_dir != self.prev_dir {
            self.dir_held_since = Some(now);
            self.dir_last_repeat = Some(now);
            true
        } else if let Some(since) = self.dir_held_since
            && since.elapsed() >= Duration::from_millis(320)
            && self
                .dir_last_repeat
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(120))
        {
            self.dir_last_repeat = Some(now);
            true
        } else {
            false
        };
        self.prev_dir = cur_dir;

        if fire_dir {
            if dx < 0 {
                nav.left = true;
            } else if dx > 0 {
                nav.right = true;
            }
            if dy < 0 {
                nav.up = true;
            } else if dy > 0 {
                nav.down = true;
            }
        }

        let rising = |mask: GamepadButtons| -> bool {
            (buttons.0 & mask.0) != 0 && (self.prev_buttons.0 & mask.0) == 0
        };
        nav.confirm = rising(GamepadButtons::A);
        nav.back = rising(GamepadButtons::B);
        nav.x = rising(GamepadButtons::X);
        nav.y = rising(GamepadButtons::Y);
        nav.lb = rising(GamepadButtons::LEFT_SHOULDER);
        nav.rb = rising(GamepadButtons::RIGHT_SHOULDER);
        self.prev_buttons = buttons;
        nav
    }

    pub(crate) fn reset(&mut self) {
        self.prev_dir = (0, 0);
        self.dir_held_since = None;
        self.dir_last_repeat = None;
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PadRawState {
    buttons: GamepadButtons,
    lx: f32,
    ly: f32,
    rx: f32,
    ry: f32,
    lt: f32,
    rt: f32,
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
struct ControllerSlot {
    controller: GameController,
    name: String,
    state: PadRawState,
}

/// Manages ALL physical & virtual SDL2 gamepads simultaneously (multi-controller hot-plug,
/// radial deadzone, active-pad rumble routing, and keyboard fallback).
///
/// On Steam Deck Gaming Mode, Steam Input commonly exposes both `#SettingsController_SteamController`
/// and a secondary virtual gamepad (`Steam Virtual Gamepad` / `Microsoft X-Box 360 pad`) shortly
/// after launch. Opening every available controller and merging their inputs guarantees controller
/// input never goes dead when Steam Input swaps or hot-plugs virtual devices.
#[cfg(not(any(target_os = "macos", target_os = "android")))]
pub struct InputManager {
    subsystem: GameControllerSubsystem,
    controllers: HashMap<u32, ControllerSlot>,
    active_instance_id: Option<u32>,
    deadzone: f32,
    rumble_gain: f32,

    // Keyboard fallback held keys
    held_keys: HashSet<Keycode>,
    chord_pressed_at: Option<Instant>,
    chord_long_fired: bool,
    menu_nav: MenuNavTracker,
    rumble_active: bool,
    trigger_rumble_active: bool,

    last_merged: GamepadInputFrame,
    pending_log_events: Vec<String>,
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
impl InputManager {
    pub fn new(subsystem: GameControllerSubsystem, deadzone: f32, rumble_gain: f32) -> Self {
        let mut mgr = Self {
            subsystem,
            controllers: HashMap::new(),
            active_instance_id: None,
            deadzone: deadzone.clamp(0.0, 0.45),
            rumble_gain: rumble_gain.clamp(0.0, 4.0),
            held_keys: HashSet::new(),
            chord_pressed_at: None,
            chord_long_fired: false,
            menu_nav: MenuNavTracker::default(),
            rumble_active: false,
            trigger_rumble_active: false,
            last_merged: GamepadInputFrame::neutral(0),
            pending_log_events: Vec::new(),
        };
        mgr.attach_all_available();
        mgr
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

    /// Polls edge-triggered D-Pad / Left-Stick / A / B / X / Y / LB / RB navigation for menus.
    pub fn poll_menu_nav_edges(&mut self) -> MenuNav {
        let mut btns = GamepadButtons::NONE;
        let mut lx = 0.0f32;
        let mut ly = 0.0f32;
        for slot in self.controllers.values() {
            btns = btns.union(slot.state.buttons);
            lx = pick_stronger_axis(lx, slot.state.lx);
            // SDL Y axis is positive-down; invert to positive-up to match Xbox / macOS convention
            ly = pick_stronger_axis(ly, -slot.state.ly);
        }
        self.menu_nav.update(btns, lx, ly)
    }

    pub fn reset_menu_nav(&mut self) {
        self.menu_nav.reset();
    }

    /// Returns a human-readable summary of all currently opened game controllers.
    pub fn controller_name(&self) -> Option<String> {
        if self.controllers.is_empty() {
            return None;
        }
        let mut entries: Vec<(u32, &str)> = self
            .controllers
            .iter()
            .map(|(&id, slot)| (id, slot.name.as_str()))
            .collect();
        entries.sort_by_key(|(id, _)| *id);
        if entries.len() == 1 {
            Some(entries[0].1.to_string())
        } else {
            let joined = entries
                .iter()
                .map(|(_, name)| *name)
                .collect::<Vec<_>>()
                .join(" + ");
            Some(format!("{joined} ({})", entries.len()))
        }
    }

    /// Drains any pending controller attach/detach/switch log lines for the session flight recorder.
    pub fn drain_log_events(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_log_events)
    }

    /// Scans all SDL2 joysticks and opens every valid GameController not already attached.
    pub fn attach_all_available(&mut self) {
        let count = self.subsystem.num_joysticks().unwrap_or(0);
        for idx in 0..count {
            if self.subsystem.is_game_controller(idx) {
                self.try_open_controller(idx);
            }
        }
    }

    fn try_open_controller(&mut self, device_index: u32) {
        match self.subsystem.open(device_index) {
            Ok(ctrl) => {
                let inst_id = ctrl.instance_id();
                if self.controllers.contains_key(&inst_id) {
                    return;
                }
                let name = ctrl.name();
                info!("[INPUT] Attached GameController #{inst_id}: {name}");
                println!("[INPUT] Controller connected (#{inst_id}): {name}");
                self.pending_log_events.push(format!(
                    "attached id={inst_id} name={name} total={}",
                    self.controllers.len() + 1
                ));
                if self.active_instance_id.is_none() {
                    self.active_instance_id = Some(inst_id);
                }
                self.controllers.insert(
                    inst_id,
                    ControllerSlot {
                        controller: ctrl,
                        name,
                        state: PadRawState::default(),
                    },
                );
            }
            Err(e) => {
                debug!("Could not open GameController index {device_index}: {e}");
            }
        }
    }

    /// Handles controller hot-plug events during non-streaming phases (BIOS boot, sleep, retry)
    /// so Steam Input virtual controllers added during startup are never dropped.
    pub fn handle_hotplug_event(&mut self, event: &Event) {
        match event {
            Event::ControllerDeviceAdded { which, .. } => {
                self.try_open_controller(*which);
            }
            Event::ControllerDeviceRemoved { which, .. } => {
                self.remove_controller(*which);
            }
            _ => {}
        }
    }

    fn remove_controller(&mut self, inst_id: u32) {
        if let Some(removed) = self.controllers.remove(&inst_id) {
            info!("[INPUT] Detached GameController #{inst_id}: {}", removed.name);
            println!("[INPUT] Controller disconnected (#{inst_id}): {}", removed.name);
            self.pending_log_events.push(format!(
                "detached id={inst_id} name={} remaining={}",
                removed.name,
                self.controllers.len()
            ));
            if self.active_instance_id == Some(inst_id) {
                self.active_instance_id = self.controllers.keys().min().copied();
            }
        }
    }

    fn set_active_controller(&mut self, inst_id: u32) {
        if self.active_instance_id == Some(inst_id) {
            return;
        }
        // In SteamOS Gaming Mode, Steam Input exposes a virtual Xbox pad alongside the raw pad
        // and both fire on the same physical press. Keep the active pad stable (preferring the
        // Steam Virtual Gamepad if already selected) so we don't ping-pong active_instance_id!
        if let Some(cur_id) = self.active_instance_id
            && let Some(cur_slot) = self.controllers.get(&cur_id)
        {
            let cur_is_steam = cur_slot.name.contains("Steam Virtual")
                || cur_slot.name.contains("X-Box 360");
            let next_is_steam = self
                .controllers
                .get(&inst_id)
                .is_some_and(|s| s.name.contains("Steam Virtual") || s.name.contains("X-Box 360"));
            if cur_is_steam && !next_is_steam {
                return;
            }
        }
        let name = self
            .controllers
            .get(&inst_id)
            .map(|s| s.name.as_str())
            .unwrap_or("unknown");
        self.active_instance_id = Some(inst_id);
        info!("[INPUT] Active controller -> #{inst_id}: {name}");
        self.pending_log_events
            .push(format!("active id={inst_id} name={name}"));
    }

    /// Processes a single SDL2 event. Returns `(AppAction, Option<GamepadInputFrame>)` where
    /// `Some(frame)` is emitted immediately whenever the merged Xbox controller state changed.
    pub fn handle_sdl_event(&mut self, event: &Event) -> (AppAction, Option<GamepadInputFrame>) {
        match event {
            Event::Quit { .. } => return (AppAction::Quit, None),
            Event::Window { win_event, .. } => match win_event {
                sdl2::event::WindowEvent::Close => return (AppAction::Quit, None),
                sdl2::event::WindowEvent::Resized(w, h)
                | sdl2::event::WindowEvent::SizeChanged(w, h) => {
                    return (AppAction::WindowResized(*w as u32, *h as u32), None);
                }
                _ => return (AppAction::None, None),
            },
            Event::ControllerDeviceAdded { which, .. } => {
                self.try_open_controller(*which);
            }
            Event::ControllerDeviceRemoved { which, .. } => {
                self.remove_controller(*which);
            }
            Event::ControllerButtonDown { which, button, .. } => {
                if !self.controllers.contains_key(which) {
                    self.attach_all_available();
                }
                if let Some(bit) = map_sdl_button(*button)
                    && let Some(slot) = self.controllers.get_mut(which)
                {
                    slot.state.buttons = slot.state.buttons.union(bit);
                    let slot_buttons = slot.state.buttons;
                    self.set_active_controller(*which);
                    let hud_chord = GamepadButtons::VIEW.union(GamepadButtons::MENU);
                    if (slot_buttons.0 & hud_chord.0) == hud_chord.0
                        && self.chord_pressed_at.is_none()
                    {
                        self.chord_pressed_at = Some(Instant::now());
                        self.chord_long_fired = false;
                    }
                }
            }
            Event::ControllerButtonUp { which, button, .. } => {
                if let Some(bit) = map_sdl_button(*button)
                    && let Some(slot) = self.controllers.get_mut(which)
                {
                    slot.state.buttons = GamepadButtons(slot.state.buttons.0 & !bit.0);
                    let hud_chord = GamepadButtons::VIEW.union(GamepadButtons::MENU);
                    let any_chord = self
                        .controllers
                        .values()
                        .any(|s| (s.state.buttons.0 & hud_chord.0) == hud_chord.0);
                    if !any_chord && self.chord_pressed_at.take().is_some() {
                        let was_long = self.chord_long_fired;
                        self.chord_long_fired = false;
                        if !was_long {
                            return (AppAction::ToggleHud, None);
                        }
                    }
                }
            }
            Event::ControllerAxisMotion {
                which, axis, value, ..
            } => {
                if !self.controllers.contains_key(which) {
                    self.attach_all_available();
                }
                if let Some(slot) = self.controllers.get_mut(which) {
                    let norm_stick = normalize_sdl_stick(*value);
                    let norm_trigger = normalize_sdl_trigger(*value);
                    let significant = match axis {
                        Axis::LeftX => {
                            slot.state.lx = norm_stick;
                            norm_stick.abs() > 0.25
                        }
                        Axis::LeftY => {
                            slot.state.ly = norm_stick;
                            norm_stick.abs() > 0.25
                        }
                        Axis::RightX => {
                            slot.state.rx = norm_stick;
                            norm_stick.abs() > 0.25
                        }
                        Axis::RightY => {
                            slot.state.ry = norm_stick;
                            norm_stick.abs() > 0.25
                        }
                        Axis::TriggerLeft => {
                            slot.state.lt = norm_trigger;
                            norm_trigger > 0.25
                        }
                        Axis::TriggerRight => {
                            slot.state.rt = norm_trigger;
                            norm_trigger > 0.25
                        }
                    };
                    if significant {
                        self.set_active_controller(*which);
                    }
                }
            }
            Event::KeyDown {
                keycode: Some(key),
                keymod,
                repeat,
                ..
            } => {
                if !repeat {
                    let cmd_or_ctrl =
                        keymod.intersects(Mod::LCTRLMOD | Mod::RCTRLMOD | Mod::LGUIMOD | Mod::RGUIMOD);
                    if cmd_or_ctrl && *key == Keycode::Q {
                        return (AppAction::Quit, None);
                    }
                    if *key == Keycode::F11 || (cmd_or_ctrl && *key == Keycode::F) {
                        return (AppAction::ToggleFullscreen, None);
                    }
                    if *key == Keycode::F1 {
                        return (AppAction::OpenQuickMenu, None);
                    }
                    if *key == Keycode::F3 || *key == Keycode::Backquote {
                        return (AppAction::ToggleHud, None);
                    }
                    if *key == Keycode::F5 {
                        return (AppAction::RequestKeyframe, None);
                    }
                }
                self.held_keys.insert(*key);
            }
            Event::KeyUp {
                keycode: Some(key), ..
            } => {
                self.held_keys.remove(key);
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

    /// Immediately stops all gamepad rumble across every connected controller.
    pub fn stop_rumble(&mut self) {
        self.rumble_active = false;
        self.trigger_rumble_active = false;
        for slot in self.controllers.values_mut() {
            let _ = slot.controller.set_rumble(0, 0, 0);
            let _ = slot.controller.set_rumble_triggers(0, 0, 0);
        }
    }

    /// Fires a subtle, crisp tactile haptic pulse for UI navigation, tab switches, and presses
    /// (intentionally faint and short, bypassing the heavy gameplay LRA boost floor).
    pub fn pulse_ui_haptic(&mut self, kind: UiHaptic) {
        if self.controllers.is_empty() || self.rumble_gain <= 0.0 {
            return;
        }
        let target_id = self
            .active_instance_id
            .filter(|id| self.controllers.contains_key(id))
            .or_else(|| self.controllers.keys().min().copied());
        let Some(id) = target_id else {
            return;
        };
        let Some(slot) = self.controllers.get_mut(&id) else {
            return;
        };
        let (low_pct, high_pct, dur_ms): (f32, f32, u32) = match kind {
            UiHaptic::Move => (0.09, 0.16, 22),
            UiHaptic::Tab => (0.13, 0.22, 30),
            UiHaptic::Confirm => (0.18, 0.28, 45),
            UiHaptic::Back => (0.13, 0.12, 26),
            UiHaptic::Blocked => (0.20, 0.14, 38),
        };
        let gain = self.rumble_gain.clamp(0.0, 1.5);
        let low = ((low_pct * gain).clamp(0.0, 0.45) * 65535.0).round() as u16;
        let high = ((high_pct * gain).clamp(0.0, 0.50) * 65535.0).round() as u16;
        self.rumble_active = true;
        let _ = slot.controller.set_rumble(low, high, dur_ms);
    }

    /// Applies an inbound Xbox `VibrationReport` to the active physical controller.
    ///
    /// Steam Deck OLED uses Linear Resonant Actuators (LRAs) without separate trigger motors,
    /// where Steam Input translates `low_frequency_rumble` (strong motor) much more forcefully
    /// than `high_frequency_rumble` (weak motor). To make rumble feel strong and tactile:
    /// 1. Explicitly stop rumble immediately when all 4 Xbox channels are 0%.
    /// 2. On Linux/SteamOS, cross-mix right motor + LT/RT impulse triggers into BOTH channels
    ///    (with heavy bias into the strong LRA channel) so gunfire, road texture, and trigger
    ///    haptics all hit with full weight.
    /// 3. Apply a steep LRA response curve (`powf(0.45) * rumble_gain` with activation floor)
    ///    and enforce a 120 ms minimum active pulse (2000 ms when Xbox sends `duration_ms == 0`
    ///    continuous rumble) so short bursts actually reach peak LRA resonance.
    pub fn apply_vibration(&mut self, vib: VibrationReport) {
        if self.controllers.is_empty() {
            return;
        }

        let all_zero = vib.left_motor_percent <= 0.001
            && vib.right_motor_percent <= 0.001
            && vib.left_trigger_motor_percent <= 0.001
            && vib.right_trigger_motor_percent <= 0.001;
        if all_zero || self.rumble_gain <= 0.0 {
            if self.rumble_active || self.trigger_rumble_active {
                self.stop_rumble();
            }
            return;
        }

        let target_id = self
            .active_instance_id
            .filter(|id| self.controllers.contains_key(id))
            .or_else(|| self.controllers.keys().min().copied());
        let Some(id) = target_id else {
            return;
        };
        let Some(slot) = self.controllers.get_mut(&id) else {
            return;
        };
        let ctrl = &mut slot.controller;

        let cycles = u32::from(vib.repeat_count).saturating_add(1);
        let raw_duration_ms = if vib.duration_ms == 0 {
            // Xbox continuous rumble until explicit 0% stop packet
            2000
        } else {
            u32::from(vib.duration_ms).saturating_mul(cycles)
        };
        let min_active_ms = if cfg!(target_os = "linux") { 120 } else { 40 };
        let duration_ms = raw_duration_ms.clamp(min_active_ms, 2500);

        let (left_raw, right_raw) = if cfg!(target_os = "linux") {
            // Steam Deck OLED LRA cross-mix: ensure right-motor and trigger-motor events
            // also fire the strong low-frequency LRA synthesis channel.
            let l = vib
                .left_motor_percent
                .max(vib.left_trigger_motor_percent * 0.95)
                .max(vib.right_motor_percent * 0.75)
                .max(vib.right_trigger_motor_percent * 0.75);
            let r = vib
                .right_motor_percent
                .max(vib.right_trigger_motor_percent * 0.95)
                .max(vib.left_motor_percent * 0.55)
                .max(vib.left_trigger_motor_percent * 0.55);
            (l, r)
        } else {
            let l = vib
                .left_motor_percent
                .max(vib.left_trigger_motor_percent * 0.85);
            let r = vib
                .right_motor_percent
                .max(vib.right_trigger_motor_percent * 0.85);
            (l, r)
        };

        let low = shape_rumble_motor(left_raw, self.rumble_gain);
        let high = shape_rumble_motor(right_raw, self.rumble_gain);
        let _ = ctrl.set_rumble(low, high, duration_ms);
        self.rumble_active = true;

        let lt = shape_rumble_motor(vib.left_trigger_motor_percent, self.rumble_gain);
        let rt = shape_rumble_motor(vib.right_trigger_motor_percent, self.rumble_gain);
        if lt > 0 || rt > 0 {
            let _ = ctrl.set_rumble_triggers(lt, rt, duration_ms);
            self.trigger_rumble_active = true;
        } else if self.trigger_rumble_active {
            let _ = ctrl.set_rumble_triggers(0, 0, 0);
            self.trigger_rumble_active = false;
        }
    }

    fn build_merged_frame(&self) -> GamepadInputFrame {
        let (mut buttons, pad_lx, pad_ly, pad_rx, pad_ry, pad_lt, pad_rt) = merge_pad_states(
            self.controllers.values().map(|s| s.state),
            self.deadzone,
        );
        // Built-in Steam Deck controller chord: View + LB + RB -> Xbox Guide (Nexus) button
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
                Keycode::Up => buttons = buttons.union(GamepadButtons::DPAD_UP),
                Keycode::Down => buttons = buttons.union(GamepadButtons::DPAD_DOWN),
                Keycode::Left => buttons = buttons.union(GamepadButtons::DPAD_LEFT),
                Keycode::Right => buttons = buttons.union(GamepadButtons::DPAD_RIGHT),
                Keycode::Return | Keycode::Space => buttons = buttons.union(GamepadButtons::A),
                Keycode::Backspace | Keycode::Escape => buttons = buttons.union(GamepadButtons::B),
                Keycode::X => buttons = buttons.union(GamepadButtons::X),
                Keycode::Y => buttons = buttons.union(GamepadButtons::Y),
                Keycode::Q => buttons = buttons.union(GamepadButtons::LEFT_SHOULDER),
                Keycode::E => buttons = buttons.union(GamepadButtons::RIGHT_SHOULDER),
                Keycode::Tab => buttons = buttons.union(GamepadButtons::VIEW),
                Keycode::M => buttons = buttons.union(GamepadButtons::MENU),
                Keycode::P | Keycode::G | Keycode::Home => {
                    buttons = buttons.union(GamepadButtons::NEXUS)
                }
                Keycode::LShift => buttons = buttons.union(GamepadButtons::LEFT_THUMB),
                Keycode::RShift => buttons = buttons.union(GamepadButtons::RIGHT_THUMB),
                // WASD -> Left stick (SDL/W3C polarity: -1.0 = up, +1.0 = down)
                Keycode::W => kb_ly -= 1.0,
                Keycode::S => kb_ly += 1.0,
                Keycode::A => kb_lx -= 1.0,
                Keycode::D => kb_lx += 1.0,
                // IJKL -> Right stick
                Keycode::I => kb_ry -= 1.0,
                Keycode::K => kb_ry += 1.0,
                Keycode::J => kb_rx -= 1.0,
                Keycode::L => kb_rx += 1.0,
                // 1 / 3 -> Left / Right Triggers
                Keycode::Num1 => kb_lt = 1.0,
                Keycode::Num3 => kb_rt = 1.0,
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

fn merge_pad_states(
    states: impl IntoIterator<Item = PadRawState>,
    deadzone: f32,
) -> (GamepadButtons, f32, f32, f32, f32, f32, f32) {
    let mut buttons = GamepadButtons::NONE;
    let mut lx = 0.0f32;
    let mut ly = 0.0f32;
    let mut rx = 0.0f32;
    let mut ry = 0.0f32;
    let mut lt = 0.0f32;
    let mut rt = 0.0f32;

    for st in states {
        buttons = buttons.union(st.buttons);
        let (slx, sly) = apply_radial_deadzone(st.lx, st.ly, deadzone);
        let (srx, sry) = apply_radial_deadzone(st.rx, st.ry, deadzone);
        lx = pick_stronger_axis(lx, slx);
        ly = pick_stronger_axis(ly, sly);
        rx = pick_stronger_axis(rx, srx);
        ry = pick_stronger_axis(ry, sry);
        lt = lt.max(st.lt);
        rt = rt.max(st.rt);
    }

    (buttons, lx, ly, rx, ry, lt, rt)
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn map_sdl_button(btn: Button) -> Option<GamepadButtons> {
    match btn {
        Button::A => Some(GamepadButtons::A),
        Button::B => Some(GamepadButtons::B),
        Button::X => Some(GamepadButtons::X),
        Button::Y => Some(GamepadButtons::Y),
        Button::Back => Some(GamepadButtons::VIEW),
        Button::Guide => Some(GamepadButtons::NEXUS),
        Button::Start => Some(GamepadButtons::MENU),
        Button::LeftStick => Some(GamepadButtons::LEFT_THUMB),
        Button::RightStick => Some(GamepadButtons::RIGHT_THUMB),
        Button::LeftShoulder => Some(GamepadButtons::LEFT_SHOULDER),
        Button::RightShoulder => Some(GamepadButtons::RIGHT_SHOULDER),
        Button::DPadUp => Some(GamepadButtons::DPAD_UP),
        Button::DPadDown => Some(GamepadButtons::DPAD_DOWN),
        Button::DPadLeft => Some(GamepadButtons::DPAD_LEFT),
        Button::DPadRight => Some(GamepadButtons::DPAD_RIGHT),
        _ => None,
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn normalize_sdl_stick(raw: i16) -> f32 {
    if raw >= 0 {
        f32::from(raw) / 32767.0
    } else {
        (f32::from(raw) / 32768.0).clamp(-1.0, 1.0)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "android")))]
fn normalize_sdl_trigger(raw: i16) -> f32 {
    (f32::from(raw.max(0)) / 32767.0).clamp(0.0, 1.0)
}

fn pick_stronger_axis(a: f32, b: f32) -> f32 {
    if b.abs() > a.abs() { b } else { a }
}

/// Applies a steep tactile nonlinear response curve (`v^0.45 * gain` with subtle activation floor)
/// so light/medium Xbox ERM motor levels hit with strong, punchy resonance on Steam Deck OLED LRAs.
pub fn shape_rumble_motor(percent: f32, gain: f32) -> u16 {
    let clamped = percent.clamp(0.0, 1.0);
    if clamped <= 0.001 || gain <= 0.0 {
        return 0;
    }
    let curved = clamped.powf(0.45).max(0.22);
    let boosted = (curved * gain).clamp(0.0, 1.0);
    (boosted * 65535.0).round() as u16
}

/// Smooth radial deadzone with linear outer rescale so stick deflection starts smoothly at 0.
pub fn apply_radial_deadzone(x: f32, y: f32, deadzone: f32) -> (f32, f32) {
    let mag = (x * x + y * y).sqrt();
    if mag <= deadzone || mag < 1e-6 {
        return (0.0, 0.0);
    }
    let clamped_mag = mag.min(1.0);
    let scaled = ((clamped_mag - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0);
    let factor = scaled / mag;
    ((x * factor).clamp(-1.0, 1.0), (y * factor).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_deadzone_zeroes_drift_and_rescales_smoothly() {
        assert_eq!(apply_radial_deadzone(0.05, -0.05, 0.10), (0.0, 0.0));
        let (x, y) = apply_radial_deadzone(1.0, 0.0, 0.10);
        assert!((x - 1.0).abs() < 1e-5);
        assert!(y.abs() < 1e-5);
        let (mx, my) = apply_radial_deadzone(0.55, 0.0, 0.10);
        assert!((mx - 0.5).abs() < 1e-5);
        assert!(my.abs() < 1e-5);
    }

    #[test]
    fn rumble_curve_boosts_steam_deck_lra_and_respects_zero() {
        assert_eq!(shape_rumble_motor(0.0, 2.2), 0);
        // 15% ERM rumble with 2.2x LRA boost -> >90% tactile output so light Xbox effects feel punchy
        let low = shape_rumble_motor(0.15, 2.2);
        assert!(low > 55_000, "expected strong LRA boost, got {low}");
        assert_eq!(shape_rumble_motor(1.0, 2.2), 65_535);
    }

    #[cfg(not(any(target_os = "macos", target_os = "android")))]
    #[test]
    fn maps_all_15_xbox_buttons_from_sdl2() {
        let all = [
            (Button::Guide, GamepadButtons::NEXUS),
            (Button::Start, GamepadButtons::MENU),
            (Button::Back, GamepadButtons::VIEW),
            (Button::A, GamepadButtons::A),
            (Button::B, GamepadButtons::B),
            (Button::X, GamepadButtons::X),
            (Button::Y, GamepadButtons::Y),
            (Button::DPadUp, GamepadButtons::DPAD_UP),
            (Button::DPadDown, GamepadButtons::DPAD_DOWN),
            (Button::DPadLeft, GamepadButtons::DPAD_LEFT),
            (Button::DPadRight, GamepadButtons::DPAD_RIGHT),
            (Button::LeftShoulder, GamepadButtons::LEFT_SHOULDER),
            (Button::RightShoulder, GamepadButtons::RIGHT_SHOULDER),
            (Button::LeftStick, GamepadButtons::LEFT_THUMB),
            (Button::RightStick, GamepadButtons::RIGHT_THUMB),
        ];
        for (sdl_btn, xbox_btn) in all {
            assert_eq!(map_sdl_button(sdl_btn), Some(xbox_btn));
        }
    }

    #[test]
    fn merges_multiple_controllers_so_secondary_steam_virtual_pad_always_works() {
        let idle_deck = PadRawState::default();
        let active_virtual = PadRawState {
            buttons: GamepadButtons::A.union(GamepadButtons::DPAD_RIGHT),
            lx: 0.8,
            ly: -0.5,
            rt: 0.9,
            ..Default::default()
        };
        let (btns, lx, ly, rx, ry, lt, rt) =
            merge_pad_states([idle_deck, active_virtual], 0.08);
        assert!(btns.0 & GamepadButtons::A.0 != 0);
        assert!(btns.0 & GamepadButtons::DPAD_RIGHT.0 != 0);
        assert!(lx > 0.7);
        assert!(ly < -0.4);
        assert_eq!(rx, 0.0);
        assert_eq!(ry, 0.0);
        assert_eq!(lt, 0.0);
        assert!((rt - 0.9).abs() < 1e-5);
    }
}
