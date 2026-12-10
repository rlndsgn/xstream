use anyhow::{Result, bail};

/// Wire-format ReportType bitmask (`u16` little-endian at offset 0 of every input packet).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReportType(pub u16);

impl ReportType {
    pub const NONE: Self = Self(0);
    pub const METADATA: Self = Self(1 << 0); // 1
    pub const GAMEPAD: Self = Self(1 << 1); // 2
    pub const POINTER: Self = Self(1 << 2); // 4
    pub const CLIENT_METADATA: Self = Self(1 << 3); // 8
    pub const SERVER_METADATA: Self = Self(1 << 4); // 16
    pub const MOUSE: Self = Self(1 << 5); // 32
    pub const KEYBOARD: Self = Self(1 << 6); // 64
    pub const VIBRATION: Self = Self(1 << 7); // 128
    pub const SENSOR: Self = Self(1 << 8); // 256
    pub const UNRELIABLE_INPUT: Self = Self(1 << 9); // 512
    pub const UNRELIABLE_ACK: Self = Self(1 << 10); // 1024

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Xbox button bitmask (`u16` little-endian) matching `xbox-xcloud-player` / `InputPacket.swift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GamepadButtons(pub u16);

impl GamepadButtons {
    pub const NONE: Self = Self(0);
    // Bit 0 is reserved/unused on the Xbox xHome/xCloud wire protocol.
    pub const NEXUS: Self = Self(1 << 1);
    pub const MENU: Self = Self(1 << 2);
    pub const VIEW: Self = Self(1 << 3);
    pub const A: Self = Self(1 << 4);
    pub const B: Self = Self(1 << 5);
    pub const X: Self = Self(1 << 6);
    pub const Y: Self = Self(1 << 7);
    pub const DPAD_UP: Self = Self(1 << 8);
    pub const DPAD_DOWN: Self = Self(1 << 9);
    pub const DPAD_LEFT: Self = Self(1 << 10);
    pub const DPAD_RIGHT: Self = Self(1 << 11);
    pub const LEFT_SHOULDER: Self = Self(1 << 12);
    pub const RIGHT_SHOULDER: Self = Self(1 << 13);
    pub const LEFT_THUMB: Self = Self(1 << 14);
    pub const RIGHT_THUMB: Self = Self(1 << 15);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn parse_name(name: &str) -> Result<Self> {
        let normalized = name.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "nexus" | "xbox" | "guide" | "home" => Ok(Self::NEXUS),
            "menu" | "start" => Ok(Self::MENU),
            "view" | "select" | "back" => Ok(Self::VIEW),
            "a" => Ok(Self::A),
            "b" => Ok(Self::B),
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "up" | "dpad-up" => Ok(Self::DPAD_UP),
            "down" | "dpad-down" => Ok(Self::DPAD_DOWN),
            "left" | "dpad-left" => Ok(Self::DPAD_LEFT),
            "right" | "dpad-right" => Ok(Self::DPAD_RIGHT),
            "lb" | "left-shoulder" | "left-bumper" => Ok(Self::LEFT_SHOULDER),
            "rb" | "right-shoulder" | "right-bumper" => Ok(Self::RIGHT_SHOULDER),
            "ls" | "l3" | "left-thumb" => Ok(Self::LEFT_THUMB),
            "rs" | "r3" | "right-thumb" => Ok(Self::RIGHT_THUMB),
            other => bail!(
                "Unknown Xbox button `{other}`. Valid names: nexus, menu, view, a, b, x, y, dpad-up, dpad-down, dpad-left, dpad-right, lb, rb, ls, rs"
            ),
        }
    }
}

/// Normalized controller state for a single Xbox gamepad frame (serializes to 23 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GamepadInputFrame {
    pub gamepad_index: u8,
    pub buttons: GamepadButtons,
    /// Left stick X in `[-1.0, 1.0]` (`-1.0` = left, `+1.0` = right).
    pub left_thumb_x: f32,
    /// Left stick Y in `[-1.0, 1.0]` (`-1.0` = up, `+1.0` = down, matching SDL2 / W3C Gamepad;
    /// wire format negates Y so `+32767` = up on Xbox XInput).
    pub left_thumb_y: f32,
    /// Right stick X in `[-1.0, 1.0]` (`-1.0` = left, `+1.0` = right).
    pub right_thumb_x: f32,
    /// Right stick Y in `[-1.0, 1.0]` (`-1.0` = up, `+1.0` = down; wire format negates Y).
    pub right_thumb_y: f32,
    /// Left trigger in `[0.0, 1.0]`.
    pub left_trigger: f32,
    /// Right trigger in `[0.0, 1.0]`.
    pub right_trigger: f32,
}

impl GamepadInputFrame {
    pub fn neutral(gamepad_index: u8) -> Self {
        Self {
            gamepad_index,
            ..Default::default()
        }
    }

    pub fn with_button(gamepad_index: u8, buttons: GamepadButtons) -> Self {
        Self {
            gamepad_index,
            buttons,
            ..Default::default()
        }
    }
}

/// Optional frame timing metadata piggybacked onto outbound input packets (28 bytes/frame).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameTimingMetadata {
    pub server_data_key: u32,
    pub first_frame_packet_arrival_time_ms: u32,
    pub frame_submitted_time_ms: u32,
    pub frame_decoded_time_ms: u32,
    pub frame_rendered_time_ms: u32,
}

/// Inbound rumble/haptics command received from the Xbox console over the `input` DataChannel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VibrationReport {
    pub gamepad_index: u8,
    pub left_motor_percent: f32,
    pub right_motor_percent: f32,
    pub left_trigger_motor_percent: f32,
    pub right_trigger_motor_percent: f32,
    pub duration_ms: u16,
    pub delay_ms: u16,
    pub repeat_count: u8,
}

/// Parsed inbound message received on the binary `input` DataChannel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InboundInputReport {
    Vibration(VibrationReport),
    ServerMetadata { width: u32, height: u32 },
    Unknown { report_type: u8, len: usize },
}

const HEADER_SIZE: usize = 14;
const GAMEPAD_FRAME_SIZE: usize = 23;
const METADATA_FRAME_SIZE: usize = 28;

fn write_header(buf: &mut Vec<u8>, report_type: ReportType, sequence: u32, uptime_ms: f64) {
    buf.extend_from_slice(&report_type.0.to_le_bytes());
    buf.extend_from_slice(&sequence.to_le_bytes());
    buf.extend_from_slice(&uptime_ms.to_le_bytes());
}

fn normalize_axis(value: f32) -> i16 {
    let clamped = value.clamp(-1.0, 1.0);
    (clamped * 32767.0) as i16
}

fn normalize_trigger(value: f32) -> u16 {
    let clamped = value.clamp(0.0, 1.0);
    (clamped * 65535.0) as u16
}

/// Builds the initial `ClientMetadata` packet sent once when the `input` channel opens (15 bytes).
pub fn encode_client_metadata(sequence: u32, uptime_ms: f64, max_touch_points: u8) -> Vec<u8> {
    let mut buf = Vec::with_capacity(HEADER_SIZE + 1);
    write_header(&mut buf, ReportType::CLIENT_METADATA, sequence, uptime_ms);
    buf.push(max_touch_points);
    buf
}

pub const SINGLE_GAMEPAD_PACKET_LEN: usize = HEADER_SIZE + 1 + GAMEPAD_FRAME_SIZE; // 38 bytes

/// Zero-allocation stack encoder for a single live gamepad report (38 bytes, 125-250 Hz hot path).
pub fn encode_single_gamepad_packet(
    sequence: u32,
    uptime_ms: f64,
    f: &GamepadInputFrame,
) -> [u8; SINGLE_GAMEPAD_PACKET_LEN] {
    let mut out = [0u8; SINGLE_GAMEPAD_PACKET_LEN];
    out[0..2].copy_from_slice(&ReportType::GAMEPAD.0.to_le_bytes());
    out[2..6].copy_from_slice(&sequence.to_le_bytes());
    out[6..14].copy_from_slice(&uptime_ms.to_le_bytes());
    out[14] = 1; // 1 gamepad frame
    out[15] = f.gamepad_index;
    out[16..18].copy_from_slice(&f.buttons.0.to_le_bytes());
    out[18..20].copy_from_slice(&normalize_axis(f.left_thumb_x).to_le_bytes());
    out[20..22].copy_from_slice(&normalize_axis(-f.left_thumb_y).to_le_bytes());
    out[22..24].copy_from_slice(&normalize_axis(f.right_thumb_x).to_le_bytes());
    out[24..26].copy_from_slice(&normalize_axis(-f.right_thumb_y).to_le_bytes());
    out[26..28].copy_from_slice(&normalize_trigger(f.left_trigger).to_le_bytes());
    out[28..30].copy_from_slice(&normalize_trigger(f.right_trigger).to_le_bytes());
    out[30..34].copy_from_slice(&1u32.to_le_bytes());
    out[34..38].copy_from_slice(&1u32.to_be_bytes());
    out
}

/// Builds a binary gamepad (+ optional timing metadata) input packet matching `xbox-xcloud-player`.
pub fn encode_gamepad_packet(
    sequence: u32,
    uptime_ms: f64,
    frames: &[GamepadInputFrame],
    timing_frames: &[FrameTimingMetadata],
) -> Vec<u8> {
    let mut report_type = ReportType::NONE;
    let mut payload_len = 0usize;

    if !timing_frames.is_empty() {
        report_type = report_type.union(ReportType::METADATA);
        payload_len += 1 + timing_frames.len().min(255) * METADATA_FRAME_SIZE;
    }
    if !frames.is_empty() {
        report_type = report_type.union(ReportType::GAMEPAD);
        payload_len += 1 + frames.len().min(255) * GAMEPAD_FRAME_SIZE;
    }

    let mut buf = Vec::with_capacity(HEADER_SIZE + payload_len);
    write_header(&mut buf, report_type, sequence, uptime_ms);

    if !timing_frames.is_empty() {
        let count = timing_frames.len().min(255);
        buf.push(count as u8);
        let now_ms = uptime_ms as u32;
        for f in &timing_frames[..count] {
            buf.extend_from_slice(&f.server_data_key.to_le_bytes());
            buf.extend_from_slice(&f.first_frame_packet_arrival_time_ms.to_le_bytes());
            buf.extend_from_slice(&f.frame_submitted_time_ms.to_le_bytes());
            buf.extend_from_slice(&f.frame_decoded_time_ms.to_le_bytes());
            buf.extend_from_slice(&f.frame_rendered_time_ms.to_le_bytes());
            buf.extend_from_slice(&now_ms.to_le_bytes());
            buf.extend_from_slice(&now_ms.to_le_bytes());
        }
    }

    if !frames.is_empty() {
        let count = frames.len().min(255);
        buf.push(count as u8);
        for f in &frames[..count] {
            buf.push(f.gamepad_index);
            buf.extend_from_slice(&f.buttons.0.to_le_bytes());
            // Sticks (i16 LE, Y inverted)
            buf.extend_from_slice(&normalize_axis(f.left_thumb_x).to_le_bytes());
            buf.extend_from_slice(&normalize_axis(-f.left_thumb_y).to_le_bytes());
            buf.extend_from_slice(&normalize_axis(f.right_thumb_x).to_le_bytes());
            buf.extend_from_slice(&normalize_axis(-f.right_thumb_y).to_le_bytes());
            // Triggers (u16 LE)
            buf.extend_from_slice(&normalize_trigger(f.left_trigger).to_le_bytes());
            buf.extend_from_slice(&normalize_trigger(f.right_trigger).to_le_bytes());
            // PhysicalPhysicality (u32 LE = 1) + VirtualPhysicality (u32 BE = 1)
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&1u32.to_be_bytes());
        }
    }

    buf
}

/// Parses inbound binary reports sent by the Xbox over the `input` DataChannel.
pub fn parse_inbound_report(data: &[u8]) -> Option<InboundInputReport> {
    let &report_type = data.first()?;
    match report_type {
        128 => {
            if data.len() < 13 {
                return None;
            }
            let duration_ms = u16::from_le_bytes([data[8], data[9]]);
            let delay_ms = u16::from_le_bytes([data[10], data[11]]);
            Some(InboundInputReport::Vibration(VibrationReport {
                gamepad_index: data[3],
                left_motor_percent: f32::from(data[4]) / 100.0,
                right_motor_percent: f32::from(data[5]) / 100.0,
                left_trigger_motor_percent: f32::from(data[6]) / 100.0,
                right_trigger_motor_percent: f32::from(data[7]) / 100.0,
                duration_ms,
                delay_ms,
                repeat_count: data[12],
            }))
        }
        16 => {
            if data.len() < 10 {
                return None;
            }
            let height = u32::from_le_bytes([data[2], data[3], data[4], data[5]]);
            let width = u32::from_le_bytes([data[6], data[7], data[8], data[9]]);
            Some(InboundInputReport::ServerMetadata { width, height })
        }
        other => Some(InboundInputReport::Unknown {
            report_type: other,
            len: data.len(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_client_metadata_exact_bytes() {
        let pkt = encode_client_metadata(1, 1000.0, 1);
        assert_eq!(pkt.len(), 15);
        assert_eq!(u16::from_le_bytes([pkt[0], pkt[1]]), 8);
        assert_eq!(u32::from_le_bytes([pkt[2], pkt[3], pkt[4], pkt[5]]), 1);
        assert_eq!(f64::from_le_bytes(pkt[6..14].try_into().unwrap()), 1000.0);
        assert_eq!(pkt[14], 1);
    }

    #[test]
    fn single_gamepad_stack_encoder_matches_vec_encoder_byte_for_byte() {
        let frame = GamepadInputFrame {
            gamepad_index: 0,
            buttons: GamepadButtons::A
                .union(GamepadButtons::RIGHT_SHOULDER)
                .union(GamepadButtons::DPAD_UP),
            left_thumb_x: -0.75,
            left_thumb_y: 0.42,
            right_thumb_x: 1.0,
            right_thumb_y: -1.0,
            left_trigger: 0.33,
            right_trigger: 0.98,
        };
        let fast = encode_single_gamepad_packet(42, 12345.678, &frame);
        let vec = encode_gamepad_packet(42, 12345.678, &[frame], &[]);
        assert_eq!(fast.as_slice(), vec.as_slice());
    }

    #[test]
    fn encodes_gamepad_packet_exact_layout() {
        let frame = GamepadInputFrame {
            gamepad_index: 0,
            buttons: GamepadButtons::A.union(GamepadButtons::DPAD_RIGHT),
            left_thumb_x: 1.0,
            left_thumb_y: 1.0,
            right_thumb_x: 0.0,
            right_thumb_y: -1.0,
            left_trigger: 1.0,
            right_trigger: 0.0,
        };
        let pkt = encode_gamepad_packet(42, 2500.5, &[frame], &[]);
        // 14 header + 1 count + 23 frame = 38 bytes
        assert_eq!(pkt.len(), 38);
        assert_eq!(u16::from_le_bytes([pkt[0], pkt[1]]), ReportType::GAMEPAD.0);
        assert_eq!(u32::from_le_bytes([pkt[2], pkt[3], pkt[4], pkt[5]]), 42);
        assert_eq!(pkt[14], 1); // count
        assert_eq!(pkt[15], 0); // gamepad_index
        assert_eq!(
            u16::from_le_bytes([pkt[16], pkt[17]]),
            GamepadButtons::A.0 | GamepadButtons::DPAD_RIGHT.0
        );
        // Sticks: LX = +32767, LY inverted = -32767, RX = 0, RY inverted = +32767
        assert_eq!(i16::from_le_bytes([pkt[18], pkt[19]]), 32767);
        assert_eq!(i16::from_le_bytes([pkt[20], pkt[21]]), -32767);
        assert_eq!(i16::from_le_bytes([pkt[22], pkt[23]]), 0);
        assert_eq!(i16::from_le_bytes([pkt[24], pkt[25]]), 32767);
        // Triggers: LT = 65535, RT = 0
        assert_eq!(u16::from_le_bytes([pkt[26], pkt[27]]), 65535);
        assert_eq!(u16::from_le_bytes([pkt[28], pkt[29]]), 0);
        // PhysicalPhysicality (LE = 1), VirtualPhysicality (BE = 1)
        assert_eq!(&pkt[30..34], &[1, 0, 0, 0]);
        assert_eq!(&pkt[34..38], &[0, 0, 0, 1]);
    }

    #[test]
    fn parses_inbound_vibration_and_server_metadata() {
        let mut vib = vec![0u8; 13];
        vib[0] = 128;
        vib[3] = 0;
        vib[4] = 80;
        vib[5] = 40;
        vib[6] = 20;
        vib[7] = 10;
        vib[8..10].copy_from_slice(&250u16.to_le_bytes());
        vib[10..12].copy_from_slice(&15u16.to_le_bytes());
        vib[12] = 2;

        match parse_inbound_report(&vib) {
            Some(InboundInputReport::Vibration(r)) => {
                assert_eq!(r.gamepad_index, 0);
                assert!((r.left_motor_percent - 0.8).abs() < 0.01);
                assert_eq!(r.duration_ms, 250);
                assert_eq!(r.delay_ms, 15);
                assert_eq!(r.repeat_count, 2);
            }
            other => panic!("Expected Vibration, got {other:?}"),
        }

        let mut meta = vec![0u8; 10];
        meta[0] = 16;
        meta[2..6].copy_from_slice(&1440u32.to_le_bytes());
        meta[6..10].copy_from_slice(&2560u32.to_le_bytes());
        assert_eq!(
            parse_inbound_report(&meta),
            Some(InboundInputReport::ServerMetadata {
                width: 2560,
                height: 1440
            })
        );
    }
}
