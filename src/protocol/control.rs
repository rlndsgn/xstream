use serde_json::json;

/// Fixed access key sent in `authorizationRequest` on the `controlV1` DataChannel.
pub const CONTROL_ACCESS_KEY: &str = "4BDB3609-C1F1-4195-9B37-FEFF45DA8B8E";

pub fn authorization_request_json() -> String {
    json!({
        "message": "authorizationRequest",
        "accessKey": CONTROL_ACCESS_KEY,
    })
    .to_string()
}

pub fn gamepad_changed_json(gamepad_index: u8, was_added: bool) -> String {
    json!({
        "message": "gamepadChanged",
        "gamepadIndex": gamepad_index,
        "wasAdded": was_added,
    })
    .to_string()
}

pub fn video_preference_json(width: u32, height: u32, max_fps: u32) -> String {
    json!({
        "message": "VideoPreference",
        "type": "VideoPreference",
        "resolution": { "width": width, "height": height },
        "dimensions": { "width": width, "height": height },
        "maxFPS": max_fps,
    })
    .to_string()
}

pub fn video_keyframe_requested_json(ifr_requested: bool) -> String {
    json!({
        "message": "videoKeyframeRequested",
        "ifrRequested": ifr_requested,
    })
    .to_string()
}
