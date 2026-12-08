use serde_json::{Value, json};
use uuid::Uuid;

const HANDSHAKE_ID: &str = "be0bfc6d-1e83-4c8a-90ed-fa8601c5a179";
const CLIENT_APP_INSTALL_ID: &str = "c97d7ee0-73b2-4239-bf1d-9d805a338429";

/// Action produced when processing an inbound JSON text message on `messageV1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageChannelAction {
    /// Server acknowledged `messageV1` handshake; client should send initial config and start deferred channels.
    HandshakeAcked(Vec<String>),
    /// Send a `TransactionComplete` reply back over `messageV1`.
    Reply(String),
    /// Server requested session termination (includes `TransactionComplete` reply to flush before closing).
    ServerDisconnect(String),
    /// Informational protocol message.
    Info { msg_type: String, target: Option<String> },
}

pub fn handshake_json() -> String {
    json!({
        "type": "Handshake",
        "version": "messageV1",
        "id": HANDSHAKE_ID,
        "cv": "0",
    })
    .to_string()
}

fn generated_message(target: &str, content: Value) -> String {
    json!({
        "type": "Message",
        "content": content.to_string(),
        "id": Uuid::new_v4().to_string(),
        "target": target,
        "cv": "",
    })
    .to_string()
}

pub fn dimensions_changed_json(width: u32, height: u32) -> String {
    generated_message(
        "/streaming/characteristics/dimensionschanged",
        json!({
            "horizontal": width,
            "vertical": height,
            "preferredWidth": width,
            "preferredHeight": height,
            "safeAreaLeft": 0,
            "safeAreaTop": 0,
            "safeAreaRight": width,
            "safeAreaBottom": height,
            "supportsCustomResolution": true,
        }),
    )
}

pub fn initial_client_config_messages(width: u32, height: u32) -> Vec<String> {
    vec![
        generated_message(
            "/streaming/systemUi/configuration",
            json!({
                "version": [0, 2, 0],
                "systemUis": [],
            }),
        ),
        generated_message(
            "/streaming/properties/clientappinstallidchanged",
            json!({
                "clientAppInstallId": CLIENT_APP_INSTALL_ID,
            }),
        ),
        generated_message(
            "/streaming/characteristics/orientationchanged",
            json!({ "orientation": 0 }),
        ),
        generated_message(
            "/streaming/characteristics/touchinputenabledchanged",
            json!({ "touchInputEnabled": false }),
        ),
        generated_message("/streaming/characteristics/clientdevicecapabilities", json!({})),
        dimensions_changed_json(width, height),
    ]
}

fn transaction_complete_json(id: &str, content: &str) -> String {
    json!({
        "type": "TransactionComplete",
        "content": content,
        "id": id,
        "cv": "",
    })
    .to_string()
}

/// Processes a raw UTF-8 JSON envelope received on `messageV1`.
pub fn handle_inbound_message(
    raw: &str,
    preferred_width: u32,
    preferred_height: u32,
) -> Option<MessageChannelAction> {
    let obj: Value = serde_json::from_str(raw).ok()?;
    let msg_type = obj.get("type")?.as_str()?;

    match msg_type {
        "HandshakeAck" => Some(MessageChannelAction::HandshakeAcked(
            initial_client_config_messages(preferred_width, preferred_height),
        )),
        "TransactionStart" | "Message" => {
            let target = obj.get("target").and_then(|v| v.as_str());
            let id = obj.get("id").and_then(|v| v.as_str());
            if let (Some(target), Some(id)) = (target, id) {
                match target {
                    "/streaming/sessionLifetimeManagement/serverInitiatedDisconnect" => {
                        return Some(MessageChannelAction::ServerDisconnect(
                            transaction_complete_json(id, ""),
                        ));
                    }
                    "/streaming/systemUi/messages/ShowMessageDialog" => {
                        return Some(MessageChannelAction::Reply(transaction_complete_json(
                            id,
                            r#"{"Result":0}"#,
                        )));
                    }
                    _ => {}
                }
            }
            Some(MessageChannelAction::Info {
                msg_type: msg_type.to_string(),
                target: target.map(str::to_string),
            })
        }
        other => Some(MessageChannelAction::Info {
            msg_type: other.to_string(),
            target: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handshake_ack_emits_six_initial_config_messages() {
        let action = handle_inbound_message(
            r#"{"type":"HandshakeAck","version":"messageV1","id":"abc","cv":"0"}"#,
            2560,
            1440,
        );
        match action {
            Some(MessageChannelAction::HandshakeAcked(msgs)) => {
                assert_eq!(msgs.len(), 6);
                assert!(msgs[5].contains("2560"));
                assert!(msgs[5].contains("1440"));
            }
            other => panic!("Unexpected action: {other:?}"),
        }
    }
}
