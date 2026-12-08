use std::net::SocketAddr;
use std::time::{Duration, Instant};
use str0m::channel::ChannelConfig;
use str0m::change::SdpAnswer;
use str0m::media::{Direction, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, RtcConfig};
use xboxstream::protocol::{control, input, message};
use xboxstream::webrtc::sdp::optimize_local_offer_sdp;

/// Verifies our exact str0m 0.26 client setup (H.264 High Profile priority, b=AS/b=TIAS
/// injection, RecvOnly audio/video, ordered controlV1/1.0/messageV1/chatV1 DataChannels,
/// messageV1 Handshake -> HandshakeAck -> controlV1 -> binary 38-byte gamepad packet)
/// against a simulated local Xbox peer over in-memory loopback.
#[test]
fn str0m_xhome_sdp_ice_and_datachannel_handshake_loopback() {
    let mut now = Instant::now();
    let client_addr: SocketAddr = "192.168.50.10:54000".parse().unwrap();
    let xbox_addr: SocketAddr = "192.168.50.20:9002".parse().unwrap();

    // Build client Rtc exactly like src/webrtc/mod.rs
    let mut client_cfg = RtcConfig::new()
        .clear_codecs()
        .enable_opus(true, false)
        .set_rtp_mode(true);
    {
        let cc = client_cfg.codec_config();
        cc.add_h264(114.into(), Some(115.into()), true, 0x64001f);
        cc.add_h264(123.into(), Some(119.into()), true, 0x4d001f);
        cc.add_h264(108.into(), Some(109.into()), true, 0x42e01f);
        cc.add_h264(127.into(), Some(121.into()), true, 0x42001f);
    }
    let mut client = client_cfg.build(now);
    client.add_local_candidate(Candidate::host(client_addr, Protocol::Udp).unwrap());

    // Build simulated Xbox peer
    let mut xbox = RtcConfig::new()
        .clear_codecs()
        .enable_opus(true, false)
        .enable_h264(true)
        .build(now);
    xbox.add_local_candidate(Candidate::host(xbox_addr, Protocol::Udp).unwrap());

    // Client creates offer with Audio + Video + 4 Xbox DataChannels
    let mut change = client.sdp_api();
    let _audio_mid = change.add_media(MediaKind::Audio, Direction::RecvOnly, None, None, None);
    let _video_mid = change.add_media(MediaKind::Video, Direction::RecvOnly, None, None, None);
    let control_id = change.add_channel_with_config(ChannelConfig {
        label: "control".into(),
        ordered: true,
        protocol: "controlV1".into(),
        ..Default::default()
    });
    let input_id = change.add_channel_with_config(ChannelConfig {
        label: "input".into(),
        ordered: true,
        protocol: "1.0".into(),
        ..Default::default()
    });
    let message_id = change.add_channel_with_config(ChannelConfig {
        label: "message".into(),
        ordered: true,
        protocol: "messageV1".into(),
        ..Default::default()
    });
    let _chat_id = change.add_channel_with_config(ChannelConfig {
        label: "chat".into(),
        ordered: true,
        protocol: "chatV1".into(),
        ..Default::default()
    });

    let (offer, pending) = change.apply().expect("offer apply");
    let optimized_sdp = optimize_local_offer_sdp(&offer.to_sdp_string(), 30_000);
    assert!(optimized_sdp.contains("b=AS:30000"));
    assert!(optimized_sdp.contains("stereo=1"));

    // Xbox accepts the optimized offer and produces an answer
    let parsed_offer = str0m::change::SdpOffer::from_sdp_string(&optimized_sdp)
        .expect("optimized SDP offer must stay valid RFC SDP");
    let xbox_answer = xbox
        .sdp_api()
        .accept_offer(parsed_offer)
        .expect("xbox accept_offer");

    // Client accepts answer round-tripped through raw SDP string (like HTTP /sdp)
    let client_answer = SdpAnswer::from_sdp_string(&xbox_answer.to_sdp_string()).unwrap();
    client
        .sdp_api()
        .accept_answer(pending, client_answer)
        .expect("client accept_answer");

    // Exchange direct LAN host candidates
    client.add_remote_candidate(Candidate::host(xbox_addr, Protocol::Udp).unwrap());
    xbox.add_remote_candidate(Candidate::host(client_addr, Protocol::Udp).unwrap());

    // Pump both Sans-I/O engines in memory until ordered channels + binary gamepad arrive
    let mut client_msg_sent = false;
    let mut client_handshake_acked = false;
    let mut client_ctrl_sent = false;
    let mut client_input_sent = false;

    let mut xbox_got_auth = false;
    let mut xbox_got_gamepad_press = false;

    let mut xbox_msg_id = None;
    let mut xbox_ctrl_id = None;
    let mut xbox_inp_id = None;

    for _step in 0..400 {
        now += Duration::from_millis(10);

        // Drain client -> forward packets to xbox
        let mut to_xbox = Vec::new();
        loop {
            match client.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(t) => to_xbox.push(t),
                Output::Event(ev) => match ev {
                    Event::ChannelOpen(id, _) if id == message_id && !client_msg_sent => {
                        client_msg_sent = true;
                        let hs = message::handshake_json();
                        let _ = client.channel(message_id).unwrap().write(false, hs.as_bytes());
                    }
                    Event::ChannelData(cd) if cd.id == message_id => {
                        let txt = std::str::from_utf8(&cd.data).unwrap();
                        if let Some(message::MessageChannelAction::HandshakeAcked(_)) =
                            message::handle_inbound_message(txt, 2560, 1440)
                        {
                            client_handshake_acked = true;
                        }
                    }
                    _ => {}
                },
            }
        }

        if client_handshake_acked && !client_ctrl_sent {
            if let Some(mut ch) = client.channel(control_id) {
                client_ctrl_sent = true;
                let auth = control::authorization_request_json();
                let _ = ch.write(false, auth.as_bytes());
            }
        } else if client_ctrl_sent
            && !client_input_sent
            && let Some(mut ch) = client.channel(input_id)
        {
            client_input_sent = true;
            let frame = input::GamepadInputFrame::with_button(0, input::GamepadButtons::DPAD_RIGHT);
            let pkt = input::encode_gamepad_packet(1, 100.0, &[frame], &[]);
            let _ = ch.write(true, &pkt);
        }

        for t in to_xbox {
            let raw: &[u8] = &t.contents;
            if let Ok(contents) = raw.try_into() {
                xbox.handle_input(Input::Receive(
                    now,
                    Receive {
                        proto: Protocol::Udp,
                        source: t.source,
                        destination: t.destination,
                        contents,
                    },
                ))
                .unwrap();
            }
        }
        xbox.handle_input(Input::Timeout(now)).unwrap();

        // Drain xbox -> forward packets to client
        let mut to_client = Vec::new();
        loop {
            match xbox.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(t) => to_client.push(t),
                Output::Event(ev) => match ev {
                    Event::ChannelOpen(id, label) => match label.as_str() {
                        "message" => xbox_msg_id = Some(id),
                        "control" => xbox_ctrl_id = Some(id),
                        "input" => xbox_inp_id = Some(id),
                        _ => {}
                    },
                    Event::ChannelData(cd) => {
                        if Some(cd.id) == xbox_msg_id {
                            let txt = std::str::from_utf8(&cd.data).unwrap();
                            if txt.contains("\"Handshake\"") {
                                let ack = r#"{"type":"HandshakeAck","version":"messageV1","id":"1","cv":"0"}"#;
                                let _ = xbox.channel(cd.id).unwrap().write(false, ack.as_bytes());
                            }
                        } else if Some(cd.id) == xbox_ctrl_id {
                            let txt = std::str::from_utf8(&cd.data).unwrap();
                            if txt.contains("authorizationRequest") {
                                xbox_got_auth = true;
                            }
                        } else if Some(cd.id) == xbox_inp_id {
                            // Verify exact 38-byte binary gamepad packet arrived intact
                            if cd.data.len() == 38
                                && u16::from_le_bytes([cd.data[16], cd.data[17]])
                                    == input::GamepadButtons::DPAD_RIGHT.0
                            {
                                xbox_got_gamepad_press = true;
                            }
                        }
                    }
                    _ => {}
                },
            }
        }

        for t in to_client {
            let raw: &[u8] = &t.contents;
            if let Ok(contents) = raw.try_into() {
                client
                    .handle_input(Input::Receive(
                        now,
                        Receive {
                            proto: Protocol::Udp,
                            source: t.source,
                            destination: t.destination,
                            contents,
                        },
                    ))
                    .unwrap();
            }
        }
        client.handle_input(Input::Timeout(now)).unwrap();

        if xbox_got_auth && xbox_got_gamepad_press {
            break;
        }
    }

    assert!(client_handshake_acked, "messageV1 HandshakeAck did not complete");
    assert!(xbox_got_auth, "controlV1 authorizationRequest did not arrive");
    assert!(xbox_got_gamepad_press, "binary 38-byte gamepad packet did not arrive");
}
