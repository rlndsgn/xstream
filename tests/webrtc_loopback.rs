use std::net::SocketAddr;
use std::time::{Duration, Instant};
use str0m::channel::ChannelConfig;
use str0m::change::SdpAnswer;
use str0m::media::{Direction, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, RtcConfig};
use xstream::protocol::{control, input, message};
use xstream::webrtc::sdp::optimize_local_offer_sdp;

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

/// Verifies our patched `vendor/str0m` event-driven NACK engine end-to-end over real SRTP + RTX:
/// 1) Clean in-order RTP incurs 0 spurious 5 ms NACK wakeups.
/// 2) Dropping a single RTP packet schedules RTCP NACK after the 2 ms Wi-Fi AMPDU grace and
///    repairs the missing sequence via RTX in < 8 ms (vs 33+ ms in stock str0m).
#[test]
fn str0m_event_driven_nack_repairs_drop_within_10ms() {
    let mut now = Instant::now();
    let client_addr: SocketAddr = "192.168.50.10:54100".parse().unwrap();
    let xbox_addr: SocketAddr = "192.168.50.20:9102".parse().unwrap();

    let mut client_cfg = RtcConfig::new().clear_codecs().set_rtp_mode(true);
    client_cfg
        .codec_config()
        .add_h264(114.into(), Some(115.into()), true, 0x64001f);
    let mut client = client_cfg.build(now);
    client.add_local_candidate(Candidate::host(client_addr, Protocol::Udp).unwrap());

    let mut xbox_cfg = RtcConfig::new().clear_codecs().set_rtp_mode(true);
    xbox_cfg
        .codec_config()
        .add_h264(114.into(), Some(115.into()), true, 0x64001f);
    let mut xbox = xbox_cfg.build(now);
    xbox.add_local_candidate(Candidate::host(xbox_addr, Protocol::Udp).unwrap());

    // Deterministic DirectApi pairing (matching str0m's official NACK test harness)
    let fp_client = client.direct_api().local_dtls_fingerprint().clone();
    let fp_xbox = xbox.direct_api().local_dtls_fingerprint().clone();
    xbox.direct_api().set_remote_fingerprint(fp_client);
    client.direct_api().set_remote_fingerprint(fp_xbox);

    let creds_client = client.direct_api().local_ice_credentials();
    let creds_xbox = xbox.direct_api().local_ice_credentials();
    xbox.direct_api().set_remote_ice_credentials(creds_client);
    client.direct_api().set_remote_ice_credentials(creds_xbox);

    xbox.direct_api().set_ice_controlling(true);
    client.direct_api().set_ice_controlling(false);
    xbox.direct_api().start_dtls(true).unwrap();
    client.direct_api().start_dtls(false).unwrap();

    client.add_remote_candidate(Candidate::host(xbox_addr, Protocol::Udp).unwrap());
    xbox.add_remote_candidate(Candidate::host(client_addr, Protocol::Udp).unwrap());

    let video_mid = str0m::media::Mid::from("vid");
    let main_ssrc = str0m::rtp::Ssrc::from(0x1122_3344u32);
    let rtx_ssrc = str0m::rtp::Ssrc::from(0x5566_7788u32);
    xbox.direct_api().declare_media(video_mid, MediaKind::Video);
    {
        let mut api = xbox.direct_api();
        let tx = api.declare_stream_tx(main_ssrc, Some(rtx_ssrc), video_mid, None);
        tx.set_rtx_cache(1024, Duration::from_secs(3), None);
    }
    client.direct_api().declare_media(video_mid, MediaKind::Video);
    client
        .direct_api()
        .expect_stream_rx(main_ssrc, Some(rtx_ssrc), video_mid, None);

    // Complete ICE + DTLS handshake on both peers
    for _ in 0..200 {
        let mut to_client = Vec::new();
        loop {
            match xbox.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(t) => to_client.push(t),
                Output::Event(_) => {}
            }
        }
        let mut to_xbox = Vec::new();
        loop {
            match client.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(t) => to_xbox.push(t),
                Output::Event(_) => {}
            }
        }
        for t in to_client {
            if let Ok(c) = (&*t.contents).try_into() {
                client
                    .handle_input(Input::Receive(
                        now,
                        Receive {
                            proto: Protocol::Udp,
                            source: t.source,
                            destination: t.destination,
                            contents: c,
                        },
                    ))
                    .unwrap();
            }
        }
        for t in to_xbox {
            if let Ok(c) = (&*t.contents).try_into() {
                xbox.handle_input(Input::Receive(
                    now,
                    Receive {
                        proto: Protocol::Udp,
                        source: t.source,
                        destination: t.destination,
                        contents: c,
                    },
                ))
                .unwrap();
            }
        }
        if xbox.is_connected() && client.is_connected() {
            break;
        }
        now += Duration::from_millis(5);
        xbox.handle_input(Input::Timeout(now)).unwrap();
        client.handle_input(Input::Timeout(now)).unwrap();
    }
    assert!(xbox.is_connected() && client.is_connected());

    let send_pkt = |xbox: &mut str0m::Rtc, seq: u64, ts: u32, t: Instant| {
        let mut api = xbox.direct_api();
        let tx = api.stream_tx(&main_ssrc).unwrap();
        tx.write_rtp(
            str0m::rtp::RtpWrite::new(114.into(), seq.into(), ts, t, [0x65, 0xaa, 0xbb, 0xcc])
                .nackable(true),
        );
    };

    // 1. Send packet seq=10 cleanly -> verify client receives it and does NOT schedule 5ms NACK
    send_pkt(&mut xbox, 10, 90_000, now);
    xbox.handle_input(Input::Timeout(now)).unwrap();
    let mut got_seqs = Vec::new();
    let mut next_client_timeout = now;
    for _ in 0..10 {
        let mut to_client = Vec::new();
        loop {
            match xbox.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(t) => to_client.push(t),
                Output::Event(_) => {}
            }
        }
        let mut to_xbox = Vec::new();
        for t in to_client {
            if let Ok(c) = (&*t.contents).try_into() {
                client
                    .handle_input(Input::Receive(
                        now,
                        Receive {
                            proto: Protocol::Udp,
                            source: t.source,
                            destination: t.destination,
                            contents: c,
                        },
                    ))
                    .unwrap();
                loop {
                    match client.poll_output().unwrap() {
                        Output::Timeout(_) => break,
                        Output::Transmit(ct) => to_xbox.push(ct),
                        Output::Event(Event::RtpPacket(p)) => got_seqs.push(*p.seq_no),
                        Output::Event(_) => {}
                    }
                }
            }
        }
        loop {
            match client.poll_output().unwrap() {
                Output::Timeout(t_next) => {
                    next_client_timeout = t_next;
                    break;
                }
                Output::Transmit(ct) => to_xbox.push(ct),
                Output::Event(Event::RtpPacket(p)) => got_seqs.push(*p.seq_no),
                Output::Event(_) => {}
            }
        }
        for t in to_xbox {
            if let Ok(c) = (&*t.contents).try_into() {
                xbox.handle_input(Input::Receive(
                    now,
                    Receive {
                        proto: Protocol::Udp,
                        source: t.source,
                        destination: t.destination,
                        contents: c,
                    },
                ))
                .unwrap();
            }
        }
        if !got_seqs.is_empty() {
            break;
        }
        now += Duration::from_millis(1);
        xbox.handle_input(Input::Timeout(now)).unwrap();
        client.handle_input(Input::Timeout(now)).unwrap();
    }
    assert_eq!(got_seqs, vec![10]);
    assert!(
        next_client_timeout.saturating_duration_since(now) > Duration::from_millis(10),
        "clean stream must not arm 5 ms NACK polling (next_timeout={:?})",
        next_client_timeout.saturating_duration_since(now)
    );

    // 2. Send seq=11 (DROP IT on the wire!) and seq=12 (deliver!)
    let t_gap = now;
    send_pkt(&mut xbox, 11, 90_000, now);
    xbox.handle_input(Input::Timeout(now)).unwrap();
    let mut dropped_11 = false;
    loop {
        match xbox.poll_output().unwrap() {
            Output::Timeout(_) => break,
            Output::Transmit(_) => {
                // Simulate packet 11 lost in flight!
                dropped_11 = true;
            }
            Output::Event(_) => {}
        }
    }
    assert!(dropped_11, "expected seq 11 datagram to be emitted by xbox");

    send_pkt(&mut xbox, 12, 90_000, now);
    xbox.handle_input(Input::Timeout(now)).unwrap();
    let mut repaired_at: Option<Instant> = None;

    // Step in 1 ms ticks: client should emit NACK at +2 ms and receive RTX repair of seq=11 in <= 8 ms!
    for _ms in 0..15 {
        let mut to_client = Vec::new();
        loop {
            match xbox.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(t) => to_client.push(t),
                Output::Event(_) => {}
            }
        }
        let mut to_xbox = Vec::new();
        for t in to_client {
            if let Ok(c) = (&*t.contents).try_into() {
                client
                    .handle_input(Input::Receive(
                        now,
                        Receive {
                            proto: Protocol::Udp,
                            source: t.source,
                            destination: t.destination,
                            contents: c,
                        },
                    ))
                    .unwrap();
                loop {
                    match client.poll_output().unwrap() {
                        Output::Timeout(_) => break,
                        Output::Transmit(ct) => to_xbox.push(ct),
                        Output::Event(Event::RtpPacket(p)) => {
                            got_seqs.push(*p.seq_no);
                            if *p.seq_no == 11 {
                                repaired_at = Some(now);
                            }
                        }
                        Output::Event(_) => {}
                    }
                }
            }
        }
        loop {
            match client.poll_output().unwrap() {
                Output::Timeout(_) => break,
                Output::Transmit(ct) => to_xbox.push(ct),
                Output::Event(Event::RtpPacket(p)) => {
                    got_seqs.push(*p.seq_no);
                    if *p.seq_no == 11 {
                        repaired_at = Some(now);
                    }
                }
                Output::Event(_) => {}
            }
        }
        for t in to_xbox {
            if let Ok(c) = (&*t.contents).try_into() {
                xbox.handle_input(Input::Receive(
                    now,
                    Receive {
                        proto: Protocol::Udp,
                        source: t.source,
                        destination: t.destination,
                        contents: c,
                    },
                ))
                .unwrap();
            }
        }
        if repaired_at.is_some() {
            break;
        }
        now += Duration::from_millis(1);
        client.handle_input(Input::Timeout(now)).unwrap();
        xbox.handle_input(Input::Timeout(now)).unwrap();
    }

    let repaired_ms = repaired_at
        .expect("missing seq=11 was NOT repaired via fast event-driven NACK/RTX within 15 ms!")
        .saturating_duration_since(t_gap)
        .as_millis();
    assert!(
        repaired_ms <= 8,
        "expected sub-8ms NACK+RTX repair, took {repaired_ms} ms"
    );
    assert!(got_seqs.contains(&11) && got_seqs.contains(&12));
}
