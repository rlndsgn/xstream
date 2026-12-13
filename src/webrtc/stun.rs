//! Minimal zero-dependency RFC 5389 STUN Binding client for discovering our
//! public NAT-mapped IPv4 (`srflx`) address on the exact UDP socket used by `str0m`.
//!
//! Why this is essential for away-from-home Xbox Remote Play (`xHome`):
//! Both the client (e.g. Steam Deck / Mac / Quest at a remote location) and the
//! home Xbox sit behind residential NAT routers. Without exchanging our public
//! `srflx` candidate via `POST /ice`, the home Xbox never learns our remote
//! public IP:port, never punches an outbound pinhole through the home router,
//! and all inbound STUN checks from our client to the Xbox's `srflx` address
//! are silently dropped by the home NAT firewall until ICE times out.

use serde_json::Value;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::{UdpSocket, lookup_host};
use tracing::debug;

const STUN_BINDING_REQUEST: u16 = 0x0001;
const STUN_BINDING_SUCCESS_RESPONSE: u16 = 0x0101;
const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
const ATTR_MAPPED_ADDRESS: u16 = 0x0001;
const ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;

const DEFAULT_FALLBACK_STUN_SERVERS: &[&str] = &[
    "stun:relay.communication.microsoft.com:3478",
    "stun:stun.l.google.com:19302",
    "stun:stun.cloudflare.com:3478",
];

/// Extracts `serverDetails.stunServerAddresses` from Xbox's `GET /{session_path}/configuration` JSON,
/// appending reliable public fallbacks (deduplicated, preserving Xbox's preferred STUN server first).
pub fn extract_stun_servers(session_config: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = session_config
        .and_then(|v| v.get("serverDetails"))
        .and_then(|v| v.get("stunServerAddresses"))
        .and_then(|v| v.as_array())
    {
        for item in arr {
            if let Some(s) = item.as_str() {
                if let Some(host_port) = parse_stun_uri(s)
                    && !out.iter().any(|existing: &String| existing.eq_ignore_ascii_case(&host_port))
                {
                    out.push(host_port);
                }
            }
        }
    }
    for &fallback in DEFAULT_FALLBACK_STUN_SERVERS {
        if let Some(host_port) = parse_stun_uri(fallback)
            && !out.iter().any(|existing| existing.eq_ignore_ascii_case(&host_port))
        {
            out.push(host_port);
        }
    }
    out
}

/// Parses a `stun:host[:port]` or `host:port` string into `"host:port"` (defaulting port to 3478).
pub fn parse_stun_uri(uri: &str) -> Option<String> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rest = trimmed
        .strip_prefix("stun:")
        .or_else(|| trimmed.strip_prefix("STUN:"))
        .or_else(|| trimmed.strip_prefix("stuns:"))
        .unwrap_or(trimmed)
        .trim_start_matches("//");
    // Strip any query string (`?transport=udp`)
    let host_port = rest.split('?').next().unwrap_or(rest).trim();
    if host_port.is_empty() {
        return None;
    }
    if host_port.contains(':') {
        Some(host_port.to_string())
    } else {
        Some(format!("{host_port}:3478"))
    }
}

/// Builds a 20-byte RFC 5389 STUN Binding Request packet with the given 12-byte transaction ID.
pub fn build_binding_request(txn_id: &[u8; 12]) -> [u8; 20] {
    let mut pkt = [0u8; 20];
    pkt[0..2].copy_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    pkt[2..4].copy_from_slice(&0u16.to_be_bytes()); // message length = 0
    pkt[4..8].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt[8..20].copy_from_slice(txn_id);
    pkt
}

/// Parses an RFC 5389 STUN Binding Success Response and extracts the mapped IPv4 `SocketAddr`
/// from `XOR-MAPPED-ADDRESS` (preferred) or `MAPPED-ADDRESS` (fallback).
pub fn parse_binding_response_ipv4(buf: &[u8], expected_txn_id: &[u8; 12]) -> Option<SocketAddrV4> {
    if buf.len() < 20 {
        return None;
    }
    let msg_type = u16::from_be_bytes([buf[0], buf[1]]);
    if msg_type != STUN_BINDING_SUCCESS_RESPONSE {
        return None;
    }
    let msg_len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
    let cookie = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    if cookie != STUN_MAGIC_COOKIE {
        return None;
    }
    if &buf[8..20] != expected_txn_id {
        return None;
    }
    let end = (20 + msg_len).min(buf.len());
    let mut offset = 20usize;
    let mut fallback_mapped: Option<SocketAddrV4> = None;

    while offset + 4 <= end {
        let attr_type = u16::from_be_bytes([buf[offset], buf[offset + 1]]);
        let attr_len = u16::from_be_bytes([buf[offset + 2], buf[offset + 3]]) as usize;
        offset += 4;
        if offset + attr_len > end {
            break;
        }
        let val = &buf[offset..offset + attr_len];

        if attr_type == ATTR_XOR_MAPPED_ADDRESS && val.len() >= 8 && val[1] == 0x01 {
            let xport = u16::from_be_bytes([val[2], val[3]]) ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
            let xip = u32::from_be_bytes([val[4], val[5], val[6], val[7]]) ^ STUN_MAGIC_COOKIE;
            let ip = Ipv4Addr::from(xip);
            if xport > 0 && !ip.is_unspecified() && !ip.is_loopback() {
                return Some(SocketAddrV4::new(ip, xport));
            }
        } else if attr_type == ATTR_MAPPED_ADDRESS && val.len() >= 8 && val[1] == 0x01 {
            let port = u16::from_be_bytes([val[2], val[3]]);
            let ip = Ipv4Addr::new(val[4], val[5], val[6], val[7]);
            if port > 0 && !ip.is_unspecified() && !ip.is_loopback() {
                fallback_mapped = Some(SocketAddrV4::new(ip, port));
            }
        }

        // RFC 5389 attributes are padded to 4-byte boundaries
        let padded = (attr_len + 3) & !3;
        offset = offset.saturating_add(padded);
    }

    fallback_mapped
}

fn generate_txn_id(seed_port: u16) -> [u8; 12] {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut id = [0u8; 12];
    let lo = (nanos as u64) ^ ((seed_port as u64) << 48) ^ 0x5853_5452_4541_4d21;
    let hi = ((nanos >> 64) as u32) ^ (std::process::id().wrapping_mul(0x9e37_79b9));
    id[0..8].copy_from_slice(&lo.to_be_bytes());
    id[8..12].copy_from_slice(&hi.to_be_bytes());
    id
}

/// Discovers our public NAT-mapped IPv4 `SocketAddr` by sending RFC 5389 STUN Binding Requests
/// over the **same bound `UdpSocket`** that `str0m` will use for ICE/DTLS/SRTP.
///
/// Queries up to 3 STUN servers in parallel (Xbox's configured Microsoft STUN server first),
/// retrying once after 200 ms, and returns as soon as the first valid response arrives (typically
/// 15–30 ms). Bounded strictly by `total_timeout` (e.g. 900 ms) so offline/LAN-only setups
/// never stall.
pub async fn discover_public_ipv4_srflx(
    udp: &UdpSocket,
    stun_servers: &[String],
    total_timeout: Duration,
) -> Option<(SocketAddrV4, String)> {
    let local_port = udp.local_addr().ok().map(|a| a.port()).unwrap_or(0);
    let deadline = Instant::now() + total_timeout;

    // Resolve up to 3 STUN servers concurrently (bounded to 400 ms so broken DNS cannot block startup)
    let mut resolved_targets: Vec<(SocketAddr, String)> = Vec::new();
    let dns_budget = total_timeout.min(Duration::from_millis(450));
    for server in stun_servers.iter().take(3) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let lookup_res = tokio::time::timeout(
            dns_budget.min(remaining),
            lookup_host(server.as_str()),
        )
        .await;
        if let Ok(Ok(addrs)) = lookup_res {
            if let Some(v4) = addrs.into_iter().find(|a| matches!(a.ip(), IpAddr::V4(_))) {
                resolved_targets.push((v4, server.clone()));
            }
        }
        // Once we have the primary Microsoft STUN server resolved, try it immediately
        // (we only resolve additional fallback servers if needed or already fast).
        if !resolved_targets.is_empty() && resolved_targets.len() >= 2 {
            break;
        }
    }

    if resolved_targets.is_empty() {
        debug!("[STUN] Could not resolve any IPv4 STUN server addresses");
        return None;
    }

    let txn_id = generate_txn_id(local_port);
    let req = build_binding_request(&txn_id);

    // Send initial STUN Binding Request to resolved servers
    for (target, _) in &resolved_targets {
        let _ = udp.send_to(&req, target).await;
    }

    let mut retried = false;
    let retry_at = Instant::now() + Duration::from_millis(220);
    let mut buf = [0u8; 512];

    loop {
        let now = Instant::now();
        if now >= deadline {
            debug!("[STUN] Timed out waiting for STUN Binding Response");
            return None;
        }

        let step_wait = if !retried && now < retry_at {
            retry_at.saturating_duration_since(now)
        } else {
            deadline.saturating_duration_since(now)
        };

        match tokio::time::timeout(step_wait, udp.recv_from(&mut buf)).await {
            Ok(Ok((n, src))) => {
                if let Some(mapped) = parse_binding_response_ipv4(&buf[..n], &txn_id) {
                    let server_label = resolved_targets
                        .iter()
                        .find(|(addr, _)| *addr == src)
                        .map(|(_, label)| label.clone())
                        .unwrap_or_else(|| src.to_string());
                    return Some((mapped, server_label));
                }
            }
            Ok(Err(e)) => {
                debug!("[STUN] UDP recv_from error during STUN probe: {e}");
                return None;
            }
            Err(_) => {
                if !retried && Instant::now() < deadline {
                    retried = true;
                    // Also resolve any remaining fallback STUN servers on retry
                    if resolved_targets.len() < stun_servers.len() {
                        for server in stun_servers.iter().skip(resolved_targets.len()).take(2) {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            if rem < Duration::from_millis(120) {
                                break;
                            }
                            if let Ok(Ok(addrs)) = tokio::time::timeout(
                                Duration::from_millis(180).min(rem),
                                lookup_host(server.as_str()),
                            )
                            .await
                            {
                                if let Some(v4) =
                                    addrs.into_iter().find(|a| matches!(a.ip(), IpAddr::V4(_)))
                                {
                                    resolved_targets.push((v4, server.clone()));
                                }
                            }
                        }
                    }
                    for (target, _) in &resolved_targets {
                        let _ = udp.send_to(&req, target).await;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xbox_configuration_stun_servers_with_fallbacks() {
        let cfg: Value = serde_json::json!({
            "keepAlivePulseInSeconds": 300,
            "serverDetails": {
                "stunServerAddresses": ["stun:relay.communication.microsoft.com:3478"]
            }
        });
        let servers = extract_stun_servers(Some(&cfg));
        assert_eq!(servers[0], "relay.communication.microsoft.com:3478");
        assert!(servers.iter().any(|s| s == "stun.l.google.com:19302"));
        // Deduplicated
        assert_eq!(
            servers
                .iter()
                .filter(|s| *s == "relay.communication.microsoft.com:3478")
                .count(),
            1
        );
    }

    #[test]
    fn builds_binding_request_and_parses_xor_mapped_ipv4() {
        let txn = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let req = build_binding_request(&txn);
        assert_eq!(&req[0..2], &0x0001u16.to_be_bytes());
        assert_eq!(&req[4..8], &STUN_MAGIC_COOKIE.to_be_bytes());
        assert_eq!(&req[8..20], &txn);

        // Construct a valid RFC 5389 Binding Success Response with XOR-MAPPED-ADDRESS for 91.82.73.64:54321
        let expected_ip = Ipv4Addr::new(91, 82, 73, 64);
        let expected_port = 54321u16;
        let xport = expected_port ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
        let xip = u32::from(expected_ip) ^ STUN_MAGIC_COOKIE;

        let mut resp = Vec::new();
        resp.extend_from_slice(&STUN_BINDING_SUCCESS_RESPONSE.to_be_bytes());
        resp.extend_from_slice(&12u16.to_be_bytes()); // attr header (4) + value (8)
        resp.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        resp.extend_from_slice(&txn);
        resp.extend_from_slice(&ATTR_XOR_MAPPED_ADDRESS.to_be_bytes());
        resp.extend_from_slice(&8u16.to_be_bytes());
        resp.push(0x00);
        resp.push(0x01); // IPv4 family
        resp.extend_from_slice(&xport.to_be_bytes());
        resp.extend_from_slice(&xip.to_be_bytes());

        let parsed = parse_binding_response_ipv4(&resp, &txn).unwrap();
        assert_eq!(parsed, SocketAddrV4::new(expected_ip, expected_port));

        // Wrong transaction ID must be rejected
        let bad_txn = [9u8; 12];
        assert!(parse_binding_response_ipv4(&resp, &bad_txn).is_none());
    }

    #[test]
    fn parses_legacy_mapped_address_fallback() {
        let txn = [0xaa; 12];
        let mut resp = Vec::new();
        resp.extend_from_slice(&STUN_BINDING_SUCCESS_RESPONSE.to_be_bytes());
        resp.extend_from_slice(&12u16.to_be_bytes());
        resp.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        resp.extend_from_slice(&txn);
        resp.extend_from_slice(&ATTR_MAPPED_ADDRESS.to_be_bytes());
        resp.extend_from_slice(&8u16.to_be_bytes());
        resp.push(0x00);
        resp.push(0x01);
        resp.extend_from_slice(&40000u16.to_be_bytes());
        resp.extend_from_slice(&[203, 0, 113, 42]);

        let parsed = parse_binding_response_ipv4(&resp, &txn).unwrap();
        assert_eq!(
            parsed,
            SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 42), 40000)
        );
    }

    #[tokio::test]
    async fn discovers_public_ipv4_over_real_udp_loopback_stun_server() {
        let server = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let server_addr = server.local_addr().unwrap();

        let fake_public = SocketAddrV4::new(Ipv4Addr::new(91, 82, 73, 64), 51234);
        let srv_task = tokio::spawn(async move {
            let mut req_buf = [0u8; 64];
            let (n, peer) = server.recv_from(&mut req_buf).await.unwrap();
            assert_eq!(n, 20);
            assert_eq!(&req_buf[0..2], &STUN_BINDING_REQUEST.to_be_bytes());
            assert_eq!(&req_buf[4..8], &STUN_MAGIC_COOKIE.to_be_bytes());
            let mut txn = [0u8; 12];
            txn.copy_from_slice(&req_buf[8..20]);

            let xport = fake_public.port() ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
            let xip = u32::from(*fake_public.ip()) ^ STUN_MAGIC_COOKIE;
            let mut resp = Vec::new();
            resp.extend_from_slice(&STUN_BINDING_SUCCESS_RESPONSE.to_be_bytes());
            resp.extend_from_slice(&12u16.to_be_bytes());
            resp.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
            resp.extend_from_slice(&txn);
            resp.extend_from_slice(&ATTR_XOR_MAPPED_ADDRESS.to_be_bytes());
            resp.extend_from_slice(&8u16.to_be_bytes());
            resp.push(0x00);
            resp.push(0x01);
            resp.extend_from_slice(&xport.to_be_bytes());
            resp.extend_from_slice(&xip.to_be_bytes());
            server.send_to(&resp, peer).await.unwrap();
        });

        let client = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let servers = vec![server_addr.to_string()];
        let (mapped, via) = discover_public_ipv4_srflx(&client, &servers, Duration::from_secs(1))
            .await
            .expect("loopback STUN server should return XOR-MAPPED-ADDRESS");
        srv_task.await.unwrap();
        assert_eq!(mapped, fake_public);
        assert_eq!(via, server_addr.to_string());
    }
}
