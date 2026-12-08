use anyhow::{Context, Result, bail};
use std::net::{Ipv4Addr, SocketAddrV4};
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::time::{sleep, timeout};
use tracing::{debug, info};

/// Xbox SmartGlass discovery & power-on UDP port.
pub const XBOX_POWER_PORT: u16 = 5050;

/// Proprietary Xbox SmartGlass discovery ping payload (`dd00000a000000000000000400000002`).
pub const XBOX_DISCOVERY_PING: [u8; 16] = [
    0xdd, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x02,
];

/// Builds the proprietary Xbox PowerOn UDP packet for port 5050.
///
/// Wire format:
/// - Header (6 bytes): `[0xdd, 0x02, 0x00, payload_len, 0x00, 0x00]`
/// - Payload: `[0x00, live_id_len, ...LIVE_ID_UPPER_ASCII, 0x00]`
pub fn build_power_on_packet(live_id: &str) -> Result<Vec<u8>> {
    let trimmed = live_id.trim();
    if trimmed.is_empty() {
        bail!("Xbox Live ID cannot be empty");
    }
    if !trimmed.is_ascii() {
        bail!("Xbox Live ID must be ASCII");
    }
    if trimmed.len() > 240 {
        bail!("Xbox Live ID is unexpectedly long ({} bytes)", trimmed.len());
    }

    let upper = trimmed.to_ascii_uppercase();
    let id_bytes = upper.as_bytes();

    let mut payload = Vec::with_capacity(id_bytes.len() + 3);
    payload.push(0x00);
    payload.push(id_bytes.len() as u8);
    payload.extend_from_slice(id_bytes);
    payload.push(0x00);

    let mut packet = Vec::with_capacity(6 + payload.len());
    packet.push(0xdd);
    packet.push(0x02);
    packet.push(0x00);
    packet.push(payload.len() as u8);
    packet.push(0x00);
    packet.push(0x00);
    packet.extend_from_slice(&payload);

    Ok(packet)
}

/// Sends Xbox PowerOn UDP packets to `(ip, 5050)` and probes for a discovery reply.
pub async fn wake_console(
    ip: Ipv4Addr,
    live_id: &str,
    attempts: usize,
    interval: Duration,
) -> Result<bool> {
    let packet = build_power_on_packet(live_id)?;
    let target = SocketAddrV4::new(ip, XBOX_POWER_PORT);

    let sock = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
        .await
        .context("Failed to bind UDP socket for Wake-on-Xbox")?;

    let attempts = attempts.max(1);
    info!(
        "Sending {} Wake-on-Xbox packet(s) to {target} for Live ID {}",
        attempts,
        live_id.trim().to_ascii_uppercase()
    );

    for i in 0..attempts {
        sock.send_to(&packet, target)
            .await
            .with_context(|| format!("Failed to send Wake-on-Xbox packet #{i} to {target}"))?;
        debug!("Sent wake packet {}/{}", i + 1, attempts);
        if i + 1 < attempts {
            sleep(interval).await;
        }
    }

    // Probe console with discovery ping to confirm it is awake/reachable
    let mut buf = [0u8; 2048];
    for probe in 0..3 {
        let _ = sock.send_to(&XBOX_DISCOVERY_PING, target).await;
        if let Ok(Ok((n, src))) = timeout(Duration::from_secs(1), sock.recv_from(&mut buf)).await {
            debug!("Xbox discovery response ({n} bytes) from {src} on probe {}", probe + 1);
            return Ok(true);
        }
    }

    Ok(false)
}

/// Summary statistics from measuring direct LAN UDP RTT to the Xbox SmartGlass port (5050).
#[derive(Debug, Clone)]
pub struct LanPingSummary {
    pub sent: usize,
    pub received: usize,
    pub min_ms: f64,
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub jitter_ms: f64,
    pub spikes_over_15ms: usize,
}

/// Measures raw LAN UDP latency & jitter directly against the Xbox's UDP port 5050.
/// Requires no root/ICMP privileges and works identically on Linux/SteamOS and macOS.
pub async fn ping_xbox_udp(
    ip: Ipv4Addr,
    count: usize,
    interval: Duration,
) -> Result<LanPingSummary> {
    let target = SocketAddrV4::new(ip, XBOX_POWER_PORT);
    let sock = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
        .await
        .context("Failed to bind UDP socket for Xbox LAN ping")?;
    sock.connect(target)
        .await
        .with_context(|| format!("Failed to connect UDP socket to {target}"))?;

    let mut rtts_ms = Vec::with_capacity(count);
    let mut buf = [0u8; 2048];

    for seq in 0..count {
        let start = Instant::now();
        sock.send(&XBOX_DISCOVERY_PING)
            .await
            .context("Failed to send Xbox discovery ping")?;

        match timeout(Duration::from_millis(500), sock.recv(&mut buf)).await {
            Ok(Ok(_n)) => {
                let rtt_ms = start.elapsed().as_secs_f64() * 1000.0;
                rtts_ms.push(rtt_ms);
            }
            Ok(Err(e)) => {
                debug!("Ping seq={seq} recv error: {e}");
            }
            Err(_) => {
                debug!("Ping seq={seq} timed out (>500ms)");
            }
        }

        if seq + 1 < count {
            sleep(interval).await;
        }
    }

    if rtts_ms.is_empty() {
        return Ok(LanPingSummary {
            sent: count,
            received: 0,
            min_ms: 0.0,
            avg_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
            jitter_ms: 0.0,
            spikes_over_15ms: 0,
        });
    }

    let mut sorted = rtts_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let sum: f64 = rtts_ms.iter().sum();
    let avg_ms = sum / rtts_ms.len() as f64;
    let min_ms = sorted[0];
    let max_ms = sorted[sorted.len() - 1];
    let p95_idx = ((sorted.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    let p95_ms = sorted[p95_idx];

    let jitter_ms = if rtts_ms.len() >= 2 {
        let diffs: f64 = rtts_ms.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
        diffs / (rtts_ms.len() - 1) as f64
    } else {
        0.0
    };

    let spikes_over_15ms = rtts_ms.iter().filter(|&&r| r > 15.0).count();

    Ok(LanPingSummary {
        sent: count,
        received: rtts_ms.len(),
        min_ms,
        avg_ms,
        p95_ms,
        max_ms,
        jitter_ms,
        spikes_over_15ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_exact_xbox_power_on_packet() {
        let pkt = build_power_on_packet("fd001234567890ab").unwrap();
        // Live ID length = 16 -> payload = 0x00 + 0x10 + 16 ASCII bytes + 0x00 = 19 bytes (0x13)
        assert_eq!(&pkt[0..6], &[0xdd, 0x02, 0x00, 19, 0x00, 0x00]);
        assert_eq!(pkt[6], 0x00);
        assert_eq!(pkt[7], 16);
        assert_eq!(&pkt[8..24], b"FD001234567890AB");
        assert_eq!(pkt[24], 0x00);
        assert_eq!(pkt.len(), 25);
    }
}
