use anyhow::{Context, Result};
use if_addrs::{IfAddr, get_if_addrs};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

/// Discovered local IPv4 interface eligible for direct LAN ICE host candidates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalInterface {
    pub name: String,
    pub ip: Ipv4Addr,
    pub netmask: Ipv4Addr,
    pub is_rfc1918: bool,
    pub is_likely_virtual: bool,
}

impl LocalInterface {
    /// Returns true if `other` belongs to the exact same IPv4 subnet as this interface.
    pub fn same_subnet(&self, other: Ipv4Addr) -> bool {
        (u32::from(self.ip) & u32::from(self.netmask))
            == (u32::from(other) & u32::from(self.netmask))
    }
}

/// High-level classification of an ICE candidate or active candidate pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IceRouteKind {
    DirectLan,
    PublicOrHairpin,
    TeredoIpv6,
    Relay,
    Unknown,
}

impl IceRouteKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::DirectLan => "DIRECT-LAN",
            Self::PublicOrHairpin => "WAN/HAIRPIN",
            Self::TeredoIpv6 => "TEREDO-IPv6",
            Self::Relay => "TURN-RELAY",
            Self::Unknown => "UNKNOWN",
        }
    }
}

/// Parsed metadata from an ICE candidate SDP attribute (`candidate:...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateSummary {
    pub transport: String,
    pub ip: Option<IpAddr>,
    pub port: Option<u16>,
    pub cand_type: String,
    pub route_kind: IceRouteKind,
}

/// Returns true if `ip` is in RFC 1918 private LAN space (`10/8`, `172.16/12`, `192.168/16`).
pub fn is_rfc1918(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 10 || (o[0] == 172 && (16..=31).contains(&o[1])) || (o[0] == 192 && o[1] == 168)
}

/// Returns true if `ip` is an Xbox Teredo IPv6 address (`2001:0000::/32`).
pub fn is_teredo_ipv6(ip: Ipv6Addr) -> bool {
    let segs = ip.segments();
    segs[0] == 0x2001 && segs[1] == 0x0000
}

fn is_likely_virtual_iface(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("docker")
        || lower.starts_with("br-")
        || lower.starts_with("veth")
        || lower.starts_with("virbr")
        || lower.starts_with("utun")
        || lower.starts_with("tun")
        || lower.starts_with("tap")
        || lower.starts_with("tailscale")
        || lower.starts_with("wg")
        || lower.starts_with("awdl")
        || lower.starts_with("llw")
        || lower.starts_with("anpi")
        || lower.starts_with("bridge")
}

/// Enumerates real local IPv4 interfaces, ordered with physical RFC 1918 LAN NICs first.
pub fn discover_local_ipv4_interfaces() -> Result<Vec<LocalInterface>> {
    let ifaces = get_if_addrs().context("Failed to enumerate local network interfaces")?;
    let mut results = Vec::new();

    for iface in ifaces {
        if iface.is_loopback() {
            continue;
        }
        if let IfAddr::V4(v4) = iface.addr {
            let ip = v4.ip;
            if ip.is_loopback() || ip.is_link_local() || ip.is_unspecified() {
                continue;
            }
            let rfc1918 = is_rfc1918(ip);
            let virt = is_likely_virtual_iface(&iface.name);
            results.push(LocalInterface {
                name: iface.name,
                ip,
                netmask: v4.netmask,
                is_rfc1918: rfc1918,
                is_likely_virtual: virt,
            });
        }
    }

    // Deduplicate by IP while keeping highest-priority ordering:
    // 1) Physical RFC 1918 LAN interfaces first
    // 2) Other non-virtual interfaces
    // 3) Virtual/VPN interfaces last
    results.sort_by_key(|i| (!i.is_rfc1918, i.is_likely_virtual, i.name.clone()));
    let mut seen = std::collections::HashSet::new();
    results.retain(|i| seen.insert(i.ip));

    Ok(results)
}

/// Discovered global non-Teredo local IPv6 interface eligible for direct NAT-free P2P WAN ICE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalIpv6Interface {
    pub name: String,
    pub ip: Ipv6Addr,
    pub is_likely_virtual: bool,
}

/// Enumerates global unicast (non-loopback, non-link-local, non-ULA, non-Teredo) local IPv6
/// addresses so remote sessions can connect directly over native IPv6 when both networks support
/// IPv6 (completely bypassing IPv4 NAT / CGNAT).
pub fn discover_local_global_ipv6_interfaces() -> Vec<LocalIpv6Interface> {
    let Ok(ifaces) = get_if_addrs() else {
        return Vec::new();
    };
    let mut results = Vec::new();
    for iface in ifaces {
        if iface.is_loopback() {
            continue;
        }
        if let IfAddr::V6(v6) = iface.addr {
            let ip = v6.ip;
            if ip.is_loopback()
                || ip.is_unspecified()
                || ip.is_unicast_link_local()
                || ip.is_unique_local()
                || ip.is_multicast()
                || is_teredo_ipv6(ip)
            {
                continue;
            }
            // Global unicast IPv6 (`2000::/3`)
            if (ip.segments()[0] & 0xe000) != 0x2000 {
                continue;
            }
            let virt = is_likely_virtual_iface(&iface.name);
            if virt {
                continue;
            }
            results.push(LocalIpv6Interface {
                name: iface.name,
                ip,
                is_likely_virtual: virt,
            });
        }
    }
    results.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.ip.cmp(&b.ip)));
    let mut seen = std::collections::HashSet::new();
    results.retain(|i| seen.insert(i.ip));
    results
}

/// Classifies a single ICE candidate SDP string (`candidate:...` or `a=candidate:...`).
pub fn classify_candidate_sdp(raw: &str) -> CandidateSummary {
    let trimmed = raw.trim().strip_prefix("a=").unwrap_or(raw.trim());
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() < 8 {
        return CandidateSummary {
            transport: "unknown".into(),
            ip: None,
            port: None,
            cand_type: "unknown".into(),
            route_kind: IceRouteKind::Unknown,
        };
    }

    let transport = parts[2].to_ascii_lowercase();
    let ip = parts[4].parse::<IpAddr>().ok();
    let port = parts[5].parse::<u16>().ok();
    let cand_type = parts[7].to_ascii_lowercase();

    let route_kind = if cand_type == "relay" {
        IceRouteKind::Relay
    } else {
        match ip {
            Some(IpAddr::V4(v4)) if is_rfc1918(v4) && cand_type == "host" => {
                IceRouteKind::DirectLan
            }
            Some(IpAddr::V4(_)) => IceRouteKind::PublicOrHairpin,
            Some(IpAddr::V6(v6)) if is_teredo_ipv6(v6) => IceRouteKind::TeredoIpv6,
            Some(IpAddr::V6(v6)) if v6.is_unique_local() || v6.is_unicast_link_local() => {
                IceRouteKind::DirectLan
            }
            Some(IpAddr::V6(_)) => IceRouteKind::PublicOrHairpin,
            None => IceRouteKind::Unknown,
        }
    };

    CandidateSummary {
        transport,
        ip,
        port,
        cand_type,
        route_kind,
    }
}

/// Classifies the active nominated ICE pair `(local, remote)` reported by `str0m`.
pub fn classify_active_pair(local: SocketAddr, remote: SocketAddr) -> IceRouteKind {
    match (local.ip(), remote.ip()) {
        (IpAddr::V4(l), IpAddr::V4(r)) if is_rfc1918(l) && is_rfc1918(r) => IceRouteKind::DirectLan,
        (_, IpAddr::V6(r)) if is_teredo_ipv6(r) => IceRouteKind::TeredoIpv6,
        (IpAddr::V6(l), IpAddr::V6(r))
            if (l.is_unique_local() || l.is_unicast_link_local())
                && (r.is_unique_local() || r.is_unicast_link_local()) =>
        {
            IceRouteKind::DirectLan
        }
        _ => IceRouteKind::PublicOrHairpin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_lan_wan_teredo_and_relay_candidates() {
        let lan = classify_candidate_sdp(
            "a=candidate:1 1 UDP 2130706431 192.168.1.42 50500 typ host",
        );
        assert_eq!(lan.route_kind, IceRouteKind::DirectLan);
        assert_eq!(lan.port, Some(50500));

        let relay = classify_candidate_sdp(
            "candidate:2 1 udp 16777215 13.104.106.140 3478 typ relay raddr 192.168.1.42 rport 50500",
        );
        assert_eq!(relay.route_kind, IceRouteKind::Relay);

        let teredo = classify_candidate_sdp(
            "candidate:3 1 udp 100 2001:0:5ef5:79fb:800:1234:abcd:ef01 50501 typ host",
        );
        assert_eq!(teredo.route_kind, IceRouteKind::TeredoIpv6);

        let wan = classify_candidate_sdp(
            "candidate:4 1 udp 1694498815 203.0.113.10 9002 typ srflx raddr 192.168.1.42 rport 9002",
        );
        assert_eq!(wan.route_kind, IceRouteKind::PublicOrHairpin);
    }

    #[test]
    fn subnet_matching_works() {
        let iface = LocalInterface {
            name: "en0".into(),
            ip: Ipv4Addr::new(192, 168, 50, 12),
            netmask: Ipv4Addr::new(255, 255, 255, 0),
            is_rfc1918: true,
            is_likely_virtual: false,
        };
        assert!(iface.same_subnet(Ipv4Addr::new(192, 168, 50, 99)));
        assert!(!iface.same_subnet(Ipv4Addr::new(192, 168, 1, 99)));
    }
}
