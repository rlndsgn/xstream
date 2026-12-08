/// Rewrites the local SDP Offer to:
/// 1. Prioritize H.264 High/Main Profile and raise the negotiated video bitrate ceiling (`b=AS`).
/// 2. Ensure Opus negotiates true stereo (`stereo=1;sprop-stereo=1`) alongside `minptime=10;useinbandfec=1`.
pub fn optimize_local_offer_sdp(sdp: &str, max_video_bitrate_kbps: u32) -> String {
    let crlf = sdp.contains("\r\n");
    let sep = if crlf { "\r\n" } else { "\n" };

    // Split SDP into session header + m= sections
    let mut sections: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for line in sdp.lines() {
        if line.starts_with("m=") && !current.is_empty() {
            sections.push(std::mem::take(&mut current));
        }
        current.push(line.to_string());
    }
    if !current.is_empty() {
        sections.push(current);
    }

    for section in &mut sections {
        let Some(first) = section.first() else {
            continue;
        };
        if first.starts_with("m=audio ") {
            ensure_opus_stereo_fmtp(section);
            continue;
        }
        if !first.starts_with("m=video ") {
            continue;
        }

        // 1. Reorder H.264 payload types: High (64) > Main (4d) > Constrained High/Baseline (42e) > Baseline (420)
        reorder_video_h264_payload_types(section);

        // 2. Inject a single RFC-compliant `b=AS:<kbps>` right after `c=` (replacing existing b= lines).
        if max_video_bitrate_kbps > 0 {
            section.retain(|l| !l.starts_with("b="));
            let insert_idx = section
                .iter()
                .position(|l| l.starts_with("c="))
                .map(|i| i + 1)
                .unwrap_or(1);
            section.insert(insert_idx, format!("b=AS:{max_video_bitrate_kbps}"));
        }
    }

    let mut out = sections
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(sep);
    if !out.ends_with(sep) {
        out.push_str(sep);
    }
    out
}

/// Ensures every Opus `a=fmtp:<pt>` line advertises `stereo=1;sprop-stereo=1` (RFC 7587)
/// so the Xbox console never downmixes game audio to mono.
fn ensure_opus_stereo_fmtp(section: &mut Vec<String>) {
    let mut opus_pts: Vec<(usize, String)> = Vec::new();
    for (idx, line) in section.iter().enumerate() {
        if let Some(rest) = line.strip_prefix("a=rtpmap:")
            && let Some((pt, codec)) = rest.split_once(' ')
            && codec.to_ascii_lowercase().starts_with("opus/")
        {
            opus_pts.push((idx, pt.to_string()));
        }
    }

    // Iterate in reverse index order if inserting new fmtp lines so indices stay valid.
    for (rtpmap_idx, pt) in opus_pts.into_iter().rev() {
        let fmtp_prefix = format!("a=fmtp:{pt} ");
        if let Some(line) = section.iter_mut().find(|l| l.starts_with(&fmtp_prefix)) {
            let existing = &line[fmtp_prefix.len()..];
            let mut parts: Vec<String> = existing
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            for (k, v) in [
                ("minptime", "10"),
                ("useinbandfec", "1"),
                ("stereo", "1"),
                ("sprop-stereo", "1"),
            ] {
                let has_key = parts.iter().any(|p| {
                    p.split_once('=')
                        .is_some_and(|(pk, _)| pk.trim().eq_ignore_ascii_case(k))
                });
                if !has_key {
                    parts.push(format!("{k}={v}"));
                }
            }
            *line = format!("{fmtp_prefix}{}", parts.join(";"));
        } else {
            section.insert(
                rtpmap_idx + 1,
                format!("a=fmtp:{pt} minptime=10;useinbandfec=1;stereo=1;sprop-stereo=1"),
            );
        }
    }
}

fn reorder_video_h264_payload_types(section: &mut [String]) {
    let mut h264_pts: Vec<(String, u8)> = Vec::new();
    let mut rtx_apt_map: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut fmtp_map: std::collections::HashMap<String, String> = std::collections::HashMap::new();

    for line in section.iter() {
        if let Some(rest) = line.strip_prefix("a=fmtp:")
            && let Some((pt, params)) = rest.split_once(' ')
        {
            fmtp_map.insert(pt.to_string(), params.to_ascii_lowercase());
            if let Some(apt_part) = params.split(';').find_map(|p| p.trim().strip_prefix("apt=")) {
                rtx_apt_map.insert(pt.to_string(), apt_part.trim().to_string());
            }
        }
    }

    for line in section.iter() {
        if let Some(rest) = line.strip_prefix("a=rtpmap:")
            && let Some((pt, codec)) = rest.split_once(' ')
            && codec.to_ascii_lowercase().starts_with("h264/")
        {
            let params = fmtp_map.get(pt).map(String::as_str).unwrap_or("");
            let rank = if params.contains("profile-level-id=64") {
                0 // High Profile
            } else if params.contains("profile-level-id=4d") {
                1 // Main Profile
            } else if params.contains("profile-level-id=42e") {
                2 // Constrained Baseline
            } else {
                3 // Baseline / other H.264
            };
            h264_pts.push((pt.to_string(), rank));
        }
    }

    if h264_pts.is_empty() {
        return;
    }

    h264_pts.sort_by_key(|(_, rank)| *rank);

    let m_parts: Vec<&str> = section[0].split_whitespace().collect();
    if m_parts.len() <= 3 {
        return;
    }
    let header_prefix = &m_parts[..3];
    let existing_pts: Vec<&str> = m_parts[3..].to_vec();

    let mut ordered: Vec<String> = Vec::with_capacity(existing_pts.len());
    for (pt, _) in &h264_pts {
        if existing_pts.contains(&pt.as_str()) && !ordered.contains(pt) {
            ordered.push(pt.clone());
            // Keep associated RTX payload type right after its primary PT
            for (rtx_pt, apt) in &rtx_apt_map {
                if apt == pt && existing_pts.contains(&rtx_pt.as_str()) && !ordered.contains(rtx_pt)
                {
                    ordered.push(rtx_pt.clone());
                }
            }
        }
    }
    for &pt in &existing_pts {
        if !ordered.iter().any(|p| p == pt) {
            ordered.push(pt.to_string());
        }
    }

    section[0] = format!("{} {}", header_prefix.join(" "), ordered.join(" "));
}

/// Normalizes a remote Xbox SDP Answer for `str0m`'s strict parser:
/// ensures at most one `b=` bandwidth line per `m=` section (keeping the first).
pub fn sanitize_remote_answer_sdp(sdp: &str) -> String {
    let sep = if sdp.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out: Vec<&str> = Vec::new();
    let mut in_media = false;
    let mut seen_bw_in_media = false;

    for line in sdp.lines() {
        if line.starts_with("m=") {
            in_media = true;
            seen_bw_in_media = false;
        }
        if in_media && line.starts_with("b=") {
            if seen_bw_in_media {
                continue;
            }
            seen_bw_in_media = true;
        }
        out.push(line);
    }

    let mut joined = out.join(sep);
    if !joined.ends_with(sep) {
        joined.push_str(sep);
    }
    joined
}

/// Extracts the first `a=ice-ufrag:<value>` from an SDP string.
pub fn extract_ice_ufrag(sdp: &str) -> Option<String> {
    for line in sdp.lines() {
        if let Some(ufrag) = line.trim().strip_prefix("a=ice-ufrag:") {
            let trimmed = ufrag.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Normalizes an ICE candidate string by stripping any leading `a=` prefix and rejecting
/// empty or `end-of-candidates` markers.
pub fn normalize_ice_candidate(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix("a=").unwrap_or(trimmed).trim();
    if stripped.is_empty() || stripped == "end-of-candidates" {
        return None;
    }
    if !stripped.starts_with("candidate:") {
        return None;
    }
    Some(stripped.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorders_h264_high_profile_and_injects_bitrate() {
        let offer = concat!(
            "v=0\r\n",
            "o=- 1 2 IN IP4 127.0.0.1\r\n",
            "s=-\r\n",
            "m=video 9 UDP/TLS/RTP/SAVPF 96 97 98 99\r\n",
            "c=IN IP4 0.0.0.0\r\n",
            "a=ice-ufrag:abcd1234\r\n",
            "a=rtpmap:96 H264/90000\r\n",
            "a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42001f\r\n",
            "a=rtpmap:97 rtx/90000\r\n",
            "a=fmtp:97 apt=96\r\n",
            "a=rtpmap:98 H264/90000\r\n",
            "a=fmtp:98 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=640032\r\n",
            "a=rtpmap:99 rtx/90000\r\n",
            "a=fmtp:99 apt=98\r\n",
        );

        assert_eq!(extract_ice_ufrag(offer).as_deref(), Some("abcd1234"));

        let out = optimize_local_offer_sdp(offer, 30_000);
        assert!(out.contains("m=video 9 UDP/TLS/RTP/SAVPF 98 99 96 97\r\n"));
        assert!(out.contains("b=AS:30000\r\n"));
        assert!(!out.contains("b=TIAS:"));
    }

    #[test]
    fn sanitizes_multiple_bandwidth_lines_in_remote_answer() {
        let answer = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 114\r\nc=IN IP4 0.0.0.0\r\nb=AS:30000\r\nb=TIAS:30000000\r\na=mid:1\r\n";
        let clean = sanitize_remote_answer_sdp(answer);
        assert!(clean.contains("b=AS:30000\r\n"));
        assert!(!clean.contains("b=TIAS:"));
        assert!(clean.contains("a=mid:1\r\n"));
    }

    #[test]
    fn normalizes_xbox_a_prefix_candidates() {
        assert_eq!(
            normalize_ice_candidate("a=candidate:1 1 UDP 100 192.168.1.5 9002 typ host"),
            Some("candidate:1 1 UDP 100 192.168.1.5 9002 typ host".into())
        );
        assert_eq!(normalize_ice_candidate("a=end-of-candidates"), None);
    }

    #[test]
    fn patches_opus_audio_fmtp_with_stereo_params() {
        let offer = concat!(
            "v=0\r\n",
            "o=- 1 2 IN IP4 127.0.0.1\r\n",
            "s=-\r\n",
            "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n",
            "c=IN IP4 0.0.0.0\r\n",
            "a=rtpmap:111 opus/48000/2\r\n",
            "a=fmtp:111 minptime=10;useinbandfec=1\r\n",
        );
        let out = optimize_local_offer_sdp(offer, 30_000);
        assert!(
            out.contains("a=fmtp:111 minptime=10;useinbandfec=1;stereo=1;sprop-stereo=1\r\n"),
            "unexpected SDP: {out}"
        );
        // Running twice must stay idempotent without duplicate params
        let out2 = optimize_local_offer_sdp(&out, 30_000);
        assert_eq!(out, out2);
    }
}
