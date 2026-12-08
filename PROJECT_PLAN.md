# XBOXSTREAM — Native Linux / SteamOS Xbox Remote Play Client Plan

> **Document Purpose:** Architecture overview, verified protocol notes, and technical handoff brief for developers and AI coding sessions.
> **Current Status:** Production-ready native client for Steam Deck (OLED & LCD), Linux x86_64, and macOS — featuring `str0m` Sans-I/O WebRTC, VA-API → DMA-BUF → Vulkan zero-copy rendering with GPU-to-GPU `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` → `VK_KHR_external_semaphore_fd` overlap, OS `Condvar` frame wake (~0.07 ms), PipeWire RT 5.3 ms audio with soft-limited gain boost, multi-controller Steam Input hot-plug, retro BIOS boot/reconnect console, SteamOS sleep/wake handling, mid-stream stall auto-reconnect, live telemetry HUD, opt-in `--log` flight recorder, and automated SteamOS AppImage CI.

---

## 1. Project Goal & Philosophy

Build a **modern, down-to-the-metal, ultra-low-latency, energy-efficient native Linux / SteamOS streaming client** for **Xbox Remote Play (`xHome`)**, purpose-built to outperform Electron/browser clients (such as Greenlight and Chromium/Edge) on **Steam Deck (OLED & LCD)** and Linux handhelds/PCs.

### Primary Objectives
1. **Lowest Physically Achievable Latency:** Minimize client-side processing to ~1.5 ms CPU submit / ~4–5 ms hardware decode+present, approaching the theoretical floor imposed by the Xbox host encoder.
2. **Deterministic LAN Routing:** Guarantee direct local UDP (`host ↔ host` WebRTC ICE candidates) between client and console — never silently hairpinning through WAN or bouncing off a TURN relay on a home network, while seamlessly supporting Direct P2P WAN (and TURN fallback) away from home.
3. **Energy Efficiency (Handheld First):** Keep CPU mostly idle via event-driven I/O, offload all video decoding to fixed-function hardware (AMD VCN via VA-API), and use **zero-copy GPU memory (`DMA-BUF` → Vulkan)** so there are no CPU frame copies, no browser engine overhead, and minimal battery draw/fan noise (~5.5–7 W total system draw on Steam Deck OLED at 1440p60).
4. **First-Class Steam Deck (OLED & LCD) / Gaming Mode Support:** Fast cold start, native controller UI & graphical login, proper 60 Hz / tearing presentation under Gamescope, multi-controller Steam Input compatibility, graceful sleep/wake reconnect, and a real-time latency diagnostics HUD.

---

## 2. Target Hardware & Environment Context

* **Host Console:** Xbox Series X|S or Xbox One (wired Ethernet strongly recommended for minimum LAN jitter).
* **Network:** 5 GHz Wi-Fi 5/6/6E (80 MHz non-DFS channel recommended for lowest jitter) or wired Ethernet.
* **Primary Client Devices:** **Steam Deck OLED & Steam Deck LCD** running **SteamOS 3.x** (Arch-based Linux, Gamescope in Gaming Mode, PipeWire audio), plus standard Linux x86_64 and macOS dev/test systems.
  * **APU:** AMD Zen 2 (4C/8T) + RDNA 2 GPU (8 CUs) with AMD VCN 3.0 hardware H.264 decoder (6nm "Sephiroth" on OLED, 7nm "Aerith" on LCD); 16 GB unified LPDDR5; 4–15W TDP.
  * **Display:** 1280×800 **90 Hz** OLED (OLED model) or **60 Hz** LCD (LCD model). *(Note: Xbox Remote Play streams at **60 fps**; on the 90 Hz OLED, 60 Hz QAM refresh locks 1:1 pacing while 90 Hz `MAILBOX` offers slightly lower average scanout latency.)*
  * **Wi-Fi Chips:** Qualcomm **QCA2066** (`ath11k_pci`, Wi-Fi 6E) on OLED; Realtek **RTL8822CE** (`rtw88_8822ce`, Wi-Fi 5) on LCD.
* **Problem Solved:** Browser/Electron wrappers (e.g., Greenlight) suffer from high CPU/power overhead, fragile Linux VA-API decode, and browser mDNS ICE candidate masking that can break direct LAN peering.

---

## 3. Verified Facts & Ecosystem Context (Late 2026)

Keep these verified constraints in mind to avoid wasted effort or outdated assumptions:

* **Xbox Host Cannot Be Replaced (Pure Software):** Retail Xbox OS is hypervisor-locked, and Developer Mode is an isolated sandbox that cannot capture retail games. Any pure-software client **must** speak Microsoft's built-in Remote Play (`xHome`) WebRTC protocol.
* **Current Xbox Remote Play (`xHome`) Host Capabilities (Late 2026):**
  * **Resolution & Bitrate:** Microsoft upgraded Xbox Series X|S Remote Play (Insiders Sept 2026 → wider rollout) from the legacy 1080p cap to **1440p** with higher bitrates (**~30 Mbps**). Even on the Deck's 1280×800 screen, 1440p + ~30 Mbps provides significantly cleaner image quality via supersampling.
  * **Codec & Frame Rate:** Still **H.264** (no HEVC/AV1 on the official host) and capped at **60 fps**. Remote Play does **not** stream HDR.
* **Existing Ecosystem Status:**
  * **XBPlay:** Ended support and delisted from Steam on **September 30, 2025**. Do not recommend or depend on it.
  * **Greenlight (`unknownskl/greenlight`):** Open-source Electron app wrapping `xbox-xcloud-player` (JS/TS). High overhead; VA-API hardware decode frequently breaks or falls back to CPU on Linux/SteamOS.
  * **Better xCloud:** Open-source userscript/app enhancing `xbox.com/play` and `xbox.com/remoteplay` (supports local Remote Play, codec profiles, latency tweaks), still constrained by browser/WebView runtime.
  * **Native / Rust-Adjacent Reference Projects (worth studying before writing protocol code from scratch):**
    * `unknownskl/xbox-xcloud-player` — canonical TS reference for MSA/XSTS/GSSV auth, `xHome` signaling, SDP, and binary DataChannels.
    * `shyim/openxcloud` — native Rust client (`webrtc-rs`, `wgpu`, `egui`, AMD FSR, OS keyring); primarily xCloud-focused, great Rust reference.
    * `perjesus111-hub/xjaus` — Electron UI + Rust backend supporting Remote Play & xCloud, 1440p/VA-API.
    * `Geocld/XStreamingDesktop` — open-source cross-platform Remote Play/xCloud desktop client.
    * `Chiaki-ng` (PlayStation) & `Moonlight-Qt` (PC) — gold-standard reference architectures for zero-copy Linux VA-API/Vulkan streaming on Steam Deck.

---

## 4. Network & Host Diagnostics Checklist

Use `xboxstream diagnose --ip <xbox-lan-ip>` to verify whether latency lives in the Wi-Fi / router layer:

1. **Test Raw LAN Stability (Client → Xbox):**
   * From terminal: `ping -i 0.05 <xbox-lan-ip>` for 60 seconds.
   * **Pass target:** Steady **1–3 ms** average, no spikes >15 ms, 0% loss.
   * **If spikes appear (periodic 40–100 ms+ stalls):**
     * On your 5 GHz router SSID: switch channel width from **160 MHz → 80 MHz** and pick a static non-DFS channel (Ch 36–48) — major stability improvement for Steam Deck OLED `ath11k`.
     * Disable **Smart Connect / Band Steering**, **OneMesh / EasyMesh** (if unused), **Airtime Fairness**, **Roaming Assist**, and **Adaptive QoS** on that 5 GHz band.
     * Ensure **Client/AP Isolation** is OFF so 5 GHz Wi-Fi clients can reach wired Ethernet LAN clients on the same subnet.
     * On Steam Deck (**Settings → Developer**), turn **Enable Wi-Fi Power Management OFF**.
2. **Verify SteamOS Gamescope Settings:**
   * Per-game performance profile: **Refresh Rate = 60 Hz** (matches Xbox 60 fps 1:1; or 90 Hz OLED for slightly lower scanout delay), **Disable Frame Limit = ON**, optional **Allow Tearing = ON** for `IMMEDIATE` present mode.

---

## 5. Locked Architectural Decisions

### Decision A: Implementation Stack — **Rust + `str0m` (Recommended Primary)**
* **Why Rust + `str0m` wins for Option A (Surgical Down-to-the-Metal):**
  * **`str0m` is Sans-I/O WebRTC:** Unlike `libwebrtc`, GStreamer, or even `libdatachannel`, `str0m` creates **zero hidden threads, zero internal socket loops, and zero black-box queues**. Our code owns the single UDP socket (`epoll`), feeds raw local LAN IPv4 `Candidate::host(...)` entries directly (zero mDNS masking), and handles ICE, DTLS, SRTP, SCTP DataChannels, H.264/Opus RTP, NACK, and PLI/FIR deterministically in one tight event loop.
  * **Zero-Cost Native Hardware Boundaries:** `ash` gives 1:1 raw Vulkan access (`VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, `VK_KHR_sampler_ycbcr_conversion`), `pipewire` provides official native PipeWire bindings, and a thin, isolated FFI boundary to `libavcodec` + `libva` handles AMD VCN hardware H.264 decoding and `DMA-BUF` export with zero runtime overhead.
  * **Protocol Safety & Maintainability:** MSAL/XSTS/GSSV async HTTP auth (`reqwest` / `serde`), binary little-endian Xbox gamepad packet packing, and secure token handling are far cleaner and less bug-prone in Rust than in C++.
* *(Fallback alternative only if explicitly requested later: **C++20 + `libdatachannel`** for zero-FFI access to `libavcodec`/`libva`/`Vulkan`/`SDL3`/`PipeWire`, at the cost of losing `str0m`'s Sans-I/O single-loop determinism.)*

### Decision B: Media Pipeline — **LOCKED: Option A (Surgical Down-to-the-Metal Custom Stack)**
* **Chosen by user:** No Electron, no browser/WebView, no `libwebrtc`, and no GStreamer runtime.
* **Exact Pipeline:**
  * **Transport:** `str0m` (Sans-I/O WebRTC over raw non-blocking UDP + `epoll`)
  * **Video:** Custom minimal RFC 6184 H.264 Access-Unit Assembler + 0–2 ms LAN jitter/drop-late policy → **FFmpeg `libavcodec` (`AV_HWDEVICE_TYPE_VAAPI`)** → **`VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` (`DMA-BUF`)** → **Vulkan (`ash`) YCbCr zero-copy import** → Wayland/Gamescope (`IMMEDIATE` / `MAILBOX`)
  * **Audio:** `libopus` → lock-free SPSC ring buffer → **PipeWire** native RT callback (~5–10 ms)
  * **Input:** **SDL3** (Steam Input + haptics) → lock-free queue + `eventfd` wakeup → `str0m` `input` DataChannel
* *(Future optional optimization: benchmark **Vulkan Video `VK_KHR_video_decode_h264`** on SteamOS Mesa RADV once VA-API → DMA-BUF → Vulkan is rock-solid; VA-API remains primary because it is battle-tested across all SteamOS/Mesa releases.)*

---

## 6. Target System Architecture

### High-Level Data Flow

```text
[Xbox Console (Wired Ethernet)]
   │  ▲
   │  │ Direct LAN UDP (WebRTC SRTP Video/Audio + SCTP DataChannels)
   ▼  │ (Strict host↔host ICE preferred; zero mDNS obfuscation)
┌──────────────────────────────────────────────────────────────────────┐
│                      XBOXSTREAM Native Client                        │
│                                                                      │
│  ┌───────────────────────┐   ┌────────────────────────────────────┐  │
│  │ Auth & xHome Signaling│   │       WebRTC Transport Engine      │  │
│  │ - MSA -> XSTS -> GSSV │──▶│ - ICE (LAN-first host priority)    │  │
│  │ - xhome.gssv-play-prod│   │ - DTLS / SRTP / SCTP               │  │
│  │ - Wake-on-Xbox (5050) │   │ - DataChannels: control/input/msg  │  │
│  └───────────────────────┘   └──────┬───────────────┬──────────▲──┘  │
│                                     │ H.264 RTP     │ Opus RTP │     │
│                                     ▼               ▼          │     │
│  ┌───────────────────────────────────────┐  ┌──────────────┐   │     │
│  │ Zero-Copy Video Pipeline              │  │ Audio Thread │   │     │
│  │ - Minimal Jitter Buffer (0-2ms LAN)   │  │ - libopus    │   │     │
│  │ - Drop-stale-frame policy             │  │ - PipeWire   │   │     │
│  │ - AMD VCN Decode via VA-API           │  │   (5-10ms)   │   │     │
│  │ - Export VASurface -> DMA-BUF fd      │  └──────────────┘   │     │
│  │ - Vulkan VK_KHR_external_memory_fd    │                     │     │
│  │   + YCbCr sampler (+ optional CAS)    │  ┌──────────────┐   │     │
│  │ - Wayland/Gamescope Present           │  │ Input Thread │───┘     │
│  │   (IMMEDIATE / MAILBOX, 60Hz)         │  │ - SDL3/evdev │         │
│  └───────────────────────────────────────┘  │ - Event +    │         │
│                                             │   125-250Hz  │         │
│  ┌───────────────────────────────────────┐  │ - Rumble out │         │
│  │ Telemetry HUD & Minimal Controller UI │  └──────────────┘         │
│  │ (Rendered in same Vulkan pass; 0 cost │                           │
│  │  when toggled off)                    │                           │
│  └───────────────────────────────────────┘                           │
└──────────────────────────────────────────────────────────────────────┘
```

### Target End-to-End Latency Budget (LAN)
| Stage | Target Budget | Notes |
| :--- | :---: | :--- |
| Xbox Game Frame + Host H.264 Encode | ~15–25 ms | Fixed by Xbox console hardware/OS (unavoidable). |
| LAN Network Transit (Wired → Router → 5 GHz Wi-Fi) | ~1–2 ms | Requires direct LAN `host` ICE candidate + clean 80 MHz Wi-Fi. |
| Jitter Buffer / RTP Reassembly | ~0–2 ms | LAN mode: emit complete frames immediately; drop stale frames. |
| AMD VCN Hardware H.264 Decode (VA-API) | ~1–2 ms | Fixed-function silicon; zero CPU decode. |
| Zero-Copy Vulkan Blit & Scanout (`DMA-BUF`) | ~0.5–1.5 ms | Direct YCbCr sampling, `IMMEDIATE` or `MAILBOX` present mode. |
| **Total Client + Network Overhead** | **~2.5–7.5 ms** | Down from ~30–90+ ms on poorly tuned Electron/browser stacks. |
| **Total Glass-to-Glass Estimate** | **~18–33 ms** | Comparable to Chiaki-ng on PS5. |

---

## 7. Surgical Implementation Blueprint (Option A)

### 7.1 Thread Topology & Zero-Spin Concurrency Model
Keep the entire streaming engine to **5 purpose-built threads** with **zero busy-waiting** (every thread sleeps in the kernel when idle, preserving Steam Deck OLED battery life):

| Thread | Wakeup Mechanism | Responsibility | Output Handoff |
| :--- | :--- | :--- | :--- |
| **1. Network / `str0m` Thread** | `epoll` on UDP socket + `eventfd` (from Input/Control) + `str0m::poll_timeout()` | Drives all ICE, DTLS, SRTP, SCTP DataChannels, RTCP NACK/PLI, and H.264/Opus RTP ingestion. | Complete H.264 Annex-B Access Units → Video Decode queue; Opus packets → Audio queue; Rumble packets → Input queue. |
| **2. Video Decode Thread** | Blocking condvar/channel from Network Thread | Feeds H.264 Access Units into `libavcodec` (`AV_HWDEVICE_TYPE_VAAPI`), exports `VASurface` as `DMA-BUF` (`DRM_PRIME_2`), caches imported descriptors. | Writes latest decoded frame into a **1-slot lock-free Latest-Frame Mailbox** and wakes Render Thread. |
| **3. Render / Present Thread** | Blocking wait on Mailbox + Wayland/SDL3 events | Imports/binds `DMA-BUF` via Vulkan `VK_KHR_sampler_ycbcr_conversion`, runs single blit (+ optional AMD CAS + HUD overlay), presents with `IMMEDIATE` or `MAILBOX`. | Releases previous `VASurface` reference back to decoder pool once GPU fence completes. |
| **4. Audio Thread** | PipeWire real-time callback (`libpipewire`) | Pulls decoded PCM from a lock-free SPSC ring buffer (Opus decoded on arrival or light worker); micro-drift resampling/PLC only if underrun. | Completely decoupled from video clock — never stalls frames. |
| **5. Input Thread** | Blocking `SDL_WaitEventTimeout` (4–8 ms when active) | Reads Steam Deck gamepad/back-buttons via SDL3, packs little-endian binary Xbox input report, triggers `eventfd` on Network Thread immediately on change + 125–250 Hz heartbeat. Applies rumble feedback. | Lock-free SPSC queue → Network Thread `eventfd` (<0.2 ms wakeup). |

*(Auth and `xHome` REST signaling run only during session startup/reconnect on a short-lived async runtime and shut down or sleep completely while streaming.)*

### 7.2 Authentication & `xHome` Session Flow
1. **OAuth / MSA Login:** Device-code or PKCE browser flow (one-time login) producing a refreshable MSA token.
2. **Xbox Live Token Exchange:** MSA → XBL User Token → XSTS Token → GSSV `xHome` Streaming Token (`xhome.gssv-play-prod.xboxlive.com`).
3. **Token Persistence:** Store tokens securely in Linux Secret Service (`libsecret` / KWallet) or user-only (`0600`) encrypted config under `$XDG_CONFIG_HOME/xboxstream/`.
4. **Console Discovery & Wake:**
   * Fetch paired consoles (`serverId` / LiveID) from `xHome` consoles endpoint.
   * Support local UDP Wake-on-Xbox magic packet (port **5050**) to wake sleeping consoles without cloud delay.
5. **Session Lifecycle:**
   * `POST` session start to `xhome.gssv-play-prod.xboxlive.com` with client capabilities (targeting **1440p / 1080p HQ**, **H.264 High Profile**, max local bitrate).
   * Poll session state until `Provisioned`.
   * Exchange SDP Offer/Answer (ensuring H.264 High Profile `profile-level-id` priority and appropriate bitrate hints).
   * Exchange ICE candidates.

### 7.3 `str0m` Sans-I/O Network & LAN-First ICE Engine (Solving "Worse at Home")
* **Direct Interface Discovery:** Enumerate non-loopback local IPv4 interfaces (`wlan0` / `eth0`) via Linux netlink/`getifaddrs` and bind an OS UDP socket with tuned `SO_RCVBUF`/`SO_SNDBUF` (e.g., 2–4 MB to absorb Wi-Fi bursts without kernel drops).
* **Explicit `host` Candidate Injection:** Feed `Candidate::host(local_ip_port, "udp")` directly into `str0m` — **zero browser mDNS obfuscation**.
* **Strict LAN Mode (Default on Home Subnet):**
  * Prioritize same-subnet IPv4 `host ↔ host` pairs.
  * Reject `relay` candidates when Strict LAN Mode is enabled and display an immediate diagnostic alert if direct peering fails (so latency never degrades silently).
* **RTP H.264 Reassembly & Packet-Loss State Machine:**
  * Parse RFC 6184 NAL units (Single NAL, STAP-A, FU-A) into clean Annex-B Access Units (`00 00 00 01` start codes) flushed immediately on RTP Marker bit (`M=1`) or timestamp rollover.
  * **LAN Jitter Policy (0–2 ms):** Do not hold complete Access Units waiting for artificial playout smoothing. Only wait briefly (configurable, e.g., max 4–8 ms) when a single sequence gap is detected so `str0m`'s automatic RTCP **NACK** can recover a dropped Wi-Fi packet in ~2–3 ms on LAN.
  * **Fast Corruption Recovery (PLI):** If a frame cannot be completed within the NACK window, mark decoder state as corrupted, drop dependent P-frames (avoiding green macroblock smears), and immediately fire an RTCP **PLI** (plus `control` channel keyframe request if supported) until the next clean **IDR keyframe** arrives.

### 7.4 WebRTC DataChannels
Match Microsoft's `xHome` wire protocol (reference `xbox-xcloud-player` for exact byte layouts and version negotiation):
* **`control`:** Stream configuration, video format requests, keyframe/IDR requests.
* **`input`:** Compact little-endian binary gamepad state packets (buttons bitmask, triggers, 16-bit stick axes, metadata/timestamps).
  * Send **immediately on state change** + steady **125–250 Hz** heartbeat when active.
  * Receive incoming rumble/trigger-motor feedback packets and forward to Steam Deck haptics via SDL3.
  * Completely decoupled from the 60 Hz video render loop.
* **`message`:** System UI prompts, virtual keyboard events, session notifications.
* **`chat`:** Optional voice/microphone channel (stubbed/disabled by default to minimize overhead and power draw).

### 7.5 Zero-Copy Video Pipeline (`VA-API → DMA-BUF → Vulkan`) & Energy Efficiency
* **Strict Zero-Copy Rule:** Never call `av_hwframe_transfer_data()` to system RAM.
* **Exact Interop Sequence on Steam Deck OLED (AMD RDNA 2 / Mesa RADV):**
  1. Open DRM render node (`/dev/dri/renderD128`) and initialize `AV_HWDEVICE_TYPE_VAAPI` with low-delay flags (`AV_CODEC_FLAG_LOW_DELAY`, `AV_CODEC_FLAG2_FAST`, `thread_count = 1` for slice/frame-level zero-reorder decode).
  2. For each decoded `AVFrame` (backed by a `VASurfaceID` in a fixed surface pool, e.g., 8–12 surfaces):
     * Call `vaExportSurfaceHandle()` with `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` and `VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_SEPARATE_LAYERS` (or composed NV12 layers as supported by Mesa).
     * Cache the resulting Vulkan `VkImage` + `VkDeviceMemory` + `VkImageView` **keyed by `VASurfaceID`** so `DMA-BUF` import only happens once per pool surface — zero per-frame descriptor/allocation churn!
  3. Import into Vulkan using:
     * `VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`
     * `VK_EXT_image_drm_format_modifier` (pass the exact AMD DCC/tiling DRM modifier exported by VA-API so RADV reads compressed GPU tiles directly!)
     * `VK_KHR_sampler_ycbcr_conversion` (hardware NV12 → RGB sampling in a single pass with proper BT.709 color range/matrix).
  4. **Presentation Pass:** Fullscreen triangle shader sampling the YCbCr image → optional single-pass **AMD FidelityFX CAS** sharpening (1440p/1080p → 1280×800) → optional HUD overlay → present directly to Wayland/Gamescope surface.
  5. **Swapchain Present Modes:** Default to **`VK_PRESENT_MODE_IMMEDIATE_KHR`** (zero V-Sync wait when SteamOS *Allow Tearing* is enabled) with **`VK_PRESENT_MODE_MAILBOX_KHR`** as tear-free fallback (latest-frame-only, never blocks decoder).
  6. **Frame Queue Policy (Zero Latency Drift):** 1-slot latest-frame mailbox between Video Decode and Render. Newer decoded frames atomically replace unpresented older frames — latency can **never** drift upward over hours of play.
* **Power Discipline:** Target **~4–6W** total Steam Deck OLED system power draw during active 60 fps streaming (vs. ~9–12W+ for Electron).

### 7.6 Built-in Real-Time Telemetry HUD
Toggleable via Steam Deck shortcut (e.g., `Steam/View + Menu` or dedicated hotkey), rendered directly in the Vulkan pass with **0% overhead when toggled off**:
* **ICE Route:** `DIRECT LAN (192.168.x.x ↔ 192.168.x.y)` vs `STUN` vs `RELAY (WARNING)`
* **Network:** RTT (ms), Jitter (ms), Packet Loss (%), NACK/PLI count
* **Video:** Resolution, FPS (received vs decoded vs presented), Bitrate (Mbps), H.264 Profile, Decoder (`VA-API ZERO-COPY` vs `FALLBACK WARNING`)
* **Latency Breakdown:** Jitter Wait (ms) + VA-API Decode (ms) + Vulkan Present (ms)
* **Power:** Optional readout from `/sys/class/power_supply/BAT1/power_now` (Watts)

---

## 8. Suggested Repository Module Layout

Once a language is chosen, keep protocol volatility strictly isolated from the native media/GPU engine:

```text
xboxstream/
├── docs/                  # Protocol notes, packet captures, benchmark results
├── src/
│   ├── auth/              # MSA OAuth, XBL/XSTS/GSSV token exchange & secure storage
│   ├── xhome/             # Console discovery, Wake-on-Xbox (UDP 5050), REST signaling, SDP
│   ├── webrtc/            # ICE (LAN-first), DTLS/SRTP/SCTP, RTP video/audio, DataChannels
│   ├── protocol/          # Binary input/control/message packet encoders & decoders
│   ├── video/             # H.264 jitter/depacketizer, VA-API decode, DMA-BUF export
│   ├── render/            # Vulkan swapchain, YCbCr DMA-BUF import, CAS shader, HUD overlay
│   ├── audio/             # Opus decode + PipeWire low-latency output
│   ├── input/             # SDL3 / evdev gamepad capture, rumble, Steam Input mapping
│   └── ui/                # Lightweight controller launcher & settings menu
└── packaging/             # SteamOS AppImage / Flatpak / desktop launcher files
```

---

## 9. Phased Build Roadmap & Exit Criteria

### Milestone 1: Headless CLI Protocol & LAN Verification — **COMPLETE & LIVE-VERIFIED**
* **Scope:** Auth flow (`login`), console list (`consoles`), Wake-on-Xbox (`wake`), Phase 0 UDP 5050 LAN probe (`lan-check`), `xHome` session setup, `str0m` Sans-I/O WebRTC connection with LAN-first ICE & Strict LAN mode, ordered `messageV1` → `controlV1` → `input` DataChannels, binary gamepad/rumble wire protocol, and 1-second RFC 6184 H.264 RTP + STUN RTT telemetry (`connect`).
* **Live Verification Results (wired Xbox Series X on LAN):**
  * Established `DIRECT-LAN` with ~2–3 ms STUN RTT, steady 60.0 fps 1440p (~30 Mbps) H.264 stream (0% loss, 0 gaps, 0 PLIs), 50 pkt/s 48 kHz Opus audio, ~1.45 ms client CPU submit (`0.56 ms` async VA-API submit + `0.07 ms` Condvar wake + `0.77 ms` Vulkan DMA-BUF present with 100% GPU-to-GPU `DMA_BUF_SYNC_FILE` overlap), ~6.4 W system power on Steam Deck OLED, and 1:1 Xbox controller + rumble support.
* **Verified Wire Details Captured in Code (`src/protocol/`, `src/xhome/`, `src/webrtc/`):**
  * Input packet header is **14 bytes**: `ReportType` (`u16` LE) + `sequence` (`u32` LE) + `uptime_ms` (`f64` LE).
  * Each 23-byte `GamepadInputFrame` packs: `index` (`u8`), `buttons` (`u16` LE, **bits `1..=15` with bit 0 reserved**: `NEXUS=1<<1`, `MENU=1<<2`, `VIEW=1<<3`, `A=1<<4`, `B=1<<5`, `X=1<<6`, `Y=1<<7`, `DPAD_UP=1<<8`, `DPAD_DOWN=1<<9`, `DPAD_LEFT=1<<10`, `DPAD_RIGHT=1<<11`, `LB=1<<12`, `RB=1<<13`, `L3=1<<14`, `R3=1<<15`), `LX/-LY/RX/-RY` (`i16` LE, sticks *before* triggers; SDL2/W3C `-1.0 = up` negated to Xbox `+32767 = up`), `LT/RT` (`u16` LE), `PhysicalPhysicality=1u32` LE, `VirtualPhysicality=1u32` **BE**.
  * `POST /v5/sessions/home/{id}/ice` expects `{"messageType":"iceCandidate","candidate":["<JSON-stringified candidate object>", ..., "<a=end-of-candidates JSON string>"]}` with leading `a=` stripped on real candidates and `sdpMid` matching `str0m`'s actual first `a=mid:` (not hardcoded `"0"`); remote candidates arrive inside nested JSON string `exchangeResponse` with leading `a=`.
  * Ordered channel bring-up: `messageV1` (`Handshake` → `HandshakeAck` → 6 `/streaming/...` messages) completes before `controlV1` (`authorizationRequest`, `gamepadChanged`, `VideoPreference`, `videoKeyframeRequested`) and `input` (`1.0`: `ClientMetadata` + 125 Hz loop).

### Milestone 2: Minimal Zero-Copy Playable Client — **IMPLEMENTED & UNIT-TESTED**
* **Scope:**
  * `csrc/video_decode.c` + `src/video/` — Custom RFC 6184 H.264 Annex-B depacketizer (`depacketizer.rs`: 0 ms in-order path, 4 ms LAN reorder window, SPS/PPS caching, corruption gating + dual RTCP PLI / `controlV1` keyframe recovery), thin ABI-safe `libavcodec` HW H.264 decoder (`VA-API` `DRM_PRIME_2` zero-copy on Linux; `VideoToolbox` `CVPixelBuffer` unified-memory lock on macOS), and 1-slot Latest-Frame Mailbox (`mailbox.rs`).
  * `src/render/` — Raw `ash` Vulkan zero-copy DMA-BUF renderer (`vulkan_linux.rs`: `VASurfaceID`-keyed `VkImage` cache, `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, `VK_EXT_image_drm_format_modifier`, `VK_KHR_sampler_ycbcr_conversion` BT.709 NV12, `QUEUE_FAMILY_EXTERNAL` barriers, `IMMEDIATE`/`MAILBOX`, pure-Rust SPIR-V shaders) + SDL2 Metal BT.709 NV12 presenter (`sdl_presenter.rs`) for macOS / fallback.
  * `csrc/audio_pipewire.c` + `src/audio/` — Zero-copy `Arc<[u8]>` Opus RTP handoff → `libopus` 48 kHz stereo `f32` decoder + PLC → lock-free `rtrb` SPSC ring buffer with drift trimming → native PipeWire RT (5.3 ms quantum on Linux) / SDL2 CoreAudio (5.3 ms on macOS).
  * `src/input/` — SDL2 hot-plug `GameController`, radial deadzone, all 15 Xbox buttons, main + impulse-trigger rumble feedback, and full keyboard fallback.
  * `src/play.rs` + `xboxstream play` CLI subcommand + `DELETE`-first graceful shutdown (fixing double Xbox disconnect toast).
* **Exit Criteria:** Playable end-to-end with hardware-decoded video, synchronized low-latency audio, responsive gamepad/keyboard input & rumble, live window title telemetry, and clean single-toast shutdown.

### Milestone 3: Latency Hardening & 1440p Optimization
* **Scope:** Drop-stale-frame mailbox, tuned 0–2 ms LAN jitter buffer, fast NACK + PLI packet-loss recovery without freezes, 1440p / ~30 Mbps SDP negotiation, `IMMEDIATE`/`MAILBOX` tearing toggle, full telemetry HUD, optional CAS sharpening.
* **Exit Criteria:** Sustained 1-hour session with zero latency drift, clean recovery from forced Wi-Fi packet loss, verified telemetry breakdown matching target budget.

### Milestone 4: SteamOS Daily-Driver Polish
* **Scope:** Minimal controller-friendly Vulkan launcher UI (console picker, wake button, Strict LAN toggle, quality/bitrate presets, HUD toggle), clean shutdown/reconnect after Steam Deck sleep/wake, self-contained SteamOS packaging (Flatpak or static-friendly bundle).
* **Exit Criteria:** Launchable straight from Steam Gaming Mode as a non-Steam app with zero terminal commands needed after initial setup.

---

## 10. Key Risks & Gotchas for Future AI Agents

1. **Do Not Use Browser/WebView/Electron Shortcuts:** Defeats the entire purpose of this project (latency, VA-API fragility, battery draw, mDNS ICE interference).
2. **Microsoft Protocol Volatility:** `xHome` endpoints, auth headers, and binary input packet versions can change without notice. Keep `auth/`, `xhome/`, and `protocol/` cleanly separated and well-tested against reference implementations (`xbox-xcloud-player`, `openxcloud`).
3. **Never Silently Fall Back to Software Decode:** If VA-API or `DMA-BUF` import fails, log loudly and surface a warning on the HUD rather than silently burning CPU on software H.264 decode.
4. **Steam Deck Sleep/Wake Handling:** SteamOS suspend/resume tears down network sockets and often stalls `ath11k` briefly. Detect dead ICE / RTP timeouts cleanly and offer instant 1-button reconnect without restarting the app.
5. **Gamescope & Present Modes:** Test both `VK_PRESENT_MODE_IMMEDIATE_KHR` (with SteamOS Allow Tearing ON) and `VK_PRESENT_MODE_MAILBOX_KHR`; ensure the app behaves cleanly in both SteamOS Gaming Mode (Gamescope) and Desktop Mode (KWin Wayland).
6. **Hardware Capture Card Path (Rejected for Primary Goal):** A Capture Card + Sunshine/Moonlight setup beats Remote Play on visual quality (HEVC/AV1, 50–100 Mbps, HDR) *not* on raw latency (~45–70 ms end-to-end due to ~30–50 ms capture card delay), and suffers from Xbox USB auth blocks (`0x82d60002`) and Remote Play HDR conflicts. Stay focused on the native `xHome` client unless the user explicitly pivots to image-quality-over-latency.
