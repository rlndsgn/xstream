# xboxstream

A bare-metal native Linux / SteamOS (and macOS) Xbox Remote Play (`xHome`) client built on **Rust + `str0m` (Sans-I/O WebRTC)** — engineered for minimum latency, deterministic direct LAN & direct P2P WAN routing, zero-copy hardware video decode/presentation, and low battery draw on **Steam Deck (OLED & LCD)** and Linux PCs.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full architecture, latency budget, and technical notes.

---

## Supported Devices

* **Steam Deck OLED & Steam Deck LCD** (SteamOS 3.x Gaming Mode & Desktop Mode — both use the same AMD Zen 2 + RDNA 2 + VCN 3.0 + Mesa RADV/VA-API + PipeWire + Gamescope stack)
* **Linux x86_64 PCs & handhelds** with AMD or Intel VA-API + Vulkan (`DRM_PRIME_2` zero-copy), with automatic SDL2 fallback on other GPUs
* **macOS (Apple Silicon & Intel)** via VideoToolbox hardware decode + Metal NV12 presentation + CoreAudio
* **Host Consoles:** Xbox Series X|S & Xbox One with Remote Play enabled (1440p60 / ~30 Mbps on Series X|S, 1080p60 on Xbox One)

---

## Key Features

* **Direct LAN & Direct P2P WAN (`str0m` Sans-I/O WebRTC):**
  * Injects real local IPv4 `host` ICE candidates directly (no browser mDNS masking), with **Strict LAN** at home and automatic Direct P2P WAN + TURN fallback when playing away from home.
  * Linux `recvmmsg(2)` batch UDP receive (24 packets/syscall), 8 MiB kernel socket buffer, `DSCP EF` Wi-Fi WMM priority for outbound controller input, and local Wake-on-Xbox (UDP 5050).
* **Zero-Copy Hardware Video Pipeline (~1.5 ms client CPU submit):**
  * Custom RFC 6184 H.264 Annex-B depacketizer (0 ms in-order path, recycled zero-alloc 64-byte-padded buffers, adaptive LAN/WAN NACK window, SPS/PPS caching, corruption gating + PLI recovery).
  * **Linux / SteamOS:** `libavcodec` (`VA-API`) → cached `DRM_PRIME_2` `DMA-BUF` → raw Vulkan (`ash`) with `VK_KHR_sampler_ycbcr_conversion` (BT.709 NV12) and explicit GPU-to-GPU **`DMA_BUF_IOCTL_EXPORT_SYNC_FILE` → `VK_KHR_external_semaphore_fd`** synchronization (overlapping VCN hardware decode with Vulkan submission).
  * 1-slot Latest-Frame Mailbox with OS-native `Condvar` wakeup (~0.07 ms wake latency, zero drift).
  * **macOS:** `VideoToolbox` unified-memory `CVPixelBuffer` NV12 lock → SDL2 Metal presentation.
* **Low-Latency Audio:**
  * Zero-copy Opus RTP → `libopus` 48 kHz stereo `f32` (in-band LBRR FEC + PLC) → soft-knee-limited volume boost (`1.75x` default on Steam Deck, adjustable via `--audio-gain`) → lock-free `rtrb` ring buffer with adaptive LAN/WAN jitter buffer → **PipeWire RT** (5.3 ms on Linux) / **CoreAudio** (macOS).
* **Steam Deck Daily-Driver Polish:**
  * **1-Click AppImage:** Graphical Microsoft Device Code sign-in works straight inside Steam Gaming Mode — no desktop browser or terminal required.
  * **Retro BIOS Boot Console:** Live startup, wake, and reconnect progress (cancellable anytime with `B` / `Esc`) instead of a black screen.
  * **Multi-Controller Steam Input + Haptics:** Opens all SDL2 controllers simultaneously (handles Steam Input virtual gamepad hot-plug + external Bluetooth pads), tuned Steam Deck LRA rumble curve, and `View + LB + RB` → Xbox Guide chord.
  * **Sleep/Wake & Stall Recovery:** Automatically taps Xbox Guide to pause before SteamOS suspend, reconnects smoothly on wake, and auto-recovers via the BIOS screen if Xbox stalls video mid-session.
  * **Zero-Overhead Telemetry HUD & Flight Recorder:** Toggle live HUD with **`View + Menu`** (or `F3` / `` ` ``), optional `--log` flight recorder (`xboxstream_session_latest.log`), and standalone `xboxstream diagnose` network/Wi-Fi/VA-API audit.

---

## Steam Deck Quick Start (AppImage)

1. Download **`xboxstream-x86_64.AppImage`** from GitHub **Releases** or the latest **Actions → Build SteamOS / Linux AppImage** artifact.
2. Copy it to your Steam Deck (e.g., `~/Applications/xboxstream-x86_64.AppImage`) and make it executable:
   ```bash
   chmod +x ~/Applications/xboxstream-x86_64.AppImage
   ```
3. Add `~/Applications/xboxstream-x86_64.AppImage` to Steam (**Games → Add a Non-Steam Game**) and launch directly from **Gaming Mode**!
   * On first run, an on-screen Microsoft sign-in code appears right inside Gaming Mode — sign in from your phone/PC and streaming starts automatically.
4. *(Optional)* Save persistent defaults or run a network audit in Desktop Mode Konsole:
   ```bash
   # Optional: save your Xbox LAN IP for instant Wake-on-Xbox & custom defaults
   ~/Applications/xboxstream-x86_64.AppImage config --wake-ip <XBOX_LAN_IP> --resolution 1440p --fullscreen true

   # Optional: adjust stream volume boost (0.0 to 3.0; default 1.75 on Steam Deck)
   ~/Applications/xboxstream-x86_64.AppImage config --audio-gain 1.75

   # Optional: audit LAN latency, Wi-Fi settings, VA-API, and PipeWire
   ~/Applications/xboxstream-x86_64.AppImage diagnose --ip <XBOX_LAN_IP>
   ```

### Recommended Steam Deck Settings
* **SteamOS Quick Access (`...`) per-game profile:**
  * **OLED:** **60 Hz** for exact 1:1 frame pacing (or **90 Hz** for ~2.8 ms lower scanout latency); **Disable Frame Limit = ON**; enable **Allow Tearing** if you want `VK_PRESENT_MODE_IMMEDIATE_KHR` lowest latency.
  * **LCD:** Native **60 Hz** locks 1:1 automatically; **Disable Frame Limit = ON**.
* **Wi-Fi stability (especially Steam Deck OLED):** Turn **OFF** *Steam Settings → Developer → Enable Wi-Fi Power Management*, and use an **80 MHz** non-DFS 5 GHz channel (e.g., Ch 36–48) with Smart Connect / Airtime Fairness disabled if you see periodic latency spikes.
* **Xbox Console:** Connect via wired Ethernet if possible and set **Power Options → Sleep** so Wake-on-Xbox and remote wake work automatically.

---

## macOS Quick Start (`.dmg` App Bundle)

1. Download **`XboxStream-macos-arm64.dmg`** from GitHub **Releases** (or build locally with `./packaging/build-macos-app.sh`).
2. Open the `.dmg` and drag **`XboxStream.app`** into **Applications**.
3. If macOS Gatekeeper flags the unsigned download, clear the quarantine attribute once in Terminal:
   ```bash
   xattr -cr /Applications/XboxStream.app
   ```
4. Double-click **`XboxStream`** — graphical Microsoft sign-in and streaming work with zero Terminal commands!
5. **Automatic Stutter-Free Wi-Fi Mode (macOS AWDL Guard):**
   * On first launch, XboxStream offers a one-time setup that installs a locked-down `/etc/sudoers.d/xboxstream-awdl` rule (permitting **only** `/sbin/ifconfig awdl0 down` and `/sbin/ifconfig awdl0 up`).
   * Once enabled, a zero-CPU kernel `PF_ROUTE` watcher automatically keeps `awdl0` suppressed **only while XboxStream's window is focused**, and immediately restores AirDrop, AirPlay, Handoff, and Sidecar whenever you **Cmd+Tab** away, minimize, or quit.
   * Manage or uninstall anytime via CLI:
     ```bash
     /Applications/XboxStream.app/Contents/MacOS/xboxstream setup-awdl --status
     /Applications/XboxStream.app/Contents/MacOS/xboxstream remove-awdl
     ```

---

## Local Build & Test (macOS / Linux)

* **macOS prerequisites:** `brew install rust ffmpeg opus sdl2 pkgconf`
* **Linux prerequisites:** `rust`, `ffmpeg`, `opus`, `sdl2`, `libva`, `pipewire`, `vulkan-headers`, `pkgconf`

```bash
cargo build --release
./target/release/xboxstream play --hud
```

### Controls
* **Gamepad:** All 15 Xbox buttons, sticks, triggers, main + impulse-trigger rumble.
  * **`View + Menu`:** Toggle live telemetry HUD
  * **`View + LB + RB`:** Xbox Guide (Nexus) button
* **Keyboard:** Arrows = D-Pad | `W/A/S/D` = Left Stick | `I/J/K/L` = Right Stick | `Enter`/`Space` = `A` | `Esc`/`Backspace` = `B` | `X`/`Y` | `Q`/`E` = `LB`/`RB` | `1`/`3` = `LT`/`RT` | `P`/`G`/`Home` = Guide | `Tab` = View | `M` = Menu | **`F3` / `` ` ``** = Telemetry HUD | `F11` / `Cmd+F` = Fullscreen | `F5` = Keyframe | `Ctrl+Q` / `Cmd+Q` = Quit.
