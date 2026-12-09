<p align="center">
  <img src="packaging/xstream-256.png" width="140" alt="xStream logo" />
</p>

<h1 align="center">xStream</h1>

<p align="center">
  A fast, simple Xbox Remote Play app built for <strong>Steam Deck (OLED &amp; LCD)</strong> and <strong>Mac</strong>.
</p>

I made this app for myself because other Xbox streaming options felt a bit slow and buggy on my network. It's built to be lightweight, low-latency, and easy to just open and play — no browser windows, no complicated setup.

> **Before you start:** Make sure **Remote features** are turned on in your Xbox settings (*Settings → Devices & connections → Remote features*).

---

## Install on Steam Deck (OLED & LCD)

1. Switch your Steam Deck to **Desktop Mode**.
2. Go to the **[Latest Release](https://github.com/rlndsgn/xstream/releases/latest)** and download **`xstream-x86_64.AppImage`**.
3. Move it to your **Applications** folder (or wherever you like).
4. **Right-click** the file → **Properties** → **Permissions** → check **"Allow executing file as program"**.
5. Open Steam, add it as a **Non-Steam Game**, switch back to **Gaming Mode**, and launch it. Enjoy!

*(Optional Steam Deck tips: In the `...` Quick Access menu, turn **Disable Frame Limit ON**; and if you get Wi-Fi hiccups on OLED, turn **OFF** Settings → Developer → Enable Wi-Fi Power Management.)*

---

## Install on Mac (Apple Silicon)

1. Go to the **[Latest Release](https://github.com/rlndsgn/xstream/releases/latest)** and download **`xStream-macos-arm64.dmg`**.
2. Open the `.dmg` file and drag **xStream** into your **Applications** folder.
3. Open **xStream** from Applications.
   * *If macOS warns that the app is from an unidentified developer (since this is a free open-source hobby app without a paid Apple certificate), run this once in Terminal:*
     ```bash
     xattr -cr /Applications/xStream.app
     ```

### Important Note for Mac Users (Stutter-Free Wi-Fi)

If you just stream on a Mac out of the box, it will stutter every second. This happens because of a built-in macOS feature called **AWDL**, which your Mac uses in the background to stay in touch with nearby iPhones, iPads, AirDrop, and Handoff. It's great for everyday use, but it causes constant lag spikes during game streaming.

To fix this, the **first time** you open xStream on Mac, it offers a one-time setup that asks for your Mac admin permission to pause AWDL **only while you are playing and the xStream window is in focus**.
- The instant you switch to another window (`Cmd+Tab`), minimize, or close the app, it turns AWDL right back on so AirDrop, AirPlay, and Handoff work as usual.
- It only grants permission to toggle that one Wi-Fi interface (`awdl0`) and nothing else — and if you don't want to enable it, you can just click **Not Now** (or ask your favorite AI to review the open-source code in `src/awdl.rs` to verify it's safe).

---

## Sign-In & Privacy

The first time you launch xStream, it shows a **Microsoft sign-in code** right on screen. You log in on Microsoft's own website from your phone or browser.

- **xStream never sees your password** and **never sends your data to anyone** — it only talks directly to official Microsoft/Xbox servers and your own Xbox.
- **What is saved locally (on your device only):** Just a Microsoft session token file (`tokens.json`, locked to your user account only) so you don't have to sign in every time you open the app:
  - **Steam Deck / Linux:** `~/.config/xstream/tokens.json`
  - **macOS:** `~/Library/Application Support/xstream/tokens.json`
- Delete that file anytime to sign out completely.

---

## Handy Shortcuts

| Action | Controller | Keyboard |
| :--- | :--- | :--- |
| **Xbox Guide Button** | `View + LB + RB` | **`P`** (or `Home` / `G`) |
| **Show / Hide Stats Overlay** | `View + Menu` | **`F3`** (or `` ` ``) |
| **Toggle Fullscreen** | — | `F11` / `Cmd+F` |
| **Quit** | — | `Cmd+Q` / `Ctrl+Q` |

> **Steam Deck Back Pedal Tip:** In Steam's controller layout for xStream, enable the back grip buttons and map **`L4` → `F3`** (toggle the performance stats overlay on/off) and **`R4` → `P`** (instant one-press Xbox Guide button)!

---

<details>
<summary><strong>For developers & advanced options</strong></summary>

xStream is written in native **Rust + `str0m` (Sans-I/O WebRTC)** with zero-copy hardware video decode (`VA-API → Vulkan DMA-BUF` + `PipeWire RT` on Linux/SteamOS; pure Apple-native `AppKit` + `VideoToolbox → Metal Zero-Copy` + `CoreAudio RT` + 4-channel `CoreHaptics` with **zero FFmpeg and zero SDL2** on macOS). See [PROJECT_PLAN.md](PROJECT_PLAN.md) for architecture details.

### Optional CLI Commands
```bash
# Save default Xbox IP (for Wake-on-Xbox), resolution, or volume boost
xstream config --wake-ip <XBOX_LAN_IP> --resolution 1440p --audio-gain 1.75

# Run a quick LAN / Wi-Fi / hardware decode diagnostic
xstream diagnose --ip <XBOX_LAN_IP>

# macOS only: check or remove the one-time AWDL Wi-Fi helper rule
/Applications/xStream.app/Contents/MacOS/xstream setup-awdl --status
/Applications/xStream.app/Contents/MacOS/xstream remove-awdl
```

### Build from Source
- **macOS:** `brew install rust opus pkgconf` then `./packaging/build-macos-app.sh`
- **Linux:** install `rust`, `ffmpeg`, `opus`, `sdl2`, `libva`, `pipewire`, `vulkan-headers`, `pkgconf`, then `cargo build --release`

</details>

---

*xStream is an independent, unofficial open-source project and is not affiliated with or endorsed by Microsoft or Xbox.*
