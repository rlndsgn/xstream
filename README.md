<p align="center">
  <img src="packaging/xstream-256.png" width="140" alt="xStream logo" />
</p>

<h1 align="center">xStream</h1>

<p align="center">
  A fast, native <strong>Xbox Remote Play</strong> &amp; <strong>Xbox Cloud Gaming (xCloud)</strong> app built for <strong>Steam Deck (OLED &amp; LCD)</strong>, <strong>Mac (Apple Silicon)</strong>, and <strong>Meta Quest 3</strong>.
</p>

I made this app for myself because other Xbox streaming options felt a bit slow and buggy on my network. It's built to be lightweight, low-latency, and easy to just open and play — no browser windows, no complicated setup.

> **Before you start:** If you're using **Xbox Remote Play**, make sure **Remote features** are turned on in your Xbox settings (*Settings → Devices & connections → Remote features*). If you have **Xbox Cloud Gaming (xCloud)** access (Game Pass or free-to-play cloud titles), you can pick **Remote Play** or **Stream xCloud Games** right from the startup boot menu.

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

## Install on Meta Quest 3 (Sideload APK)

1. Go to the **[Latest Release](https://github.com/rlndsgn/xstream/releases/latest)** and download **`xStream-quest-arm64.apk`**.
2. Sideload it to your Quest 3 using **SideQuest** (or `adb install -r xStream-quest-arm64.apk`).
3. Pair an Xbox (or compatible Bluetooth) controller to your Quest 3 and open **xStream** from *App Library → Unknown Sources*.

- **Updating later:** Install the new APK **over the existing app** (do **not** uninstall first) — your Microsoft sign-in is preserved across updates.
- **2D Window, VR Theater & Optional AI 3D:** Long-press **`View + Menu`** while streaming to open the Quick Stream Menu, where you can switch between the **2D multitasking panel** and **OpenXR VR Theater** (flat/curved screen, passthrough or dark theater, native SBS 3D, or toggle experimental **on-device AI 2D-to-3D**).

---

## Sign-In & Privacy

The first time you launch xStream, it shows a **Microsoft sign-in code** right on screen. You log in on Microsoft's own website from your phone or browser.

- **xStream never sees your password** and **never sends your data to anyone** — it only talks directly to official Microsoft/Xbox servers and your own Xbox.
- **What is saved locally (on your device only):** Just a Microsoft session token file (`tokens.json`, locked to your user account / app-private storage) so you don't have to sign in every time you open the app:
  - **Steam Deck / Linux:** `~/.config/xstream/tokens.json`
  - **macOS:** `~/Library/Application Support/xstream/tokens.json`
  - **Meta Quest 3:** Android app-private storage (automatically wiped if you uninstall, preserved when updating in-place)
- Delete that file (or clear app data on Quest) anytime to sign out completely.

---

## Handy Shortcuts

| Action | Controller | Keyboard |
| :--- | :--- | :--- |
| **Xbox Guide Button** | `View + LB + RB` | **`P`** (or `Home` / `G`) |
| **Show / Hide Stats Overlay** | Short-press `View + Menu` | **`F3`** (or `` ` ``) |
| **Quick Stream Menu** *(Return to UI / Quest 3D & Theater)* | Long-press `View + Menu` | — |
| **Switch Cloud UI Tabs** | `LB` / `RB` | `Q` / `E` |
| **Toggle Fullscreen** | — | `F11` / `Cmd+F` |
| **Quit** | — | `Cmd+Q` / `Ctrl+Q` |

> **Steam Deck Back Pedal Tip:** In Steam's controller layout for xStream, enable the back grip buttons and map **`L4` → `F3`** (toggle the performance stats overlay on/off) and **`R4` → `P`** (instant one-press Xbox Guide button)!

---

<details>
<summary><strong>For developers & advanced options</strong></summary>

xStream is written in native **Rust + `str0m` (Sans-I/O WebRTC)** with zero-copy hardware video decode:
- **SteamOS / Linux:** `VA-API → Vulkan DMA-BUF` + `PipeWire RT`
- **macOS (Apple Silicon):** pure Apple-native `AppKit` + `VideoToolbox → Metal Zero-Copy` + `CoreAudio RT` + 4-channel `CoreHaptics` (**zero FFmpeg, zero SDL2**)
- **Meta Quest 3 (Android `arm64-v8a`):** native `AMediaCodec → AHardwareBuffer Vulkan` + `AAudio` + Hybrid 2D / `OpenXR` Stereo Theater + optional offline ONNX `Depth Anything V2 Small` AI 3D (**zero FFmpeg, zero SDL2**)

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for architecture details.

### Optional CLI Commands
```bash
# Save default Xbox IP (for Wake-on-Xbox), resolution, or volume boost
xstream config --wake-ip <XBOX_LAN_IP> --resolution 1440p --audio-gain 1.75

# Record microsecond per-frame timing CSV & hardware diagnostics during a session
xstream play --log

# Run a quick LAN / Wi-Fi / hardware decode diagnostic
xstream diagnose --ip <XBOX_LAN_IP>

# macOS only: check or remove the one-time AWDL Wi-Fi helper rule
/Applications/xStream.app/Contents/MacOS/xstream setup-awdl --status
/Applications/xStream.app/Contents/MacOS/xstream remove-awdl
```

### Build from Source
- **macOS:** `brew install rust opus pkgconf` then `./packaging/build-macos-app.sh`
- **Linux:** install `rust`, `ffmpeg`, `opus`, `sdl2`, `libva`, `pipewire`, `vulkan-headers`, `pkgconf`, then `cargo build --release`
- **Meta Quest 3:** install Rust `aarch64-linux-android`, Android NDK/SDK 34, Java 17+, then `./packaging/build-quest-apk.sh`

</details>

---

*xStream is an independent, unofficial open-source project and is not affiliated with or endorsed by Microsoft or Xbox.*
