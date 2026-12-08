#!/usr/bin/env bash
# Builds a lean, self-contained macOS `xStream.app` bundle + drag-to-Applications `.dmg`
# with ZERO FFmpeg and ZERO SDL2 dependencies!
#
# Architecture:
#   1. Compiles `xstream` in release mode linking pure Apple system frameworks:
#      AppKit (NSWindow + CAMetalLayer), VideoToolbox, Metal zero-copy (CVMetalTextureCache),
#      CoreAudio RT (AudioUnit HALOutput), GameController + 4-channel CoreHaptics, and IOKit.
#   2. Generates a full Retina `AppIcon.icns` from `packaging/xstream.png` and writes a
#      macOS-native `Info.plist` (Retina HiDPI, Local Network usage description, Game Mode).
#   3. Bundles the ONLY remaining non-system dylib (`libopus.0.dylib`) into `Contents/Frameworks/`,
#      rewrites every Mach-O install name to `@executable_path/../Frameworks/...`, verifies zero
#      `/opt/homebrew`, `/usr/local`, `libSDL2`, or `libavcodec` leaks via `otool -L`, ad-hoc
#      signs inside `/tmp`, and packs a compressed `.dmg`.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "ERROR: build-macos-app.sh must run on macOS." >&2
    exit 1
fi

ARCH="$(uname -m)"
VERSION="${XB_APP_VERSION:-$(awk -F'"' '/^version[[:space:]]*=/{print $2; exit}' Cargo.toml)}"
DIST_DIR="${ROOT_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/xStream.app"
OUT_DMG="${DIST_DIR}/xStream-macos-${ARCH}.dmg"

echo "==> Building pure Apple-native release binary for macOS (${ARCH})..."
cargo build --release

BIN_PATH="${ROOT_DIR}/target/release/xstream"
if [[ ! -x "$BIN_PATH" ]]; then
    echo "ERROR: Missing compiled binary at $BIN_PATH" >&2
    exit 1
fi

# 2. Assemble, iconify, bundle, verify, and codesign inside /tmp (avoids iCloud/FileProvider
#    xattr detritus like `com.apple.FinderInfo` / `com.apple.fileprovider.fpfs#P` inside ~/Documents)
WORK_TMP="$(mktemp -d /tmp/xb-macos-stage.XXXXXX)"
trap 'rm -rf "$WORK_TMP"' EXIT
STAGE_APP="${WORK_TMP}/xStream.app"

echo "==> Assembling ${STAGE_APP}..."
mkdir -p \
    "${STAGE_APP}/Contents/MacOS" \
    "${STAGE_APP}/Contents/Frameworks" \
    "${STAGE_APP}/Contents/Resources"

cp "$BIN_PATH" "${STAGE_APP}/Contents/MacOS/xstream"
chmod +x "${STAGE_APP}/Contents/MacOS/xstream"

# Generate multi-resolution Retina AppIcon.icns from packaging/xstream.png (or fallback SVG)
MASTER_PNG="${WORK_TMP}/icon_1024.png"

if [[ -f "${ROOT_DIR}/packaging/xstream.png" ]]; then
    cp "${ROOT_DIR}/packaging/xstream.png" "$MASTER_PNG"
elif command -v rsvg-convert >/dev/null 2>&1 && [[ -f "${ROOT_DIR}/packaging/xstream.svg" ]]; then
    rsvg-convert -w 1024 -h 1024 "${ROOT_DIR}/packaging/xstream.svg" -o "$MASTER_PNG"
elif command -v qlmanage >/dev/null 2>&1 && [[ -f "${ROOT_DIR}/packaging/xstream.svg" ]]; then
    qlmanage -t -s 1024 -o "$WORK_TMP" "${ROOT_DIR}/packaging/xstream.svg" >/dev/null 2>&1 || true
    if [[ -f "${WORK_TMP}/xstream.svg.png" ]]; then
        cp "${WORK_TMP}/xstream.svg.png" "$MASTER_PNG"
    fi
fi

if [[ -f "$MASTER_PNG" ]]; then
    ICONSET="${WORK_TMP}/AppIcon.iconset"
    mkdir -p "$ICONSET"
    for sz in 16 32 128 256 512; do
        sips -z "$sz" "$sz" "$MASTER_PNG" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
        sz2=$((sz * 2))
        sips -z "$sz2" "$sz2" "$MASTER_PNG" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
    done
    iconutil -c icns "$ICONSET" -o "${STAGE_APP}/Contents/Resources/AppIcon.icns"
    echo "  [ICON] Generated AppIcon.icns"
else
    echo "  [WARN] Could not rasterize packaging/xstream.svg; continuing without custom .icns"
fi

# 3. Write Info.plist (HiDPI Retina, macOS Game Mode, Local Network permission prompt)
cat << EOF > "${STAGE_APP}/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>xStream</string>
    <key>CFBundleDisplayName</key>
    <string>xStream</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.rlndsgn.xstream</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleExecutable</key>
    <string>xstream</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.games</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>GCSupportsControllerUserInteraction</key>
    <true/>
    <key>GCSupportedGameControllers</key>
    <array>
        <dict>
            <key>ProfileName</key>
            <string>ExtendedGamepad</string>
        </dict>
    </array>
    <key>NSLocalNetworkUsageDescription</key>
    <string>xStream connects directly to your Xbox console over your local network for low-latency Remote Play.</string>
</dict>
</plist>
EOF

# 4. Recursively bundle non-system dylibs (e.g. libSDL2, libopus) & rewrite Mach-O install names
echo "==> Bundling non-system dylibs into Contents/Frameworks/..."

is_apple_system_lib() {
    case "$1" in
        /System/*|/usr/lib/*) return 0 ;;
        *) return 1 ;;
    esac
}

resolve_dylib_path() {
    local dep="$1"
    local parent="$2"
    if [[ "$dep" == /* && -f "$dep" ]]; then
        echo "$dep"
        return 0
    fi
    if [[ "$dep" == @loader_path/* ]]; then
        local rel="${dep#@loader_path/}"
        local cand="$(dirname "$parent")/${rel}"
        [[ -f "$cand" ]] && { echo "$cand"; return 0; }
    fi
    if [[ "$dep" == @rpath/* ]]; then
        local rel="${dep#@rpath/}"
        for dir in "$(dirname "$parent")" /opt/homebrew/lib /usr/local/lib; do
            [[ -f "${dir}/${rel}" ]] && { echo "${dir}/${rel}"; return 0; }
        done
    fi
    return 1
}

FRAMEWORKS_DIR="${STAGE_APP}/Contents/Frameworks"
QUEUE=("${STAGE_APP}/Contents/MacOS/xstream")
SEEN_NAMES="|"

while [[ ${#QUEUE[@]} -gt 0 ]]; do
    CURR="${QUEUE[0]}"
    QUEUE=("${QUEUE[@]:1}")

    while IFS= read -r dep; do
        [[ -n "$dep" ]] || continue
        if is_apple_system_lib "$dep"; then
            continue
        fi
        if [[ "$dep" == @executable_path/../Frameworks/* ]]; then
            continue
        fi

        resolved="$(resolve_dylib_path "$dep" "$CURR" || true)"
        if [[ -z "$resolved" || ! -f "$resolved" ]]; then
            echo "ERROR: Could not resolve non-system dylib '$dep' referenced by '$CURR'" >&2
            exit 1
        fi

        base="$(basename "$resolved")"
        dest="${FRAMEWORKS_DIR}/${base}"

        if [[ "$SEEN_NAMES" != *"|${base}|"* ]]; then
            SEEN_NAMES="${SEEN_NAMES}${base}|"
            echo "  [BUNDLE] ${base} <- ${resolved}"
            cp -L "$resolved" "$dest"
            chmod 644 "$dest"
            install_name_tool -id "@executable_path/../Frameworks/${base}" "$dest"
            QUEUE+=("$dest")
        fi

        install_name_tool -change "$dep" "@executable_path/../Frameworks/${base}" "$CURR"
    done < <(otool -L "$CURR" | tail -n +2 | awk '{print $1}')
done

# 5. Hard standalone verification gate: zero /opt/homebrew or /usr/local paths may remain!
echo "==> Verifying standalone Mach-O library cleanliness..."
FAILED_GATE=0
for bin in "${STAGE_APP}/Contents/MacOS/xstream" "${FRAMEWORKS_DIR}/"*.dylib; do
    [[ -e "$bin" ]] || continue
    while IFS= read -r dep; do
        [[ -n "$dep" ]] || continue
        if ! is_apple_system_lib "$dep" && [[ "$dep" != @executable_path/../Frameworks/* ]]; then
            echo "ERROR: Non-portable library path leaked in $(basename "$bin"): $dep" >&2
            FAILED_GATE=1
        fi
    done < <(otool -L "$bin" | tail -n +2 | awk '{print $1}')
done

if [[ "$FAILED_GATE" -ne 0 ]]; then
    echo "FAIL: macOS bundle standalone verification failed!" >&2
    exit 1
fi
if ls "${FRAMEWORKS_DIR}/"libSDL2* "${FRAMEWORKS_DIR}/"libavcodec* >/dev/null 2>&1; then
    echo "FAIL: Unexpected SDL2 or FFmpeg dylib found in pure Apple-native macOS bundle!" >&2
    exit 1
fi
echo "PASS: xStream.app depends ONLY on Apple system frameworks and libopus (ZERO SDL2, ZERO FFmpeg)!"

# 6. Strip Finder/quarantine xattrs & ad-hoc sign in /tmp so iCloud FileProvider cannot interfere
echo "==> Ad-hoc code signing xStream.app..."
xattr -cr "$STAGE_APP"
codesign --force --deep --sign - "$STAGE_APP"

# Smoke-test the bundled binary
"${STAGE_APP}/Contents/MacOS/xstream" --help >/dev/null

# 7. Pack a clean drag-to-Applications compressed DMG from the signed /tmp bundle
echo "==> Packing ${OUT_DMG}..."
mkdir -p "$DIST_DIR"
DMG_STAGE="${WORK_TMP}/dmg_stage"
mkdir -p "$DMG_STAGE"
cp -R "$STAGE_APP" "${DMG_STAGE}/xStream.app"
ln -s /Applications "${DMG_STAGE}/Applications"
rm -f "$OUT_DMG"
hdiutil create \
    -volname "xStream" \
    -srcfolder "$DMG_STAGE" \
    -ov \
    -format UDZO \
    "$OUT_DMG" >/dev/null

# Copy signed app into dist/ for direct local double-click testing
rm -rf "$APP_BUNDLE"
cp -R "$STAGE_APP" "$APP_BUNDLE"

ls -lh "$OUT_DMG"
echo "==> SUCCESS: Built ${APP_BUNDLE} and ${OUT_DMG}"
