#!/usr/bin/env bash
# Builds a lean, self-contained macOS `XboxStream.app` bundle + drag-to-Applications `.dmg`
# with zero Homebrew dependencies required on end-user Macs.
#
# Architecture:
#   1. Builds (and caches in /tmp/xb-macos-deps) a minimal static FFmpeg 6.1.2 containing ONLY
#      the H.264 decoder + VideoToolbox hardware accelerator (~2 MB static, avoiding Homebrew
#      FFmpeg's ~50 transitive dylibs).
#   2. Compiles `xboxstream` in release mode linking minimal static FFmpeg + Apple frameworks.
#   3. Generates a full Retina `AppIcon.icns` from `packaging/xboxstream.svg` and writes a
#      macOS-native `Info.plist` (Retina HiDPI, Local Network usage description, Game Mode).
#   4. Bundles all remaining non-system dylibs (SDL2, libopus) into `Contents/Frameworks/`,
#      rewrites every Mach-O install name to `@executable_path/../Frameworks/...`, verifies zero
#      `/opt/homebrew` or `/usr/local` leaks via `otool -L`, ad-hoc signs, and packs a `.dmg`.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "ERROR: build-macos-app.sh must run on macOS." >&2
    exit 1
fi

ARCH="$(uname -m)"
VERSION="${XB_APP_VERSION:-$(awk -F'"' '/^version[[:space:]]*=/{print $2; exit}' Cargo.toml)}"
DEPS_PREFIX="${XB_MACOS_DEPS_PREFIX:-/tmp/xb-macos-deps-${ARCH}}"
DIST_DIR="${ROOT_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/XboxStream.app"
OUT_DMG="${DIST_DIR}/XboxStream-macos-${ARCH}.dmg"
MINIMAL_FFMPEG="${XB_MACOS_MINIMAL_FFMPEG:-1}"

# 1. Build/cache minimal static FFmpeg (H.264 + VideoToolbox ONLY) so the .app stays ~6 MB
if [[ "$MINIMAL_FFMPEG" == "1" ]]; then
    if [[ ! -f "${DEPS_PREFIX}/lib/pkgconfig/libavcodec.pc" || ! -f "${DEPS_PREFIX}/lib/libavcodec.a" ]]; then
        echo "==> Building minimal static FFmpeg 6.1.2 (H.264 + VideoToolbox only) into ${DEPS_PREFIX}..."
        SRC_DIR="/tmp/xb-macos-src-${ARCH}"
        rm -rf "$SRC_DIR"
        mkdir -p "$SRC_DIR" "$DEPS_PREFIX"
        curl -fsSL "https://ffmpeg.org/releases/ffmpeg-6.1.2.tar.xz" -o "${SRC_DIR}/ffmpeg.tar.xz"
        tar -xf "${SRC_DIR}/ffmpeg.tar.xz" -C "$SRC_DIR"
        pushd "${SRC_DIR}/ffmpeg-6.1.2" >/dev/null
        ./configure \
            --prefix="${DEPS_PREFIX}" \
            --enable-static \
            --disable-shared \
            --enable-pic \
            --disable-programs \
            --disable-doc \
            --disable-avdevice \
            --disable-avformat \
            --disable-swresample \
            --disable-swscale \
            --disable-postproc \
            --disable-avfilter \
            --disable-everything \
            --disable-autodetect \
            --enable-avcodec \
            --enable-avutil \
            --enable-decoder=h264 \
            --enable-videotoolbox \
            --enable-hwaccel=h264_videotoolbox
        make -j"$(sysctl -n hw.ncpu)"
        make install
        popd >/dev/null
        rm -rf "$SRC_DIR"
    else
        echo "==> Reusing cached minimal static FFmpeg in ${DEPS_PREFIX}"
    fi
    export PKG_CONFIG_PATH="${DEPS_PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
fi

echo "==> Building release binary for macOS (${ARCH})..."
cargo build --release

BIN_PATH="${ROOT_DIR}/target/release/xboxstream"
if [[ ! -x "$BIN_PATH" ]]; then
    echo "ERROR: Missing compiled binary at $BIN_PATH" >&2
    exit 1
fi

echo "==> Assembling ${APP_BUNDLE}..."
rm -rf "$APP_BUNDLE"
mkdir -p \
    "${APP_BUNDLE}/Contents/MacOS" \
    "${APP_BUNDLE}/Contents/Frameworks" \
    "${APP_BUNDLE}/Contents/Resources"

cp "$BIN_PATH" "${APP_BUNDLE}/Contents/MacOS/xboxstream"
chmod +x "${APP_BUNDLE}/Contents/MacOS/xboxstream"

# 2. Generate multi-resolution Retina AppIcon.icns from packaging/xboxstream.svg
ICON_TMP="$(mktemp -d /tmp/xb-icon.XXXXXX)"
trap 'rm -rf "$ICON_TMP"' EXIT
MASTER_PNG="${ICON_TMP}/icon_1024.png"

if command -v rsvg-convert >/dev/null 2>&1; then
    rsvg-convert -w 1024 -h 1024 "${ROOT_DIR}/packaging/xboxstream.svg" -o "$MASTER_PNG"
elif command -v qlmanage >/dev/null 2>&1; then
    qlmanage -t -s 1024 -o "$ICON_TMP" "${ROOT_DIR}/packaging/xboxstream.svg" >/dev/null 2>&1 || true
    if [[ -f "${ICON_TMP}/xboxstream.svg.png" ]]; then
        cp "${ICON_TMP}/xboxstream.svg.png" "$MASTER_PNG"
    fi
fi

if [[ -f "$MASTER_PNG" ]]; then
    ICONSET="${ICON_TMP}/AppIcon.iconset"
    mkdir -p "$ICONSET"
    for sz in 16 32 128 256 512; do
        sips -z "$sz" "$sz" "$MASTER_PNG" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
        sz2=$((sz * 2))
        sips -z "$sz2" "$sz2" "$MASTER_PNG" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
    done
    iconutil -c icns "$ICONSET" -o "${APP_BUNDLE}/Contents/Resources/AppIcon.icns"
    echo "  [ICON] Generated AppIcon.icns"
else
    echo "  [WARN] Could not rasterize packaging/xboxstream.svg; continuing without custom .icns"
fi

# 3. Write Info.plist (HiDPI Retina, macOS Game Mode, Local Network permission prompt)
cat << EOF > "${APP_BUNDLE}/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>XboxStream</string>
    <key>CFBundleDisplayName</key>
    <string>XboxStream</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.rlndsgn.xboxstream</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleExecutable</key>
    <string>xboxstream</string>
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
    <key>NSLocalNetworkUsageDescription</key>
    <string>XboxStream connects directly to your Xbox console over your local network for low-latency Remote Play.</string>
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

FRAMEWORKS_DIR="${APP_BUNDLE}/Contents/Frameworks"
QUEUE=("${APP_BUNDLE}/Contents/MacOS/xboxstream")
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
for bin in "${APP_BUNDLE}/Contents/MacOS/xboxstream" "${FRAMEWORKS_DIR}/"*.dylib; do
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
echo "PASS: XboxStream.app depends ONLY on Apple system frameworks and bundled Frameworks/!"

# 6. Strip Finder/quarantine xattrs & ad-hoc sign so Apple Silicon macOS executes cleanly
echo "==> Ad-hoc code signing XboxStream.app..."
xattr -cr "$APP_BUNDLE"
codesign --force --deep --sign - "$APP_BUNDLE"

# Smoke-test the bundled binary
"${APP_BUNDLE}/Contents/MacOS/xboxstream" --help >/dev/null

# 7. Pack a clean drag-to-Applications compressed DMG
echo "==> Packing ${OUT_DMG}..."
DMG_STAGE="${ICON_TMP}/dmg_stage"
mkdir -p "$DMG_STAGE"
cp -R "$APP_BUNDLE" "${DMG_STAGE}/XboxStream.app"
ln -s /Applications "${DMG_STAGE}/Applications"
rm -f "$OUT_DMG"
hdiutil create \
    -volname "XboxStream" \
    -srcfolder "$DMG_STAGE" \
    -ov \
    -format UDZO \
    "$OUT_DMG" >/dev/null

ls -lh "$OUT_DMG"
echo "==> SUCCESS: Built ${APP_BUNDLE} and ${OUT_DMG}"
