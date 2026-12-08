#!/usr/bin/env bash
# Builds a lean, self-contained macOS `xStream.app` bundle + drag-to-Applications `.dmg`
# with zero Homebrew dependencies required on end-user Macs.
#
# Architecture:
#   1. Builds (and caches in /tmp/xb-macos-deps-<arch>) a minimal static FFmpeg 6.1.2 containing
#      ONLY the H.264 decoder + VideoToolbox hardware accelerator (~2 MB static, avoiding Homebrew
#      FFmpeg's ~50 transitive dylibs) AND classic SDL 2.30.11 from source (avoiding Homebrew's
#      `sdl2-compat`, which dynamically dlopen()s libSDL3 and pops a modal alert if unbundled).
#   2. Compiles `xstream` in release mode linking minimal static FFmpeg + real SDL 2.30.11.
#   3. Generates a full Retina `AppIcon.icns` from `packaging/xstream.svg` and writes a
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
APP_BUNDLE="${DIST_DIR}/xStream.app"
OUT_DMG="${DIST_DIR}/xStream-macos-${ARCH}.dmg"
MINIMAL_FFMPEG="${XB_MACOS_MINIMAL_FFMPEG:-1}"

# 1. Build/cache minimal static FFmpeg (H.264 + VideoToolbox ONLY) & real SDL 2.30.11 so the
#    .app stays ~6 MB and never accidentally bundles Homebrew's `sdl2-compat` (which dlopen()s SDL3).
if [[ "$MINIMAL_FFMPEG" == "1" ]]; then
    if [[ ! -f "${DEPS_PREFIX}/lib/pkgconfig/libavcodec.pc" || ! -f "${DEPS_PREFIX}/lib/libavcodec.a" ]]; then
        echo "==> Building minimal static FFmpeg 6.1.2 (H.264 + VideoToolbox only) into ${DEPS_PREFIX}..."
        SRC_DIR="/tmp/xb-macos-src-${ARCH}"
        rm -rf "$SRC_DIR"
        mkdir -p "$SRC_DIR" "$DEPS_PREFIX"
        curl --connect-timeout 30 --max-time 180 -fsSL "https://ffmpeg.org/releases/ffmpeg-6.1.2.tar.xz" -o "${SRC_DIR}/ffmpeg.tar.xz"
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

    if [[ ! -f "${DEPS_PREFIX}/lib/pkgconfig/sdl2.pc" || ! -f "${DEPS_PREFIX}/lib/libSDL2-2.0.0.dylib" ]]; then
        echo "==> Building classic SDL 2.30.11 (no sdl2-compat/SDL3 runtime dependency) into ${DEPS_PREFIX}..."
        SDL_SRC_DIR="/tmp/xb-macos-sdl2-src-${ARCH}"
        rm -rf "$SDL_SRC_DIR"
        mkdir -p "$SDL_SRC_DIR" "$DEPS_PREFIX"
        curl --connect-timeout 30 --max-time 180 -fsSL "https://github.com/libsdl-org/SDL/releases/download/release-2.30.11/SDL2-2.30.11.tar.gz" -o "${SDL_SRC_DIR}/sdl2.tar.gz"
        tar -xf "${SDL_SRC_DIR}/sdl2.tar.gz" -C "$SDL_SRC_DIR"
        pushd "${SDL_SRC_DIR}/SDL2-2.30.11" >/dev/null
        MACOSX_DEPLOYMENT_TARGET=12.0 ./configure \
            --prefix="${DEPS_PREFIX}" \
            --enable-shared \
            --disable-static
        make -j"$(sysctl -n hw.ncpu)"
        make install
        popd >/dev/null
        rm -rf "$SDL_SRC_DIR"
    else
        echo "==> Reusing cached classic SDL 2.30.11 in ${DEPS_PREFIX}"
    fi

    export PKG_CONFIG_PATH="${DEPS_PREFIX}/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
fi

echo "==> Building release binary for macOS (${ARCH})..."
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
        for dir in "$(dirname "$parent")" "${DEPS_PREFIX}/lib" /opt/homebrew/lib /usr/local/lib; do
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
if [[ -f "${FRAMEWORKS_DIR}/libSDL2-2.0.0.dylib" ]] && grep -aq "sdl2-compat" "${FRAMEWORKS_DIR}/libSDL2-2.0.0.dylib"; then
    echo "FAIL: Bundled libSDL2 is sdl2-compat (hidden libSDL3 dlopen dependency)!" >&2
    exit 1
fi
echo "PASS: xStream.app depends ONLY on Apple system frameworks and bundled Frameworks/!"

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
