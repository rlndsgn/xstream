#!/usr/bin/env bash
# Builds a lean, self-contained Linux x86_64 AppImage for Steam Deck / SteamOS & desktop Linux.
#
# Critical SteamOS compatibility & zero-copy invariants:
#   1. Only links against universal SteamOS host libraries (glibc, libva, libva-drm, libdrm,
#      libpipewire-0.3, libvulkan) — NEVER against Ubuntu-only SONAMEs (libselinux, libpcre.so.3,
#      libpulsecommon-15.99.so, etc.).
#   2. Never bundles host GPU/audio/display drivers so AMD VCN VA-API Zero-Copy, Vulkan DMA-BUF,
#      and PipeWire RT run directly on SteamOS bare metal with 0.0 ms latency penalty.
#   3. Hard-verifies the final AppDir dependency list and fails CI if any non-SteamOS host lib leaks in.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

BIN_PATH="${ROOT_DIR}/target/release/xstream"
APPDIR="${ROOT_DIR}/dist/AppDir"
OUT_APPIMAGE="${ROOT_DIR}/dist/xstream-x86_64.AppImage"

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "ERROR: build-appimage.sh must run on Linux x86_64 (e.g. GitHub Actions ubuntu-22.04)." >&2
    exit 1
fi

echo "==> Building release binary (x86-64-v3 AVX2/FMA/BMI2/POPCNT for Steam Deck Zen 2)..."
RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v3" cargo build --release

if [[ ! -x "$BIN_PATH" ]]; then
    echo "ERROR: Missing compiled binary at $BIN_PATH" >&2
    exit 1
fi

rm -rf "$APPDIR"
mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/lib" "${ROOT_DIR}/dist"

cp "$BIN_PATH" "${APPDIR}/usr/bin/xstream"
chmod +x "${APPDIR}/usr/bin/xstream"

cp "${ROOT_DIR}/packaging/xstream.desktop" "${APPDIR}/xstream.desktop"

# Bundle crisp 256x256 PNG icon so appimagetool validates .DirIcon cleanly
if [[ -f "${ROOT_DIR}/packaging/xstream-256.png" ]]; then
    cp "${ROOT_DIR}/packaging/xstream-256.png" "${APPDIR}/xstream.png"
    cp "${APPDIR}/xstream.png" "${APPDIR}/.DirIcon"
elif [[ -f "${ROOT_DIR}/packaging/xstream.png" ]]; then
    cp "${ROOT_DIR}/packaging/xstream.png" "${APPDIR}/xstream.png"
    cp "${APPDIR}/xstream.png" "${APPDIR}/.DirIcon"
elif command -v rsvg-convert >/dev/null 2>&1 && [[ -f "${ROOT_DIR}/packaging/xstream.svg" ]]; then
    rsvg-convert -w 256 -h 256 "${ROOT_DIR}/packaging/xstream.svg" -o "${APPDIR}/xstream.png"
    cp "${APPDIR}/xstream.png" "${APPDIR}/.DirIcon"
else
    cp "${ROOT_DIR}/packaging/xstream.svg" "${APPDIR}/xstream.svg"
    cp "${ROOT_DIR}/packaging/xstream.svg" "${APPDIR}/.DirIcon"
fi

# AppRun: sets LD_LIBRARY_PATH to bundled libs (minimal dlopen SDL2 + libopus),
# and captures stdout/stderr to ~/.config/xstream/xstream.log when launched graphically
# (e.g. from Steam Deck Gaming Mode) so errors are never lost.
cat << 'EOF' > "${APPDIR}/AppRun"
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="${HERE}/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ ! -t 1 && $# -eq 0 ]]; then
    LOG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/xstream"
    mkdir -p "$LOG_DIR"
    exec "${HERE}/usr/bin/xstream" > "${LOG_DIR}/xstream.log" 2>&1
else
    exec "${HERE}/usr/bin/xstream" "$@"
fi
EOF
chmod +x "${APPDIR}/AppRun"

# Strict SteamOS-guaranteed host libraries (all exist with identical SONAME on SteamOS 3.4+).
# Everything NOT in this list is bundled into AppDir/usr/lib.
is_steamos_host_lib() {
    local base="$1"
    case "$base" in
        linux-vdso.so*|ld-linux*.so*|libc.so.6|libm.so.6|libdl.so.2|libpthread.so.0|librt.so.1|\
        libresolv.so.2|libgcc_s.so.1|libstdc++.so.6|\
        libva.so.2|libva-drm.so.2|libdrm.so.2|\
        libpipewire-0.3.so.0|libvulkan.so.1)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

echo "==> Inspecting & bundling non-host shared libraries..."
declare -A SEEN=()
QUEUE=("$BIN_PATH")

while [[ ${#QUEUE[@]} -gt 0 ]]; do
    CURR="${QUEUE[0]}"
    QUEUE=("${QUEUE[@]:1}")

    while IFS= read -r line; do
        if [[ "$line" =~ =\>[[:space:]]+(/[^[:space:]]+) ]]; then
            lib_path="${BASH_REMATCH[1]}"
            lib_name="$(basename "$lib_path")"
            if [[ -n "${SEEN[$lib_name]:-}" ]]; then
                continue
            fi
            SEEN["$lib_name"]=1

            if is_steamos_host_lib "$lib_name"; then
                echo "  [STEAMOS HOST] $lib_name"
            elif [[ -f "$lib_path" ]]; then
                echo "  [BUNDLE]       $lib_name <- $lib_path"
                cp -L "$lib_path" "${APPDIR}/usr/lib/${lib_name}"
                QUEUE+=("$lib_path")
            fi
        fi
    done < <(ldd "$CURR" 2>/dev/null || true)
done

# Hard SteamOS compatibility gate: verify zero Ubuntu-only libs remain unresolved or leaked!
echo "==> Verifying SteamOS dynamic library cleanliness..."
FAILED_GATE=0
for bin in "${APPDIR}/usr/bin/xstream" "${APPDIR}/usr/lib/"*.so*; do
    [[ -e "$bin" ]] || continue
    while IFS= read -r line; do
        if [[ "$line" == *"not found"* ]]; then
            echo "ERROR: Unresolved library in $bin: $line" >&2
            FAILED_GATE=1
        fi
        if [[ "$line" =~ ^[[:space:]]*([^[:space:]]+)[[:space:]]*=\>[[:space:]]+(/[^[:space:]]+) ]]; then
            lib_name="${BASH_REMATCH[1]}"
            lib_resolved="${BASH_REMATCH[2]}"
            if [[ "$lib_resolved" != "${APPDIR}/usr/lib/"* ]] && ! is_steamos_host_lib "$lib_name"; then
                echo "ERROR: Non-SteamOS host library leaked into $bin: $lib_name -> $lib_resolved" >&2
                FAILED_GATE=1
            fi
        fi
    done < <(LD_LIBRARY_PATH="${APPDIR}/usr/lib" ldd "$bin" 2>/dev/null || true)
done

if [[ "$FAILED_GATE" -ne 0 ]]; then
    echo "FAIL: SteamOS library compatibility check failed!" >&2
    exit 1
fi
echo "PASS: AppImage depends ONLY on guaranteed SteamOS host libraries!"

APPIMAGETOOL="${ROOT_DIR}/dist/appimagetool-x86_64.AppImage"
if [[ ! -x "$APPIMAGETOOL" ]]; then
    echo "==> Downloading official appimagetool-x86_64.AppImage..."
    curl -fsSL -o "$APPIMAGETOOL" \
        "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
    chmod +x "$APPIMAGETOOL"
fi

echo "==> Packing ${OUT_APPIMAGE}..."
rm -f "$OUT_APPIMAGE"
ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$OUT_APPIMAGE"
chmod +x "$OUT_APPIMAGE"

echo "==> Done! Built:"
ls -lh "$OUT_APPIMAGE"
