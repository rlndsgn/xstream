#!/usr/bin/env bash
set -euo pipefail

# Cross-compiles bare-metal xStream for Meta Quest 3 / Horizon OS (Android arm64-v8a)
# and packages a signed sideloadable APK at dist/xStream-quest-arm64.apk.
#
# Requirements:
#   - Rust target: `rustup target add aarch64-linux-android`
#   - Android NDK (ANDROID_NDK_HOME or ANDROID_NDK_LATEST_HOME)
#   - Android SDK (ANDROID_HOME or ANDROID_SDK_ROOT) with Platform 34 & Build-Tools
#   - Java 17+ & Gradle 8.7+ (or gradlew)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

NDK_HOME="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-}}"
if [[ -z "${NDK_HOME}" || ! -d "${NDK_HOME}" ]]; then
  echo "ERROR: ANDROID_NDK_HOME (or ANDROID_NDK_LATEST_HOME) must point to an Android NDK installation." >&2
  exit 1
fi

HOST_TAG=""
case "$(uname -s)" in
  Linux)  HOST_TAG="linux-x86_64" ;;
  Darwin) HOST_TAG="darwin-x86_64" ;;
  *)      echo "Unsupported host OS: $(uname -s)" >&2; exit 1 ;;
esac

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/${HOST_TAG}"
if [[ ! -d "${TOOLCHAIN}" ]]; then
  echo "ERROR: Android NDK LLVM toolchain not found at ${TOOLCHAIN}" >&2
  exit 1
fi

API_LEVEL=29
OPUS_PREFIX="${XB_ANDROID_OPUS_PREFIX:-/tmp/xb-android-opus-arm64}"

if [[ ! -f "${OPUS_PREFIX}/lib/libopus.a" ]]; then
  echo "==> Building static libopus 1.5.2 for Android arm64-v8a..."
  WORK_TMP="/tmp/xb-android-opus-src"
  rm -rf "${WORK_TMP}"
  mkdir -p "${WORK_TMP}" "${OPUS_PREFIX}"
  curl -fsSL https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz -o "${WORK_TMP}/opus.tar.gz"
  tar -xzf "${WORK_TMP}/opus.tar.gz" -C "${WORK_TMP}"
  cmake -S "${WORK_TMP}/opus-1.5.2" -B "${WORK_TMP}/build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_HOME}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM="android-${API_LEVEL}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF \
    -DOPUS_BUILD_TESTING=OFF \
    -DOPUS_BUILD_SHARED_LIBRARY=OFF \
    -DCMAKE_INSTALL_PREFIX="${OPUS_PREFIX}"
  cmake --build "${WORK_TMP}/build"
  cmake --install "${WORK_TMP}/build"
fi

echo "==> Cross-compiling bare-metal libxstream.so (aarch64-linux-android, API ${API_LEVEL})..."
export XB_ANDROID_OPUS_LIB_DIR="${OPUS_PREFIX}/lib"
export XB_ANDROID_GLSLC="${NDK_HOME}/shader-tools/${HOST_TAG}/glslc"
export CC_aarch64_linux_android="${TOOLCHAIN}/bin/aarch64-linux-android${API_LEVEL}-clang"
export CXX_aarch64_linux_android="${TOOLCHAIN}/bin/aarch64-linux-android${API_LEVEL}-clang++"
export AR_aarch64_linux_android="${TOOLCHAIN}/bin/llvm-ar"
export RANLIB_aarch64_linux_android="${TOOLCHAIN}/bin/llvm-ranlib"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${TOOLCHAIN}/bin/aarch64-linux-android${API_LEVEL}-clang"

cargo rustc \
  --release \
  --target aarch64-linux-android \
  --lib \
  --crate-type cdylib

SO_SRC="${ROOT_DIR}/target/aarch64-linux-android/release/libxstream.so"
JNILIBS_DIR="${ROOT_DIR}/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "${JNILIBS_DIR}"
cp -f "${SO_SRC}" "${JNILIBS_DIR}/libxstream.so"

echo "==> Verifying libxstream.so dynamic dependencies (zero FFmpeg, zero SDL2):"
"${TOOLCHAIN}/bin/llvm-readelf" -d "${JNILIBS_DIR}/libxstream.so" | grep NEEDED || true

echo "==> Verifying all 15 JNI entrypoints are dynamically exported in libxstream.so:"
for sym in \
  JNI_OnLoad \
  Java_com_xstream_quest_XStreamActivity_nativeInit \
  Java_com_xstream_quest_XStreamActivity_nativeSetSurface \
  Java_com_xstream_quest_XStreamActivity_nativeOnLifecycle \
  Java_com_xstream_quest_XStreamActivity_nativeOnDestroy \
  Java_com_xstream_quest_XStreamActivity_nativeOnKeyEvent \
  Java_com_xstream_quest_XStreamActivity_nativeOnGamepadAxes \
  Java_com_xstream_quest_XStreamActivity_nativeOnPointerEvent \
  Java_com_xstream_quest_XStreamActivity_nativeOnTextInput \
  Java_com_xstream_quest_XStreamXrActivity_nativeEnterXrMode \
  Java_com_xstream_quest_XStreamXrActivity_nativeExitXrMode \
  Java_com_xstream_quest_XStreamXrActivity_nativeOnXrLifecycle \
  Java_com_xstream_quest_XStreamXrActivity_nativeOnXrKeyEvent \
  Java_com_xstream_quest_XStreamXrActivity_nativeOnXrGamepadAxes \
  Java_com_xstream_quest_XStreamXrActivity_nativeSubmitDepthMap; do
  if ! "${TOOLCHAIN}/bin/llvm-nm" -D --defined-only "${JNILIBS_DIR}/libxstream.so" | grep -q " ${sym}$"; then
    echo "ERROR: Missing dynamic JNI export in libxstream.so: ${sym}" >&2
    exit 1
  fi
done
echo "    All 15 JNI exports verified OK!"

# Bundle ARM64-compatible quantized UINT8 Depth Anything V2 Small (Apache 2.0, ~27 MB) for lazy AI Stereo 3D
DEPTH_CACHE_DIR="${XB_ANDROID_DEPTH_CACHE:-/tmp/xb-android-depth-model}"
DEPTH_MODEL_FILE="${DEPTH_CACHE_DIR}/depth_anything_v2_small_uint8.onnx"
DEPTH_MODEL_URL="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_uint8.onnx"
mkdir -p "${DEPTH_CACHE_DIR}" "${ROOT_DIR}/android/app/src/main/assets"
rm -f "${ROOT_DIR}/android/app/src/main/assets/depth_anything_v2_small_int8.onnx"
if [[ ! -f "${DEPTH_MODEL_FILE}" ]] || [[ "$(wc -c < "${DEPTH_MODEL_FILE}")" -lt 10000000 ]]; then
  echo "==> Downloading Depth Anything V2 Small UINT8 (~27 MB, Apache 2.0, ARM64-compatible)..."
  curl -fsSL --retry 3 --retry-delay 3 "${DEPTH_MODEL_URL}" -o "${DEPTH_MODEL_FILE}.tmp"
  mv -f "${DEPTH_MODEL_FILE}.tmp" "${DEPTH_MODEL_FILE}"
fi
cp -f "${DEPTH_MODEL_FILE}" "${ROOT_DIR}/android/app/src/main/assets/depth_anything_v2_small_uint8.onnx"
echo "    Bundled AI depth model: $(du -h "${ROOT_DIR}/android/app/src/main/assets/depth_anything_v2_small_uint8.onnx" | awk '{print $1}')"

# Ensure a persistent signing keystore exists so updates install in-place without wiping login tokens!
KEYSTORE_PATH="${XB_ANDROID_KEYSTORE:-${HOME}/.config/xstream/quest-sideload.keystore}"
mkdir -p "$(dirname "${KEYSTORE_PATH}")"
if [[ ! -f "${KEYSTORE_PATH}" ]]; then
  echo "==> Generating sideload signing keystore at ${KEYSTORE_PATH}..."
  keytool -genkeypair -v \
    -keystore "${KEYSTORE_PATH}" \
    -storepass "${XB_ANDROID_STORE_PASS:-xstreamquest}" \
    -keypass "${XB_ANDROID_KEY_PASS:-xstreamquest}" \
    -alias "${XB_ANDROID_KEY_ALIAS:-xstream}" \
    -keyalg RSA \
    -keysize 2048 \
    -validity 10000 \
    -dname "CN=xStream, OU=Quest, O=xStream, L=Internet, S=VR, C=US"
else
  echo "==> Reusing persistent sideload signing keystore at ${KEYSTORE_PATH} (in-place upgrades preserve login!)"
fi
export XB_ANDROID_KEYSTORE="${KEYSTORE_PATH}"

echo "==> Assembling signed Meta Quest 3 APK via Gradle..."
cd "${ROOT_DIR}/android"
if [[ -x "./gradlew" ]]; then
  ./gradlew assembleRelease --no-daemon
else
  gradle assembleRelease --no-daemon
fi

mkdir -p "${ROOT_DIR}/dist"
APK_SRC="${ROOT_DIR}/android/app/build/outputs/apk/release/app-release.apk"
APK_DST="${ROOT_DIR}/dist/xStream-quest-arm64.apk"
cp -f "${APK_SRC}" "${APK_DST}"

echo "==> Meta Quest 3 APK ready: ${APK_DST} ($(du -h "${APK_DST}" | cut -f1))"
