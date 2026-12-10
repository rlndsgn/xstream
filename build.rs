use std::env;

fn main() {
    println!("cargo:rerun-if-changed=csrc/video_decode.h");
    println!("cargo:rerun-if-changed=csrc/video_decode.c");
    println!("cargo:rerun-if-changed=csrc/video_decode_macos.m");
    println!("cargo:rerun-if-changed=csrc/video_decode_android.c");
    println!("cargo:rerun-if-changed=csrc/audio_pipewire.h");
    println!("cargo:rerun-if-changed=csrc/audio_pipewire.c");
    println!("cargo:rerun-if-changed=csrc/audio_coreaudio.h");
    println!("cargo:rerun-if-changed=csrc/audio_coreaudio.c");
    println!("cargo:rerun-if-changed=csrc/audio_aaudio.h");
    println!("cargo:rerun-if-changed=csrc/audio_aaudio.c");
    println!("cargo:rerun-if-changed=csrc/android_jni.h");
    println!("cargo:rerun-if-changed=csrc/android_jni.c");
    println!("cargo:rerun-if-changed=csrc/android_adpf.h");
    println!("cargo:rerun-if-changed=csrc/android_adpf.c");
    println!("cargo:rerun-if-changed=shaders/stereo_mesh.vert");
    println!("cargo:rerun-if-changed=shaders/stereo_mesh.frag");
    println!("cargo:rerun-if-changed=shaders/downscale_aa.frag");
    println!("cargo:rerun-if-changed=csrc/macos_native.h");
    println!("cargo:rerun-if-changed=csrc/macos_native.m");
    println!("cargo:rerun-if-changed=csrc/macos_gamepad.h");
    println!("cargo:rerun-if-changed=csrc/macos_gamepad.m");
    println!("cargo:rerun-if-changed=csrc/macos_window.h");
    println!("cargo:rerun-if-changed=csrc/macos_window.m");
    println!("cargo:rerun-if-changed=csrc/metal_presenter_macos.h");
    println!("cargo:rerun-if-changed=csrc/metal_presenter_macos.m");

    println!("cargo:rustc-check-cfg=cfg(xb_has_vaapi)");
    println!("cargo:rustc-check-cfg=cfg(xb_has_pipewire)");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if target_os == "macos" {
        // Pure Apple Silicon / macOS native stack: ZERO FFmpeg & ZERO SDL2 dependencies!
        // Uses direct AppKit (NSWindow + CAMetalLayer), VideoToolbox (VTDecompressionSession),
        // direct Metal zero-copy (CVMetalTextureCache -> CAMetalLayer), direct CoreAudio
        // (AudioUnit HALOutput), GameController + 4-channel CoreHaptics, and Foundation/IOKit.
        let mut mac_objc = cc::Build::new();
        mac_objc
            .file("csrc/macos_native.m")
            .file("csrc/macos_gamepad.m")
            .file("csrc/macos_window.m")
            .file("csrc/video_decode_macos.m")
            .file("csrc/metal_presenter_macos.m")
            .include("csrc")
            .flag("-fobjc-arc")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .flag_if_supported("-Wno-unused-parameter");
        mac_objc.compile("xstream_macos_native");

        let mut mac_audio = cc::Build::new();
        mac_audio
            .file("csrc/audio_coreaudio.c")
            .include("csrc")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .flag_if_supported("-Wno-unused-parameter");
        mac_audio.compile("xstream_coreaudio");

        pkg_config::Config::new()
            .probe("opus")
            .expect("Failed to find `opus` via pkg-config. Install libopus development libraries.");

        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=IOKit");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=QuartzCore");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=VideoToolbox");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=AudioToolbox");
        println!("cargo:rustc-link-lib=framework=CoreAudio");
        println!("cargo:rustc-link-lib=framework=GameController");
        println!("cargo:rustc-link-lib=framework=CoreHaptics");
        return;
    }

    if target_os == "android" {
        // Pure Meta Quest / Android NDK native stack: ZERO FFmpeg & ZERO SDL2 dependencies!
        // Uses direct AMediaCodec (KEY_LOW_LATENCY=1 -> AImageReader -> AHardwareBuffer),
        // direct Vulkan zero-copy (VK_ANDROID_external_memory_android_hardware_buffer),
        // direct AAudio low-latency RT callback, and thin JNI bridge to XStreamActivity.kt.
        let mut android_cc = cc::Build::new();
        android_cc
            .file("csrc/video_decode_android.c")
            .file("csrc/audio_aaudio.c")
            .file("csrc/android_jni.c")
            .file("csrc/android_adpf.c")
            .include("csrc")
            .flag_if_supported("-Wall")
            .flag_if_supported("-Wextra")
            .flag_if_supported("-Wno-unused-parameter");
        android_cc.compile("xstream_android_native");

        println!("cargo:rerun-if-env-changed=XB_ANDROID_OPUS_LIB_DIR");
        println!("cargo:rerun-if-env-changed=XB_ANDROID_GLSLC");
        if let Ok(opus_dir) = env::var("XB_ANDROID_OPUS_LIB_DIR") {
            println!("cargo:rustc-link-search=native={opus_dir}");
        }
        // Compile Quest XR Vulkan shaders -> $OUT_DIR/*.spv via Android NDK glslc
        let out_dir = env::var("OUT_DIR").expect("OUT_DIR set by Cargo");
        let glslc = env::var("XB_ANDROID_GLSLC")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let ndk = env::var("ANDROID_NDK_HOME")
                    .or_else(|_| env::var("ANDROID_NDK_LATEST_HOME"))
                    .ok()?;
                let host = if cfg!(target_os = "macos") {
                    "darwin-x86_64"
                } else {
                    "linux-x86_64"
                };
                let p = format!("{ndk}/shader-tools/{host}/glslc");
                std::path::Path::new(&p).exists().then_some(p)
            })
            .unwrap_or_else(|| "glslc".to_string());
        for (stage, src, dst_name) in [
            ("vertex", "shaders/stereo_mesh.vert", "stereo_mesh.vert.spv"),
            ("fragment", "shaders/stereo_mesh.frag", "stereo_mesh.frag.spv"),
            ("fragment", "shaders/downscale_aa.frag", "downscale_aa.frag.spv"),
        ] {
            let spv_out = format!("{out_dir}/{dst_name}");
            let status = std::process::Command::new(&glslc)
                .args([
                    &format!("-fshader-stage={stage}"),
                    "--target-env=vulkan1.1",
                    "-O",
                    src,
                    "-o",
                    &spv_out,
                ])
                .status()
                .unwrap_or_else(|e| panic!("Failed to run glslc ({glslc}): {e}"));
            assert!(
                status.success(),
                "glslc failed compiling {src} (exit={status})"
            );
        }
        println!("cargo:rustc-link-lib=static=opus");
        println!("cargo:rustc-link-lib=android");
        println!("cargo:rustc-link-lib=log");
        println!("cargo:rustc-link-lib=aaudio");
        println!("cargo:rustc-link-lib=mediandk");
        println!("cargo:rustc-link-lib=vulkan");
        println!("cargo:rustc-link-lib=m");
        return;
    }

    // Linux / SteamOS (and other non-macOS targets): FFmpeg VA-API zero-copy + PipeWire RT
    // Probe include paths first (without emitting link flags yet) so our C static library
    // `xstream_video_decode` is placed BEFORE `libavcodec`/`libavutil` on the GNU ld
    // command line — required when linking static `libavcodec.a` + `libavutil.a` on Linux!
    let avcodec_inc = pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("libavcodec")
        .expect("Failed to find FFmpeg `libavcodec` via pkg-config. Install ffmpeg development libraries.");
    let avutil_inc = pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("libavutil")
        .expect("Failed to find FFmpeg `libavutil` via pkg-config. Install ffmpeg development libraries.");

    let mut video_cc = cc::Build::new();
    video_cc
        .file("csrc/video_decode.c")
        .include("csrc")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Wno-unused-parameter");

    for inc in avcodec_inc
        .include_paths
        .iter()
        .chain(avutil_inc.include_paths.iter())
    {
        video_cc.include(inc);
    }

    let mut has_linux_vaapi = false;
    let mut has_linux_pipewire = false;

    if target_os == "linux" {
        if let (Ok(va), Ok(va_drm)) = (
            pkg_config::Config::new().cargo_metadata(false).probe("libva"),
            pkg_config::Config::new()
                .cargo_metadata(false)
                .probe("libva-drm"),
        ) {
            has_linux_vaapi = true;
            println!("cargo:rustc-cfg=xb_has_vaapi");
            video_cc.define("XB_HAS_VAAPI", Some("1"));
            for inc in va.include_paths.iter().chain(va_drm.include_paths.iter()) {
                video_cc.include(inc);
            }
        } else {
            println!(
                "cargo:warning=libva/libva-drm not found via pkg-config; Linux VA-API zero-copy decode disabled at compile time."
            );
        }

        if let Ok(pw) = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe("libpipewire-0.3")
        {
            has_linux_pipewire = true;
            println!("cargo:rustc-cfg=xb_has_pipewire");
            let mut pw_cc = cc::Build::new();
            pw_cc
                .file("csrc/audio_pipewire.c")
                .include("csrc")
                .flag_if_supported("-Wall")
                .flag_if_supported("-Wextra")
                .flag_if_supported("-Wno-unused-parameter");
            for inc in &pw.include_paths {
                pw_cc.include(inc);
            }
            pw_cc.compile("xstream_pipewire");
        } else {
            println!(
                "cargo:warning=libpipewire-0.3 not found via pkg-config; Linux audio will use SDL2 backend."
            );
        }
    }

    // Compile our C video shim BEFORE emitting downstream library link flags
    video_cc.compile("xstream_video_decode");

    // Emit library link flags in strict dependency order:
    // xstream_video_decode -> libavcodec -> libavutil -> (libva, libva-drm, libdrm, m)
    pkg_config::Config::new()
        .probe("libavcodec")
        .expect("Failed to emit link flags for libavcodec");
    pkg_config::Config::new()
        .probe("libavutil")
        .expect("Failed to emit link flags for libavutil");
    pkg_config::Config::new()
        .probe("opus")
        .expect("Failed to find `opus` via pkg-config. Install libopus development libraries.");

    if target_os == "linux" {
        if has_linux_vaapi {
            let _ = pkg_config::Config::new().probe("libva");
            let _ = pkg_config::Config::new().probe("libva-drm");
            let _ = pkg_config::Config::new().probe("libdrm");
        }
        if has_linux_pipewire {
            let _ = pkg_config::Config::new().probe("libpipewire-0.3");
        }
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}
