plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.xstream.quest"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.xstream.quest"
        minSdk = 29
        targetSdk = 34
        versionCode = System.getenv("XB_ANDROID_VERSION_CODE")?.toIntOrNull()?.coerceAtLeast(110) ?: 110
        versionName = "1.1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        create("sideload") {
            val ksPath = System.getenv("XB_ANDROID_KEYSTORE")
            if (!ksPath.isNullOrEmpty() && file(ksPath).exists()) {
                storeFile = file(ksPath)
                storePassword = System.getenv("XB_ANDROID_STORE_PASS") ?: "xstreamquest"
                keyAlias = System.getenv("XB_ANDROID_KEY_ALIAS") ?: "xstream"
                keyPassword = System.getenv("XB_ANDROID_KEY_PASS") ?: "xstreamquest"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            isShrinkResources = false
            val ksPath = System.getenv("XB_ANDROID_KEYSTORE")
            signingConfig = if (!ksPath.isNullOrEmpty() && file(ksPath).exists()) {
                signingConfigs.getByName("sideload")
            } else {
                signingConfigs.getByName("debug")
            }
        }
        debug {
            isDebuggable = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    androidResources {
        noCompress += listOf("onnx")
    }
}

dependencies {
    // Khronos OpenXR Loader for native Quest 3 stereoscopic XR mode (dlopen'd lazily in XR mode)
    implementation("org.khronos.openxr:openxr_loader_for_android:1.1.47")
    // ONNX Runtime Android (XNNPACK + ARM64 CPU) — avoids QNN HTP/GPU collision with Quest 3 Passthrough
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")
}
