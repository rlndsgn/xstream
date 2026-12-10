package com.xstream.quest

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.os.Process
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections
import java.util.EnumSet
import kotlin.math.max
import kotlin.math.min

/**
 * Lazy-loaded, zero-overhead-when-OFF monocular AI depth estimator powered by ONNX Runtime Android
 * running ARM64-compatible UINT8 Depth Anything V2 Small (`224x126` exact 16:9, 14x14 ViT patches).
 *
 * - Uses 0 MB RAM and 0% CPU/NPU until the user turns AI Stereo 3D ON in the Quick Menu.
 * - Verifies NNAPI with a live warmup inference and cleanly falls back to 4-thread ARM64 CPU/XNNPACK
 *   if NNAPI rejects any dynamic ViT op (never silently exits!).
 * - Drops stale incoming frames automatically so the 60 fps video path never stalls.
 */
object DepthEstimator {
    private const val TAG = "xstream-ai3d"
    private const val MODEL_ASSET_NAME = "depth_anything_v2_small_uint8.onnx"
    private const val INPUT_W = 224
    private const val INPUT_H = 126

    // ImageNet normalization constants expected by Depth Anything V2 (DINOv2 backbone)
    private const val INV_255 = 1f / 255f
    private const val MEAN_R = 0.485f
    private const val MEAN_G = 0.456f
    private const val MEAN_B = 0.406f
    private const val INV_STD_R = 1f / 0.229f
    private const val INV_STD_G = 1f / 0.224f
    private const val INV_STD_B = 1f / 0.225f

    private val lock = Object()
    @Volatile
    private var enabled = false
    private var worker: Thread? = null
    private var pendingRgba: ByteArray? = null
    private var pendingW: Int = 0
    private var pendingH: Int = 0
    private var hasNewFrame = false

    private var resultSink: ((ByteArray, Int, Int, Int, Int) -> Unit)? = null

    fun setResultSink(sink: (ByteArray, Int, Int, Int, Int) -> Unit) {
        synchronized(lock) {
            resultSink = sink
        }
    }

    fun setEnabled(context: Context, enable: Boolean) {
        val appCtx = context.applicationContext
        synchronized(lock) {
            if (enable) {
                enabled = true
                if (worker == null || !worker!!.isAlive) {
                    hasNewFrame = false
                    val t = Thread({ runWorker(appCtx) }, "xstream-ai-depth")
                    worker = t
                    t.start()
                }
            } else {
                enabled = false
                hasNewFrame = false
                pendingRgba = null
                lock.notifyAll()
            }
        }
    }

    fun submitRgbaFrame(rgba: ByteArray, w: Int, h: Int) {
        if (!enabled) return
        synchronized(lock) {
            if (!enabled) return
            if (pendingRgba == null || pendingRgba!!.size != rgba.size) {
                pendingRgba = ByteArray(rgba.size)
            }
            System.arraycopy(rgba, 0, pendingRgba!!, 0, rgba.size)
            pendingW = w
            pendingH = h
            hasNewFrame = true
            lock.notifyAll()
        }
    }

    private fun extractModelIfNeeded(context: Context): File? {
        val dst = File(context.filesDir, MODEL_ASSET_NAME)
        if (dst.exists() && dst.length() > 10_000_000L) {
            return dst
        }
        return try {
            val tmp = File(context.filesDir, "$MODEL_ASSET_NAME.tmp")
            context.assets.open(MODEL_ASSET_NAME).use { input ->
                tmp.outputStream().use { output ->
                    input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            if (tmp.length() > 10_000_000L) {
                if (dst.exists()) dst.delete()
                tmp.renameTo(dst)
                dst
            } else {
                tmp.delete()
                Log.e(TAG, "Bundled depth model is missing or truncated")
                null
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to extract bundled depth model from APK assets", t)
            null
        }
    }

    private fun reportError() {
        val sink = synchronized(lock) { resultSink }
        sink?.invoke(ByteArray(1), 1, 1, 0, -1)
    }

    private fun testWarmup(
        env: OrtEnvironment,
        session: OrtSession,
        inputName: String,
        inputFloatBuf: FloatBuffer,
        inputShape: LongArray,
    ) {
        inputFloatBuf.rewind()
        OnnxTensor.createTensor(env, inputFloatBuf, inputShape).use { tensor ->
            session.run(Collections.singletonMap(inputName, tensor)).use { results ->
                val outVal = results[0] as? OnnxTensor
                    ?: throw IllegalStateException("Depth model did not return OnnxTensor")
                if (outVal.floatBuffer.remaining() < INPUT_W * INPUT_H) {
                    throw IllegalStateException("Unexpected depth output element count")
                }
            }
        }
    }

    private fun runWorker(context: Context) {
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_MORE_FAVORABLE)
        } catch (_: Throwable) {
        }

        val modelFile = extractModelIfNeeded(context)
        if (modelFile == null) {
            Log.e(TAG, "AI Stereo 3D unavailable: depth model asset missing")
            reportError()
            synchronized(lock) { enabled = false; worker = null }
            return
        }

        val pixels = INPUT_W * INPUT_H
        val inputByteBuf = ByteBuffer.allocateDirect(3 * pixels * 4).order(ByteOrder.nativeOrder())
        val inputFloatBuf: FloatBuffer = inputByteBuf.asFloatBuffer()
        val inputShape = longArrayOf(1L, 3L, INPUT_H.toLong(), INPUT_W.toLong())

        var env: OrtEnvironment? = null
        var session: OrtSession? = null
        var epCode = 1 // 1 = CPU/XNNPACK, 2 = NNAPI

        try {
            env = OrtEnvironment.getEnvironment()
            // Try NNAPI FP16 + live warmup first; if NNAPI fails either at session creation
            // OR on dynamic ViT execution, cleanly fall back to 4-thread ARM64 CPU/XNNPACK!
            var nnapiSession: OrtSession? = null
            try {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(4)
                    setInterOpNumThreads(1)
                    addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                }
                val candidate = env.createSession(modelFile.absolutePath, opts)
                val candInput = candidate.inputNames.firstOrNull() ?: "pixel_values"
                testWarmup(env, candidate, candInput, inputFloatBuf, inputShape)
                nnapiSession = candidate
                epCode = 2
                Log.i(TAG, "Depth Anything V2 Small UINT8 verified with NNAPI EP")
            } catch (nnapiErr: Throwable) {
                Log.w(TAG, "NNAPI EP failed (${nnapiErr.message}); falling back to ARM64 CPU")
                try { nnapiSession?.close() } catch (_: Throwable) {}
                nnapiSession = null
            }

            session = nnapiSession ?: run {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(4)
                    setInterOpNumThreads(1)
                }
                val cpuSess = env.createSession(modelFile.absolutePath, opts)
                val cpuInput = cpuSess.inputNames.firstOrNull() ?: "pixel_values"
                testWarmup(env, cpuSess, cpuInput, inputFloatBuf, inputShape)
                epCode = 1
                Log.i(TAG, "Depth Anything V2 Small UINT8 verified with ARM64 CPU/XNNPACK EP")
                cpuSess
            }

            val ortSession = session ?: return
            val inputName = ortSession.inputNames.firstOrNull() ?: "pixel_values"

            val localRgba = ByteArray(pixels * 4)
            val prevDepth = FloatArray(pixels)
            val outBytes = ByteArray(pixels)
            var havePrev = false
            var smoothMin = 0f
            var smoothMax = 1f

            while (true) {
                var frameW = 0
                var frameH = 0
                var stopNow = false
                var gotFrame = false
                synchronized(lock) {
                    while (enabled && !hasNewFrame) {
                        try {
                            lock.wait(100)
                        } catch (_: InterruptedException) {
                            break
                        }
                    }
                    if (!enabled) {
                        stopNow = true
                    } else {
                        val src = pendingRgba
                        if (src == null || src.size < pixels * 4) {
                            hasNewFrame = false
                        } else {
                            System.arraycopy(src, 0, localRgba, 0, pixels * 4)
                            frameW = pendingW
                            frameH = pendingH
                            hasNewFrame = false
                            gotFrame = true
                        }
                    }
                }
                if (stopNow) break
                if (!gotFrame) continue

                if (frameW != INPUT_W || frameH != INPUT_H) {
                    continue
                }

                val t0 = System.nanoTime()

                // Convert RGBA8888 -> NCHW FP32 normalized in-place (zero allocations)
                val gOff = pixels
                val bOff = pixels * 2
                for (i in 0 until pixels) {
                    val base = i shl 2
                    val r = (localRgba[base].toInt() and 0xFF) * INV_255
                    val g = (localRgba[base + 1].toInt() and 0xFF) * INV_255
                    val b = (localRgba[base + 2].toInt() and 0xFF) * INV_255
                    inputFloatBuf.put(i, (r - MEAN_R) * INV_STD_R)
                    inputFloatBuf.put(gOff + i, (g - MEAN_G) * INV_STD_G)
                    inputFloatBuf.put(bOff + i, (b - MEAN_B) * INV_STD_B)
                }
                inputFloatBuf.rewind()

                var rawDepth: FloatArray? = null
                OnnxTensor.createTensor(env, inputFloatBuf, inputShape).use { tensor ->
                    ortSession.run(Collections.singletonMap(inputName, tensor)).use { results ->
                        val outVal = results[0] as? OnnxTensor
                        if (outVal != null) {
                            val fb = outVal.floatBuffer
                            val count = fb.remaining()
                            if (count >= pixels) {
                                val arr = FloatArray(pixels)
                                fb.get(arr, 0, pixels)
                                rawDepth = arr
                            }
                        }
                    }
                }

                val depth = rawDepth ?: continue

                // Robust min/max with temporal EMA so sudden flashes or scene cuts don't pop wildly
                var dMin = Float.POSITIVE_INFINITY
                var dMax = Float.NEGATIVE_INFINITY
                for (i in 0 until pixels) {
                    val v = depth[i]
                    if (v.isFinite()) {
                        if (v < dMin) dMin = v
                        if (v > dMax) dMax = v
                    }
                }
                if (!dMin.isFinite() || !dMax.isFinite() || dMax - dMin < 1e-4f) {
                    continue
                }
                if (!havePrev) {
                    smoothMin = dMin
                    smoothMax = dMax
                } else {
                    smoothMin = smoothMin * 0.72f + dMin * 0.28f
                    smoothMax = smoothMax * 0.72f + dMax * 0.28f
                }
                val invSpan = 1f / max(smoothMax - smoothMin, 1e-4f)

                // Normalize to [0..1] (near = 1.0, far = 0.0) with adaptive temporal anti-flicker EMA
                for (i in 0 until pixels) {
                    val norm = ((depth[i] - smoothMin) * invSpan).coerceIn(0f, 1f)
                    val blended = if (!havePrev) {
                        norm
                    } else {
                        val delta = kotlin.math.abs(norm - prevDepth[i])
                        val alpha = min(1f, 0.38f + delta * 1.6f)
                        prevDepth[i] + (norm - prevDepth[i]) * alpha
                    }
                    prevDepth[i] = blended
                    outBytes[i] = (blended * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
                }
                havePrev = true

                val inferUs = ((System.nanoTime() - t0) / 1_000L).toInt().coerceAtLeast(1)
                val sink = synchronized(lock) { resultSink }
                sink?.invoke(outBytes, INPUT_W, INPUT_H, inferUs, epCode)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "DepthEstimator worker failed", t)
            reportError()
        } finally {
            try { session?.close() } catch (_: Throwable) {}
            try { env?.close() } catch (_: Throwable) {}
            synchronized(lock) {
                worker = null
                hasNewFrame = false
                pendingRgba = null
            }
            Log.i(TAG, "DepthEstimator unloaded (0 MB RAM)")
        }
    }
}
