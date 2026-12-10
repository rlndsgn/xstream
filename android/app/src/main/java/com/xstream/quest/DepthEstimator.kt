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
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Lazy-loaded, zero-overhead-when-OFF monocular AI depth estimator powered by ONNX Runtime Android
 * running ARM64-compatible UINT8 Depth Anything V2 Small (`224x126` exact 16:9, 14x14 ViT patches).
 *
 * Temporal & edge quality pipeline:
 * 1. RGB motion-gated frame lock: skips redundant jitter when the image is standing still.
 * 2. 256-bin 3rd-97th percentile normalization with motion-gated range EMA (zero global pumping).
 * 3. Per-pixel RGB motion-gated temporal filter (rock-steady on static pixels, fast on moving objects).
 * 4. 3x3 luminance-guided cross-bilateral spatial smoothing (clean, non-jagged car/object silhouettes).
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
            val curLuma = FloatArray(pixels)
            val prevLuma = FloatArray(pixels)
            val prevDepth = FloatArray(pixels)
            val smoothDepth = FloatArray(pixels)
            val rawBuf = FloatArray(pixels)
            val hist = IntArray(256)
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

                // Compute per-pixel luminance + RGB motion against previous frame BEFORE inference!
                val gOff = pixels
                val bOff = pixels * 2
                var sumLumaDiff = 0f
                var movedPixels = 0
                for (i in 0 until pixels) {
                    val base = i shl 2
                    val r = (localRgba[base].toInt() and 0xFF) * INV_255
                    val g = (localRgba[base + 1].toInt() and 0xFF) * INV_255
                    val b = (localRgba[base + 2].toInt() and 0xFF) * INV_255
                    val l = 0.299f * r + 0.587f * g + 0.114f * b
                    curLuma[i] = l
                    if (havePrev) {
                        val d = abs(l - prevLuma[i])
                        sumLumaDiff += d
                        if (d > 0.035f) movedPixels++
                    }
                    inputFloatBuf.put(i, (r - MEAN_R) * INV_STD_R)
                    inputFloatBuf.put(gOff + i, (g - MEAN_G) * INV_STD_G)
                    inputFloatBuf.put(bOff + i, (b - MEAN_B) * INV_STD_B)
                }

                val meanDiff = if (havePrev) sumLumaDiff / pixels else 1f
                // If the image is genuinely standing still (<0.5% mean luma change & <30 moved pixels),
                // freeze depth completely: 0% wobble, 0% wasted CPU/NPU power!
                if (havePrev && meanDiff < 0.005f && movedPixels < 30) {
                    continue
                }

                val t0 = System.nanoTime()
                inputFloatBuf.rewind()

                var gotDepth = false
                OnnxTensor.createTensor(env, inputFloatBuf, inputShape).use { tensor ->
                    ortSession.run(Collections.singletonMap(inputName, tensor)).use { results ->
                        val outVal = results[0] as? OnnxTensor
                        if (outVal != null) {
                            val fb = outVal.floatBuffer
                            if (fb.remaining() >= pixels) {
                                fb.get(rawBuf, 0, pixels)
                                gotDepth = true
                            }
                        }
                    }
                }
                if (!gotDepth) continue

                // 1) Robust 3rd..97th percentile normalization via 256-bin histogram (kills glint pumping!)
                var dMin = Float.POSITIVE_INFINITY
                var dMax = Float.NEGATIVE_INFINITY
                for (i in 0 until pixels) {
                    val v = rawBuf[i]
                    if (v.isFinite()) {
                        if (v < dMin) dMin = v
                        if (v > dMax) dMax = v
                    }
                }
                if (!dMin.isFinite() || !dMax.isFinite() || dMax - dMin < 1e-4f) {
                    continue
                }
                hist.fill(0)
                val rawScale = 255f / (dMax - dMin)
                for (i in 0 until pixels) {
                    val v = rawBuf[i]
                    if (v.isFinite()) {
                        val bin = ((v - dMin) * rawScale).toInt().coerceIn(0, 255)
                        hist[bin]++
                    }
                }
                val loTarget = (pixels * 0.03f).toInt()
                val hiTarget = (pixels * 0.97f).toInt()
                var acc = 0
                var loBin = 0
                var hiBin = 255
                for (b in 0..255) {
                    acc += hist[b]
                    if (acc >= loTarget) {
                        loBin = b
                        break
                    }
                }
                acc = 0
                for (b in 0..255) {
                    acc += hist[b]
                    if (acc >= hiTarget) {
                        hiBin = b
                        break
                    }
                }
                val p03 = dMin + (loBin / 255f) * (dMax - dMin)
                val p97 = dMin + (hiBin / 255f) * (dMax - dMin)
                if (p97 - p03 < 1e-4f) continue

                val isSceneCut = meanDiff > 0.16f
                if (!havePrev || isSceneCut) {
                    smoothMin = p03
                    smoothMax = p97
                } else {
                    // Heavy hysteresis on global range so subtle noise never breathes the whole world
                    val rangeAlpha = (0.025f + meanDiff * 1.25f).coerceIn(0.025f, 0.30f)
                    smoothMin += (p03 - smoothMin) * rangeAlpha
                    smoothMax += (p97 - smoothMax) * rangeAlpha
                }
                val invSpan = 1f / max(smoothMax - smoothMin, 1e-4f)

                // 2) Per-pixel RGB motion-gated temporal filter (statue-steady when still, fast on motion!)
                for (i in 0 until pixels) {
                    val norm = ((rawBuf[i] - smoothMin) * invSpan).coerceIn(0f, 1f)
                    val blended = if (!havePrev || isSceneCut) {
                        norm
                    } else {
                        val pxDiff = abs(curLuma[i] - prevLuma[i])
                        // Deadband: tiny compression jitter (<0.015) stays 97% locked; real motion unlocks smoothly
                        val motion = ((pxDiff - 0.014f) * 8.5f).coerceIn(0f, 1f)
                        val alpha = 0.03f + motion * 0.72f
                        prevDepth[i] + (norm - prevDepth[i]) * alpha
                    }
                    prevDepth[i] = blended
                }

                // 3) 1-pass 3x3 cross-bilateral spatial smooth (smooths ViT patch stairs while keeping car edges crisp)
                for (y in 0 until INPUT_H) {
                    val row = y * INPUT_W
                    val yUp = max(0, y - 1) * INPUT_W
                    val yDn = min(INPUT_H - 1, y + 1) * INPUT_W
                    for (x in 0 until INPUT_W) {
                        val i = row + x
                        val xL = max(0, x - 1)
                        val xR = min(INPUT_W - 1, x + 1)
                        val cl = curLuma[i]
                        var dSum = prevDepth[i] * 2.0f
                        var wSum = 2.0f

                        // 4 cardinal neighbors weighted by RGB luminance similarity
                        val n0 = row + xL
                        val n1 = row + xR
                        val n2 = yUp + x
                        val n3 = yDn + x

                        val dl0 = abs(curLuma[n0] - cl)
                        val w0 = if (dl0 < 0.06f) 1.0f else 0.15f
                        dSum += prevDepth[n0] * w0; wSum += w0

                        val dl1 = abs(curLuma[n1] - cl)
                        val w1 = if (dl1 < 0.06f) 1.0f else 0.15f
                        dSum += prevDepth[n1] * w1; wSum += w1

                        val dl2 = abs(curLuma[n2] - cl)
                        val w2 = if (dl2 < 0.06f) 1.0f else 0.15f
                        dSum += prevDepth[n2] * w2; wSum += w2

                        val dl3 = abs(curLuma[n3] - cl)
                        val w3 = if (dl3 < 0.06f) 1.0f else 0.15f
                        dSum += prevDepth[n3] * w3; wSum += w3

                        smoothDepth[i] = dSum / wSum
                    }
                }

                for (i in 0 until pixels) {
                    outBytes[i] = (smoothDepth[i] * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
                    // Slowly track prevLuma so gradual lighting changes don't permanently trigger motion
                    prevLuma[i] = if (!havePrev || isSceneCut) curLuma[i] else prevLuma[i] * 0.5f + curLuma[i] * 0.5f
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
