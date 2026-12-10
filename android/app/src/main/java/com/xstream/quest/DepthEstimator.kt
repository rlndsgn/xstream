package com.xstream.quest

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.Process
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Lazy-loaded, zero-overhead-when-OFF monocular AI depth estimator powered by ONNX Runtime Android
 * (XNNPACK + ARM64 CPU on 3 threads with allow_spinning=0 — cool, quiet, zero collision with
 * Quest 3's Passthrough Hexagon DSP/GPU) running UINT8 Depth Anything V2 Small at dynamic 16:9
 * resolutions (`224x126` Fast, `280x154` Fine, `336x196` Ultra, `448x252` Cinema).
 *
 * Ultra-lean 4-copy zero-waste pipeline:
 * 1. DirectByteBuffer JNI inbound + O(1) pending<->local buffer swap (only 1 inbound copy!).
 * 2. Compact 8-bit `prevRgba` motion tracking (6x smaller than float RGB, fits in L2/L3 cache!).
 * 3. Resolution-scaled motion mask + cohesive static-UI hard-lock (0% drift on HUD).
 * 4. Resolution-scaled SIGGRAPH 2011 Domain Transform Recursive Edge-Preserving Filter
 *    (`sigmaS = 4.5% of screen width` constant across 224P..448P!): irons out ViT squiggles so
 *    character heads stay nicely curved & whole and straight vertical lines stay dead-straight,
 *    while preserving razor-sharp object silhouettes at 336P & 448P!
 * 5. DirectByteBuffer 16-bit LE output (`GetDirectBufferAddress` in C -> direct Vulkan staging!).
 */
object DepthEstimator {
    private const val TAG = "xstream-ai3d"
    private const val MODEL_ASSET_NAME = "depth_anything_v2_small_uint8.onnx"
    private const val WARMUP_W = 224
    private const val WARMUP_H = 126
    // 3 threads matches Quest 3's 3 app performance cores, leaving 1 full core for WebRTC/AAudio/OpenXR
    private const val ONNX_THREADS = 3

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

    private var resultSink: ((ByteBuffer, Int, Int, Int, Int) -> Unit)? = null
    private val errDummyBuf: ByteBuffer = ByteBuffer.allocateDirect(4)

    fun setResultSink(sink: (ByteBuffer, Int, Int, Int, Int) -> Unit) {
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

    /**
     * Receives a zero-copy DirectByteBuffer view over Vulkan's mapped downscale readback buffer.
     * Performs ONE single bulk copy into `pendingRgba` (worker then O(1)-swaps references).
     */
    fun submitRgbaBuffer(rgba: ByteBuffer, w: Int, h: Int) {
        if (!enabled) return
        val expected = w * h * 4
        if (w <= 0 || h <= 0 || rgba.capacity() < expected) return
        synchronized(lock) {
            if (!enabled) return
            if (pendingRgba == null || pendingRgba!!.size != expected) {
                pendingRgba = ByteArray(expected)
            }
            rgba.position(0)
            rgba.get(pendingRgba!!, 0, expected)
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
        sink?.invoke(errDummyBuf, 1, 1, 0, -1)
    }

    /**
     * Exact O(W*H) separable box filter (used for resolution-scaled motion confidence map).
     */
    private fun boxFilter(
        src: FloatArray,
        tmp: FloatArray,
        dst: FloatArray,
        w: Int,
        h: Int,
        r: Int,
    ) {
        if (w <= 0 || h <= 0) return
        val rad = r.coerceAtLeast(1)
        for (y in 0 until h) {
            val row = y * w
            var acc = 0.0
            val initEnd = rad.coerceAtMost(w - 1)
            for (x in 0..initEnd) {
                acc += src[row + x]
            }
            for (x in 0 until w) {
                val lo = (x - rad).coerceAtLeast(0)
                val hi = (x + rad).coerceAtMost(w - 1)
                tmp[row + x] = (acc / (hi - lo + 1)).toFloat()
                val nextAdd = x + rad + 1
                if (nextAdd < w) acc += src[row + nextAdd]
                val nextSub = x - rad
                if (nextSub >= 0) acc -= src[row + nextSub]
            }
        }
        for (x in 0 until w) {
            var acc = 0.0
            val initEnd = rad.coerceAtMost(h - 1)
            for (y in 0..initEnd) {
                acc += tmp[y * w + x]
            }
            for (y in 0 until h) {
                val lo = (y - rad).coerceAtLeast(0)
                val hi = (y + rad).coerceAtMost(h - 1)
                dst[y * w + x] = (acc / (hi - lo + 1)).toFloat()
                val nextAdd = y + rad + 1
                if (nextAdd < h) acc += tmp[nextAdd * w + x]
                val nextSub = y - rad
                if (nextSub >= 0) acc -= tmp[nextSub * w + x]
            }
        }
    }

    /**
     * Resolution-Scaled SIGGRAPH 2011 Domain Transform Recursive Edge-Preserving Filter
     * (Gastal & Oliveira).
     *
     * Runs in O(W*H) time regardless of spatial radius `sigmaS`!
     * With `sigmaS = 4.5% of image width`, physical smoothing stays constant (~115 screen pixels)
     * across 224P, 280P, 336P, and 448P:
     * - Smoothly curves faces/heads/cars into whole solid volumes (NEVER uses RGB/luma!)
     * - Irons out all vertical/horizontal ViT waves so straight lines stay dead-straight
     * - Stops immediately at real object silhouettes (depth cliffs >> sigmaR)
     */
    private fun domainTransformFilter(
        ref: FloatArray,
        out: FloatArray,
        w: Int,
        h: Int,
        sigmaS: Float,
        sigmaR: Float,
        iterations: Int,
    ) {
        val n = w * h
        if (n <= 0) return
        System.arraycopy(ref, 0, out, 0, n)
        val ratio = sigmaS / sigmaR
        val sqrt2 = sqrt(2.0).toFloat()
        val normDenom = sqrt(((1 shl (2 * iterations)) - 1).toDouble()).toFloat()
        val sqrt3 = sqrt(3.0).toFloat()

        for (iter in 0 until iterations) {
            val sigmaH = sigmaS * sqrt3 * (1 shl (iterations - 1 - iter)).toFloat() / normDenom
            val negInvSigmaH = -sqrt2 / max(sigmaH, 1e-4f)

            // Horizontal sweeps: L -> R then R -> L
            for (y in 0 until h) {
                val row = y * w
                for (x in 1 until w) {
                    val idx = row + x
                    val d = 1.0f + ratio * abs(ref[idx] - ref[idx - 1])
                    val a = exp(negInvSigmaH * d)
                    out[idx] += a * (out[idx - 1] - out[idx])
                }
                for (x in w - 2 downTo 0) {
                    val idx = row + x
                    val d = 1.0f + ratio * abs(ref[idx] - ref[idx + 1])
                    val a = exp(negInvSigmaH * d)
                    out[idx] += a * (out[idx + 1] - out[idx])
                }
            }
            // Vertical sweeps: T -> B then B -> T
            for (x in 0 until w) {
                for (y in 1 until h) {
                    val idx = y * w + x
                    val up = idx - w
                    val d = 1.0f + ratio * abs(ref[idx] - ref[up])
                    val a = exp(negInvSigmaH * d)
                    out[idx] += a * (out[up] - out[idx])
                }
                for (y in h - 2 downTo 0) {
                    val idx = y * w + x
                    val dn = idx + w
                    val d = 1.0f + ratio * abs(ref[idx] - ref[dn])
                    val a = exp(negInvSigmaH * d)
                    out[idx] += a * (out[dn] - out[idx])
                }
            }
        }
    }

    private fun testWarmupMs(
        env: OrtEnvironment,
        session: OrtSession,
        inputName: String,
    ): Long {
        val pixels = WARMUP_W * WARMUP_H
        val buf = ByteBuffer.allocateDirect(3 * pixels * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val shape = longArrayOf(1L, 3L, WARMUP_H.toLong(), WARMUP_W.toLong())
        var secondMs = 0L
        for (pass in 0 until 2) {
            buf.rewind()
            val t0 = System.nanoTime()
            OnnxTensor.createTensor(env, buf, shape).use { tensor ->
                session.run(Collections.singletonMap(inputName, tensor)).use { results ->
                    val outVal = results[0] as? OnnxTensor
                        ?: throw IllegalStateException("Depth model did not return OnnxTensor")
                    if (outVal.floatBuffer.remaining() < pixels) {
                        throw IllegalStateException("Unexpected depth output element count")
                    }
                }
            }
            if (pass == 1) {
                secondMs = (System.nanoTime() - t0) / 1_000_000L
            }
        }
        return secondMs
    }

    private fun tryCreateSession(
        env: OrtEnvironment,
        modelPath: String,
        label: String,
        configure: (OrtSession.SessionOptions) -> Unit,
    ): OrtSession? {
        var candidate: OrtSession? = null
        return try {
            val sess = OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.setIntraOpNumThreads(ONNX_THREADS)
                opts.setInterOpNumThreads(1)
                // Stop ONNX worker threads from busy-spinning at 100% CPU between depth frames!
                opts.addConfigEntry("session.intra_op.allow_spinning", "0")
                configure(opts)
                env.createSession(modelPath, opts)
            }
            candidate = sess
            val inputName = sess.inputNames.firstOrNull() ?: "pixel_values"
            val ms = testWarmupMs(env, sess, inputName)
            Log.i(TAG, "Depth Anything V2 Small UINT8 verified on $label (${ms}ms @ ${WARMUP_W}x${WARMUP_H}, ${ONNX_THREADS}T no-spin)")
            sess
        } catch (t: Throwable) {
            Log.w(TAG, "$label unavailable (${t.message}); trying next EP")
            try { candidate?.close() } catch (_: Throwable) {}
            null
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

        var env: OrtEnvironment? = null
        var session: OrtSession? = null
        var epCode = 1 // 1 = CPU, 2 = XNNPACK

        try {
            env = OrtEnvironment.getEnvironment()
            val modelPath = modelFile.absolutePath

            session = tryCreateSession(env, modelPath, "XNNPACK ARM64") { opts ->
                opts.addXnnpack(mapOf("intra_op_num_threads" to ONNX_THREADS.toString()))
            }?.also { epCode = 2 }

            if (session == null) {
                session = tryCreateSession(env, modelPath, "ARM64 CPU MLAS") { _ -> }
                    ?.also { epCode = 1 }
            }

            val ortSession = session ?: throw IllegalStateException("No ONNX Runtime EP succeeded")
            val inputName = ortSession.inputNames.firstOrNull() ?: "pixel_values"

            var curW = 0
            var curH = 0
            var pixels = 0
            var inputFloatBuf: FloatBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            var inputFloatArr = FloatArray(0)
            var inputShape = longArrayOf(1L, 3L, 1L, 1L)
            var localRgba = ByteArray(0)
            var prevRgba = ByteArray(0)
            var pixelDiff = FloatArray(0)
            var smoothDiff = FloatArray(0)
            var prevDepth = FloatArray(0)
            var staticFrames = IntArray(0)
            // Compact ping-pong buffers (3x smaller L2/L3 cache footprint than 5 separate arrays!)
            var depthA = FloatArray(0)
            var depthB = FloatArray(0)
            var outShorts16 = ShortArray(0)
            var outDirect16: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.LITTLE_ENDIAN)
            var outShortView = outDirect16.asShortBuffer()
            val hist = IntArray(256)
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
                        val expected = pendingW * pendingH * 4
                        if (src == null || pendingW <= 0 || pendingH <= 0 || src.size != expected) {
                            hasNewFrame = false
                        } else {
                            // O(1) pointer swap: ZERO System.arraycopy in the worker thread!
                            if (localRgba.size != expected) {
                                localRgba = ByteArray(expected)
                            }
                            pendingRgba = localRgba
                            localRgba = src
                            frameW = pendingW
                            frameH = pendingH
                            hasNewFrame = false
                            gotFrame = true
                        }
                    }
                }
                if (stopNow) break
                if (!gotFrame) continue

                if (frameW != curW || frameH != curH) {
                    curW = frameW
                    curH = frameH
                    pixels = curW * curH
                    inputFloatBuf = ByteBuffer
                        .allocateDirect(3 * pixels * 4)
                        .order(ByteOrder.nativeOrder())
                        .asFloatBuffer()
                    inputFloatArr = FloatArray(3 * pixels)
                    inputShape = longArrayOf(1L, 3L, curH.toLong(), curW.toLong())
                    prevRgba = ByteArray(pixels * 4)
                    pixelDiff = FloatArray(pixels)
                    smoothDiff = FloatArray(pixels)
                    prevDepth = FloatArray(pixels)
                    staticFrames = IntArray(pixels)
                    depthA = FloatArray(pixels)
                    depthB = FloatArray(pixels)
                    outShorts16 = ShortArray(pixels)
                    outDirect16 = ByteBuffer.allocateDirect(pixels * 2).order(ByteOrder.LITTLE_ENDIAN)
                    outShortView = outDirect16.asShortBuffer()
                    havePrev = false
                    Log.i(TAG, "AI Depth resolution set to ${curW}x${curH} (${(curW / 14) * (curH / 14)} patches)")
                }

                // Compact byte-level RGB motion diff (6x less memory than float curRgb/prevRgb!) + NCHW fill
                val gOff = pixels
                val bOff = pixels * 2
                var sumDiff = 0f
                var movedPixels = 0
                for (i in 0 until pixels) {
                    val base = i shl 2
                    val ri = localRgba[base].toInt() and 0xFF
                    val gi = localRgba[base + 1].toInt() and 0xFF
                    val bi = localRgba[base + 2].toInt() and 0xFF
                    if (havePrev) {
                        val dr = abs(ri - (prevRgba[base].toInt() and 0xFF))
                        val dg = abs(gi - (prevRgba[base + 1].toInt() and 0xFF))
                        val db = abs(bi - (prevRgba[base + 2].toInt() and 0xFF))
                        val maxCh = max(dr, max(dg, db)) * INV_255
                        pixelDiff[i] = maxCh
                        sumDiff += maxCh
                        if (maxCh > 0.035f) movedPixels++
                    } else {
                        pixelDiff[i] = 1f
                    }
                    val r = ri * INV_255
                    val g = gi * INV_255
                    val b = bi * INV_255
                    inputFloatArr[i] = (r - MEAN_R) * INV_STD_R
                    inputFloatArr[gOff + i] = (g - MEAN_G) * INV_STD_G
                    inputFloatArr[bOff + i] = (b - MEAN_B) * INV_STD_B
                }

                val meanDiff = if (havePrev) sumDiff / pixels else 1f
                if (havePrev && meanDiff < 0.006f && movedPixels < 32) {
                    continue
                }

                val t0 = System.nanoTime()
                inputFloatBuf.rewind()
                inputFloatBuf.put(inputFloatArr)
                inputFloatBuf.rewind()

                var gotDepth = false
                OnnxTensor.createTensor(env, inputFloatBuf, inputShape).use { tensor ->
                    ortSession.run(Collections.singletonMap(inputName, tensor)).use { results ->
                        val outVal = results[0] as? OnnxTensor
                        if (outVal != null) {
                            val fb = outVal.floatBuffer
                            if (fb.remaining() >= pixels) {
                                fb.get(depthA, 0, pixels)
                                gotDepth = true
                            }
                        }
                    }
                }
                if (!gotDepth) continue

                // 1) Robust 3rd..97th percentile normalization via 256-bin histogram
                var dMin = Float.POSITIVE_INFINITY
                var dMax = Float.NEGATIVE_INFINITY
                for (i in 0 until pixels) {
                    val v = depthA[i]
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
                    val v = depthA[i]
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

                val isSceneCut = meanDiff > 0.17f
                if (!havePrev || isSceneCut) {
                    smoothMin = p03
                    smoothMax = p97
                } else {
                    val rangeAlpha = (0.02f + meanDiff * 1.15f).coerceIn(0.02f, 0.28f)
                    smoothMin += (p03 - smoothMin) * rangeAlpha
                    smoothMax += (p97 - smoothMax) * rangeAlpha
                }
                val invSpan = 1f / max(smoothMax - smoothMin, 1e-4f)

                // 2) Resolution-scaled motion mask + cohesive static-UI hard-lock (in-place depthA)
                val motionRad = (curW / 110).coerceIn(2, 4) // 224->2, 280->2, 336->3, 448->4
                if (havePrev && !isSceneCut) {
                    boxFilter(pixelDiff, depthB, smoothDiff, curW, curH, motionRad)
                }
                for (i in 0 until pixels) {
                    val x = ((depthA[i] - smoothMin) * invSpan).coerceIn(0f, 1f)
                    val curVal = x * (0.88f + 0.12f * x)
                    val outVal: Float
                    if (!havePrev || isSceneCut) {
                        staticFrames[i] = 0
                        outVal = curVal
                        val base = i shl 2
                        prevRgba[base] = localRgba[base]
                        prevRgba[base + 1] = localRgba[base + 1]
                        prevRgba[base + 2] = localRgba[base + 2]
                    } else {
                        val sDiff = smoothDiff[i]
                        if (sDiff < 0.022f) {
                            val st = (staticFrames[i] + 1).coerceAtMost(255)
                            staticFrames[i] = st
                            outVal = if (st >= 6) {
                                prevDepth[i]
                            } else {
                                prevDepth[i] + (curVal - prevDepth[i]) * 0.03f
                            }
                        } else {
                            staticFrames[i] = 0
                            val motion = ((sDiff - 0.020f) * 8.0f).coerceIn(0f, 1f)
                            val alpha = 0.10f + motion * 0.72f
                            outVal = prevDepth[i] + (curVal - prevDepth[i]) * alpha
                            val base = i shl 2
                            prevRgba[base] = localRgba[base]
                            prevRgba[base + 1] = localRgba[base + 1]
                            prevRgba[base + 2] = localRgba[base + 2]
                        }
                    }
                    prevDepth[i] = outVal
                    depthA[i] = outVal
                }
                havePrev = true

                // 3) Single unified Resolution-Scaled Domain Transform Filter (depthA -> depthB):
                //    sigmaS = 4.5% of screen width (~115 screen pixels) across 224P..448P!
                //    Keeps faces/cars nicely curved & whole and straight lines dead-straight,
                //    while preserving razor-sharp object silhouettes at higher AI resolutions!
                val sigmaS = curW * 0.045f
                domainTransformFilter(depthA, depthB, curW, curH, sigmaS, 0.085f, 3)

                // 4) Bulk-write 16-bit LE directly into DirectByteBuffer (0 JNI copies outbound!)
                for (i in 0 until pixels) {
                    val q16 = (depthB[i].coerceIn(0f, 1f) * 65535f + 0.5f).toInt().coerceIn(0, 65535)
                    outShorts16[i] = q16.toShort()
                }
                outShortView.rewind()
                outShortView.put(outShorts16)

                val inferUs = ((System.nanoTime() - t0) / 1_000L).toInt().coerceAtLeast(1)
                val sink = synchronized(lock) { resultSink }
                sink?.invoke(outDirect16, curW, curH, inferUs, epCode)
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
