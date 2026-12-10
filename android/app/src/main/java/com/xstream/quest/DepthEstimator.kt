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
import kotlin.math.pow

/**
 * Lazy-loaded, zero-overhead-when-OFF monocular AI depth estimator powered by ONNX Runtime Android
 * running ARM64-compatible UINT8 Depth Anything V2 Small at dynamic 16:9 resolutions
 * (`224x126` Fast, `280x154` Fine, `336x196` Ultra — all exact multiples of the 14x14 ViT patch).
 *
 * Quality pipeline:
 * 1. Dynamic resolution switching on-the-fly with zero steady-state allocations.
 * 2. 256-bin 3rd-97th percentile normalization + motion-gated global range EMA.
 * 3. Fast O(N) Edge-Preserving Guided Image Filter (He et al.): eradicates ViT patch
 *    waviness so vertical lines stay dead-straight while keeping car contours razor-sharp.
 * 4. Spatially-smoothed motion mask + cohesive static-UI hard-lock (0% drift on HUD,
 *    zero per-pixel checkerboard seams) + light post-temporal Guided Filter cleanup.
 * 5. 16-bit (`u16` little-endian, 65,536 steps) output for smooth foreground depth gradients.
 */
object DepthEstimator {
    private const val TAG = "xstream-ai3d"
    private const val MODEL_ASSET_NAME = "depth_anything_v2_small_uint8.onnx"
    private const val WARMUP_W = 224
    private const val WARMUP_H = 126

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
        val expected = w * h * 4
        if (w <= 0 || h <= 0 || rgba.size < expected) return
        synchronized(lock) {
            if (!enabled) return
            if (pendingRgba == null || pendingRgba!!.size != expected) {
                pendingRgba = ByteArray(expected)
            }
            System.arraycopy(rgba, 0, pendingRgba!!, 0, expected)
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

    /**
     * Exact O(W*H) separable box filter with clamped boundaries and Double accumulator
     * (zero float drift, zero allocations).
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
        // Horizontal pass: src -> tmp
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
        // Vertical pass: tmp -> dst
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
     * Fast O(W*H) Guided Image Filter (He et al., 2010):
     * Models output depth locally as q = mean_a * I + mean_b using the sharp RGB luma guide `I`.
     * Smooths out ViT patch waviness completely so straight vertical/horizontal lines stay
     * dead-straight while snapping depth boundaries cleanly to real car/object contours!
     */
    private fun guidedFilter(
        guideI: FloatArray,
        srcP: FloatArray,
        dstQ: FloatArray,
        w: Int,
        h: Int,
        r: Int,
        eps: Float,
        tmp: FloatArray,
        meanI: FloatArray,
        meanP: FloatArray,
        prod: FloatArray,
        corrI: FloatArray,
        corrIp: FloatArray,
        aBuf: FloatArray,
        bBuf: FloatArray,
        meanA: FloatArray,
        meanB: FloatArray,
    ) {
        val n = w * h
        boxFilter(guideI, tmp, meanI, w, h, r)
        boxFilter(srcP, tmp, meanP, w, h, r)
        for (i in 0 until n) {
            prod[i] = guideI[i] * guideI[i]
        }
        boxFilter(prod, tmp, corrI, w, h, r)
        for (i in 0 until n) {
            prod[i] = guideI[i] * srcP[i]
        }
        boxFilter(prod, tmp, corrIp, w, h, r)
        for (i in 0 until n) {
            val mI = meanI[i]
            val mP = meanP[i]
            val varI = max(corrI[i] - mI * mI, 0f)
            val covIp = corrIp[i] - mI * mP
            val a = covIp / (varI + eps)
            aBuf[i] = a
            bBuf[i] = mP - a * mI
        }
        boxFilter(aBuf, tmp, meanA, w, h, r)
        boxFilter(bBuf, tmp, meanB, w, h, r)
        for (i in 0 until n) {
            dstQ[i] = (meanA[i] * guideI[i] + meanB[i]).coerceIn(0f, 1f)
        }
    }

    private fun testWarmup(
        env: OrtEnvironment,
        session: OrtSession,
        inputName: String,
    ) {
        val pixels = WARMUP_W * WARMUP_H
        val buf = ByteBuffer.allocateDirect(3 * pixels * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val shape = longArrayOf(1L, 3L, WARMUP_H.toLong(), WARMUP_W.toLong())
        OnnxTensor.createTensor(env, buf, shape).use { tensor ->
            session.run(Collections.singletonMap(inputName, tensor)).use { results ->
                val outVal = results[0] as? OnnxTensor
                    ?: throw IllegalStateException("Depth model did not return OnnxTensor")
                if (outVal.floatBuffer.remaining() < pixels) {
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
                testWarmup(env, candidate, candInput)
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
                testWarmup(env, cpuSess, cpuInput)
                epCode = 1
                Log.i(TAG, "Depth Anything V2 Small UINT8 verified with ARM64 CPU/XNNPACK EP")
                cpuSess
            }

            val ortSession = session ?: return
            val inputName = ortSession.inputNames.firstOrNull() ?: "pixel_values"

            var curW = 0
            var curH = 0
            var pixels = 0
            var inputFloatBuf: FloatBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            var inputShape = longArrayOf(1L, 3L, 1L, 1L)
            var localRgba = ByteArray(0)
            var prevRgb = FloatArray(0)
            var curRgb = FloatArray(0)
            var curLuma = FloatArray(0)
            var pixelDiff = FloatArray(0)
            var smoothDiff = FloatArray(0)
            var prevDepth = FloatArray(0)
            var staticFrames = IntArray(0)
            var rawBuf = FloatArray(0)
            var normDepth = FloatArray(0)
            var guidedDepth = FloatArray(0)
            var temporalDepth = FloatArray(0)
            var finalDepth = FloatArray(0)
            // Pre-allocated Guided Filter scratch arrays (zero per-frame GC!)
            var gfTmp = FloatArray(0)
            var gfMeanI = FloatArray(0)
            var gfMeanP = FloatArray(0)
            var gfProd = FloatArray(0)
            var gfCorrI = FloatArray(0)
            var gfCorrIp = FloatArray(0)
            var gfA = FloatArray(0)
            var gfB = FloatArray(0)
            var gfMeanA = FloatArray(0)
            var gfMeanB = FloatArray(0)
            var outBytes16 = ByteArray(0)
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
                        if (src == null || pendingW <= 0 || pendingH <= 0 || src.size < expected) {
                            hasNewFrame = false
                        } else {
                            if (localRgba.size != expected) {
                                localRgba = ByteArray(expected)
                            }
                            System.arraycopy(src, 0, localRgba, 0, expected)
                            frameW = pendingW
                            frameH = pendingH
                            hasNewFrame = false
                            gotFrame = true
                        }
                    }
                }
                if (stopNow) break
                if (!gotFrame) continue

                // Reallocate working buffers only when user switches AI 3D Detail (224 / 280 / 336)
                if (frameW != curW || frameH != curH) {
                    curW = frameW
                    curH = frameH
                    pixels = curW * curH
                    inputFloatBuf = ByteBuffer
                        .allocateDirect(3 * pixels * 4)
                        .order(ByteOrder.nativeOrder())
                        .asFloatBuffer()
                    inputShape = longArrayOf(1L, 3L, curH.toLong(), curW.toLong())
                    prevRgb = FloatArray(pixels * 3)
                    curRgb = FloatArray(pixels * 3)
                    curLuma = FloatArray(pixels)
                    pixelDiff = FloatArray(pixels)
                    smoothDiff = FloatArray(pixels)
                    prevDepth = FloatArray(pixels)
                    staticFrames = IntArray(pixels)
                    rawBuf = FloatArray(pixels)
                    normDepth = FloatArray(pixels)
                    guidedDepth = FloatArray(pixels)
                    temporalDepth = FloatArray(pixels)
                    finalDepth = FloatArray(pixels)
                    gfTmp = FloatArray(pixels)
                    gfMeanI = FloatArray(pixels)
                    gfMeanP = FloatArray(pixels)
                    gfProd = FloatArray(pixels)
                    gfCorrI = FloatArray(pixels)
                    gfCorrIp = FloatArray(pixels)
                    gfA = FloatArray(pixels)
                    gfB = FloatArray(pixels)
                    gfMeanA = FloatArray(pixels)
                    gfMeanB = FloatArray(pixels)
                    outBytes16 = ByteArray(pixels * 2)
                    havePrev = false
                    Log.i(TAG, "AI Depth resolution set to ${curW}x${curH} (${(curW / 14) * (curH / 14)} patches)")
                }

                // Compute per-pixel RGB motion, luma guide & fill NCHW tensor
                val gOff = pixels
                val bOff = pixels * 2
                var sumDiff = 0f
                var movedPixels = 0
                for (i in 0 until pixels) {
                    val base = i shl 2
                    val r = (localRgba[base].toInt() and 0xFF) * INV_255
                    val g = (localRgba[base + 1].toInt() and 0xFF) * INV_255
                    val b = (localRgba[base + 2].toInt() and 0xFF) * INV_255
                    val c3 = i * 3
                    curRgb[c3] = r
                    curRgb[c3 + 1] = g
                    curRgb[c3 + 2] = b
                    curLuma[i] = 0.299f * r + 0.587f * g + 0.114f * b
                    if (havePrev) {
                        val dr = abs(r - prevRgb[c3])
                        val dg = abs(g - prevRgb[c3 + 1])
                        val db = abs(b - prevRgb[c3 + 2])
                        val maxCh = max(dr, max(dg, db))
                        pixelDiff[i] = maxCh
                        sumDiff += maxCh
                        if (maxCh > 0.035f) movedPixels++
                    } else {
                        pixelDiff[i] = 1f
                    }
                    inputFloatBuf.put(i, (r - MEAN_R) * INV_STD_R)
                    inputFloatBuf.put(gOff + i, (g - MEAN_G) * INV_STD_G)
                    inputFloatBuf.put(bOff + i, (b - MEAN_B) * INV_STD_B)
                }

                val meanDiff = if (havePrev) sumDiff / pixels else 1f
                // Full-frame static lock: skip redundant inference completely when image is standing still!
                if (havePrev && meanDiff < 0.006f && movedPixels < 32) {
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

                // 1) Robust 3rd..97th percentile normalization via 256-bin histogram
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

                // 2) Normalize + gentle foreground curve (1.12), then Edge-Preserving Guided Filter
                //    to eliminate Depth Anything V2's ViT patch waves so straight vertical lines
                //    stay dead-straight while snapping cleanly to real car/object edges!
                for (i in 0 until pixels) {
                    val linearNorm = ((rawBuf[i] - smoothMin) * invSpan).coerceIn(0f, 1f)
                    normDepth[i] = linearNorm.toDouble().pow(1.12).toFloat()
                }
                val gfRadius = (curW / 60).coerceIn(3, 5) // 224->3, 280->4, 336->5
                guidedFilter(
                    curLuma, normDepth, guidedDepth, curW, curH, gfRadius, 0.008f,
                    gfTmp, gfMeanI, gfMeanP, gfProd, gfCorrI, gfCorrIp, gfA, gfB, gfMeanA, gfMeanB
                )

                // 3) Spatially-smoothed motion mask so static UI regions lock cohesively without
                //    creating per-pixel locked/unlocked zig-zag seams along vertical lines!
                if (havePrev && !isSceneCut) {
                    boxFilter(pixelDiff, gfTmp, smoothDiff, curW, curH, 2)
                }
                for (i in 0 until pixels) {
                    val c3 = i * 3
                    val curVal = guidedDepth[i]
                    val outVal: Float
                    if (!havePrev || isSceneCut) {
                        staticFrames[i] = 0
                        outVal = curVal
                        prevRgb[c3] = curRgb[c3]
                        prevRgb[c3 + 1] = curRgb[c3 + 1]
                        prevRgb[c3 + 2] = curRgb[c3 + 2]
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
                            prevRgb[c3] = curRgb[c3]
                            prevRgb[c3 + 1] = curRgb[c3 + 1]
                            prevRgb[c3 + 2] = curRgb[c3 + 2]
                        }
                    }
                    prevDepth[i] = outVal
                    temporalDepth[i] = outVal
                }
                havePrev = true

                // 4) Light post-temporal Guided Filter cleanup (r=2): blends any seam between
                //    static locked HUD elements and moving world behind them, guaranteeing
                //    smooth, squiggle-free 16-bit depth output.
                guidedFilter(
                    curLuma, temporalDepth, finalDepth, curW, curH, 2, 0.015f,
                    gfTmp, gfMeanI, gfMeanP, gfProd, gfCorrI, gfCorrIp, gfA, gfB, gfMeanA, gfMeanB
                )
                for (i in 0 until pixels) {
                    val q16 = (finalDepth[i] * 65535f + 0.5f).toInt().coerceIn(0, 65535)
                    val o2 = i shl 1
                    outBytes16[o2] = (q16 and 0xFF).toByte()
                    outBytes16[o2 + 1] = ((q16 ushr 8) and 0xFF).toByte()
                }

                val inferUs = ((System.nanoTime() - t0) / 1_000L).toInt().coerceAtLeast(1)
                val sink = synchronized(lock) { resultSink }
                sink?.invoke(outBytes16, curW, curH, inferUs, epCode)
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
