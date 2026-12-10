package com.xstream.quest

import android.app.Activity
import android.app.PendingIntent
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import java.nio.ByteBuffer

/**
 * Immersive Meta Quest 3 OpenXR Activity for xStream Hybrid mode.
 *
 * Launched mid-session from `XStreamActivity` whenever the user turns on AI Stereo 3D, Native SBS 3D,
 * or XR Theater mode from the long-press `View + Menu` Quick Menu — sharing the exact same live
 * Rust WebRTC/MediaCodec/AAudio session so gameplay never disconnects!
 *
 * Returning to 2D multitasking uses Horizon OS's official `extra_launch_in_home_pending_intent`
 * handoff back to `XStreamActivity`.
 */
class XStreamXrActivity : Activity() {

    private var returningTo2d = false
    private val axesScratch = FloatArray(8)

    private external fun nativeEnterXrMode()
    private external fun nativeExitXrMode()
    private external fun nativeOnXrLifecycle(goingToSleep: Boolean)
    private external fun nativeOnXrKeyEvent(
        deviceId: Int,
        deviceName: String,
        isGamepad: Boolean,
        keycode: Int,
        isDown: Boolean,
        repeat: Int,
        unicodeChar: Int,
    )
    private external fun nativeOnXrGamepadAxes(
        deviceId: Int,
        deviceName: String,
        lx: Float,
        ly: Float,
        rx: Float,
        ry: Float,
        lt: Float,
        rt: Float,
        hatX: Float,
        hatY: Float,
    )
    private external fun nativeSubmitDepthMap(
        depthBuf: ByteBuffer,
        width: Int,
        height: Int,
        inferUs: Int,
        epCode: Int,
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(View(this).apply { setBackgroundColor(Color.BLACK) })

        QuestServices.acquireLowLatencyLocks(this)
        DepthEstimator.setResultSink { bytes, w, h, inferUs, epCode ->
            try {
                nativeSubmitDepthMap(bytes, w, h, inferUs, epCode)
            } catch (_: Throwable) {
            }
        }
        try {
            nativeEnterXrMode()
        } catch (t: Throwable) {
            Log.e("xstream", "nativeEnterXrMode failed; falling back to 2D panel", t)
            returnTo2dPanel()
        }
    }

    override fun onResume() {
        super.onResume()
        QuestServices.acquireLowLatencyLocks(this)
        nativeOnXrLifecycle(false)
    }

    override fun onPause() {
        super.onPause()
        QuestServices.stopRumble()
        if (!returningTo2d) {
            nativeOnXrLifecycle(true)
        }
    }

    override fun onDestroy() {
        QuestServices.stopRumble()
        DepthEstimator.setEnabled(this, false)
        try {
            nativeExitXrMode()
        } catch (_: Throwable) {
        }
        if (!returningTo2d) {
            QuestServices.releaseLowLatencyLocks()
        }
        super.onDestroy()
    }

    private fun returnTo2dPanel() {
        if (returningTo2d) return
        returningTo2d = true
        DepthEstimator.setEnabled(this, false)
        try {
            nativeExitXrMode()
        } catch (_: Throwable) {
        }
        try {
            val returnIntent = Intent(this, XStreamActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            }
            val pending = PendingIntent.getActivity(
                this,
                0,
                returnIntent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            )
            val resultIntent = Intent().apply {
                putExtra("extra_launch_in_home_pending_intent", pending)
            }
            setResult(RESULT_OK, resultIntent)
        } catch (t: Throwable) {
            Log.w("xstream", "Horizon Home pending intent failed; starting 2D directly", t)
            startActivity(
                Intent(this, XStreamActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
                },
            )
        }
        finish()
    }

    /* ==== Gamepad & Keyboard Input ==== */

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        val isGamepad = QuestServices.isGamepadSource(event.source)
        val devName = QuestServices.deviceNameOnce(event.deviceId, event)
        if (isGamepad && event.deviceId > 0) {
            QuestServices.activeGamepadDeviceId = event.deviceId
        }
        if (event.keyCode == KeyEvent.KEYCODE_VOLUME_UP ||
            event.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN ||
            event.keyCode == KeyEvent.KEYCODE_VOLUME_MUTE
        ) {
            return super.dispatchKeyEvent(event)
        }
        val isDown = event.action == KeyEvent.ACTION_DOWN
        val isUp = event.action == KeyEvent.ACTION_UP
        if (isDown || isUp) {
            nativeOnXrKeyEvent(
                event.deviceId,
                devName,
                isGamepad,
                event.keyCode,
                isDown,
                event.repeatCount,
                event.unicodeChar,
            )
            return true
        }
        return super.dispatchKeyEvent(event)
    }

    override fun dispatchGenericMotionEvent(event: MotionEvent): Boolean {
        if ((event.source and android.view.InputDevice.SOURCE_JOYSTICK) == android.view.InputDevice.SOURCE_JOYSTICK &&
            event.action == MotionEvent.ACTION_MOVE
        ) {
            if (event.deviceId > 0) {
                QuestServices.activeGamepadDeviceId = event.deviceId
            }
            QuestServices.extractGamepadAxes(event, axesScratch)
            nativeOnXrGamepadAxes(
                event.deviceId,
                QuestServices.deviceNameOnce(event.deviceId, event),
                axesScratch[0],
                axesScratch[1],
                axesScratch[2],
                axesScratch[3],
                axesScratch[4],
                axesScratch[5],
                axesScratch[6],
                axesScratch[7],
            )
            return true
        }
        return super.dispatchGenericMotionEvent(event)
    }

    /* ==== Native -> Kotlin Callbacks (identical signature set to XStreamActivity) ==== */

    @Suppress("unused")
    fun onNativeRumble(left: Float, right: Float, durationMs: Int) {
        QuestServices.rumble(left, right, durationMs)
    }

    @Suppress("unused")
    fun onNativeStopRumble() {
        QuestServices.stopRumble()
    }

    @Suppress("unused")
    fun onNativeSetKeyboardVisible(@Suppress("UNUSED_PARAMETER") visible: Boolean) {
        // Text input is only used on the 2D Cloud UI screen
    }

    @Suppress("unused")
    fun onNativeRequestXrMode(enableXr: Boolean) {
        if (!enableXr) {
            runOnUiThread { returnTo2dPanel() }
        }
    }

    @Suppress("unused")
    fun onNativeDepthSetEnabled(enabled: Boolean) {
        DepthEstimator.setEnabled(this, enabled)
    }

    @Suppress("unused")
    fun onNativeSubmitDepthFrame(rgba: ByteBuffer, width: Int, height: Int) {
        DepthEstimator.submitRgbaBuffer(rgba, width, height)
    }

    @Suppress("unused")
    fun onNativeReadPowerTelemetry(): IntArray {
        return QuestServices.readPowerTelemetry(this)
    }
}
