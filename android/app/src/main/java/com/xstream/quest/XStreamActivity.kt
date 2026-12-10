package com.xstream.quest

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.util.Log
import android.view.Gravity
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import java.nio.ByteBuffer
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * Bare-metal Meta Quest 3 / Horizon OS 2D flat-panel host Activity for xStream.
 *
 * Default launcher in our Hybrid Quest app:
 * - Opens as a crisp, resizable 2D floating window for full Horizon OS multitasking.
 * - Seamlessly hands off to `XStreamXrActivity` (OpenXR stereo 3D / theater) mid-game via
 *   `onNativeRequestXrMode(true)` without disconnecting the active Xbox WebRTC session!
 */
class XStreamActivity : Activity(), SurfaceHolder.Callback {

    private lateinit var surfaceView: SurfaceView
    private lateinit var hiddenEdit: EditText
    private var hasPausedOnce = false
    private var suppressTextWatcher = false
    private var nativeReady = false
    private var switchingToXr = false
    private val axesScratch = FloatArray(8)

    companion object {
        private var libLoadError: Throwable? = null

        init {
            try {
                System.loadLibrary("xstream")
            } catch (t: Throwable) {
                Log.e("xstream", "Failed to load libxstream.so", t)
                libLoadError = t
            }
        }
    }

    private external fun nativeInit(dataDir: String, apkPath: String)
    private external fun nativeSetSurface(surface: Surface?, width: Int, height: Int)
    private external fun nativeOnLifecycle(goingToSleep: Boolean)
    private external fun nativeOnDestroy()
    private external fun nativeOnKeyEvent(
        deviceId: Int,
        deviceName: String,
        isGamepad: Boolean,
        keycode: Int,
        isDown: Boolean,
        repeat: Int,
        unicodeChar: Int,
    )
    private external fun nativeOnGamepadAxes(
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
    private external fun nativeOnPointerEvent(kind: Int, normX: Int, normY: Int, scrollY: Int)
    private external fun nativeOnTextInput(text: String)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
        }

        surfaceView = SurfaceView(this).apply {
            isFocusable = true
            isFocusableInTouchMode = true
            holder.addCallback(this@XStreamActivity)
            setOnTouchListener { v, event -> handlePointerEvent(v, event) }
            setOnHoverListener { v, event -> handlePointerEvent(v, event) }
        }
        root.addView(
            surfaceView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
            ),
        )

        hiddenEdit = EditText(this).apply {
            alpha = 0f
            setBackgroundColor(Color.TRANSPARENT)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            imeOptions = EditorInfo.IME_ACTION_DONE or EditorInfo.IME_FLAG_NO_EXTRACT_UI
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {
                    if (suppressTextWatcher) return
                    if (count > 0 && s != null) {
                        val added = s.subSequence(start, start + count).toString()
                        if (added.isNotEmpty()) {
                            nativeOnTextInput(added)
                        }
                    } else if (before > 0 && count == 0) {
                        nativeOnKeyEvent(0, "VR Keyboard", false, KeyEvent.KEYCODE_DEL, true, 0, 0)
                        nativeOnKeyEvent(0, "VR Keyboard", false, KeyEvent.KEYCODE_DEL, false, 0, 0)
                    }
                }
                override fun afterTextChanged(s: Editable?) {
                    if (suppressTextWatcher || s == null) return
                    if (s.length > 16) {
                        suppressTextWatcher = true
                        s.clear()
                        s.append(" ")
                        setSelection(1)
                        suppressTextWatcher = false
                    }
                }
            })
            setOnEditorActionListener { _, actionId, _ ->
                if (actionId == EditorInfo.IME_ACTION_DONE || actionId == EditorInfo.IME_ACTION_SEARCH) {
                    nativeOnKeyEvent(0, "VR Keyboard", false, KeyEvent.KEYCODE_ENTER, true, 0, 0)
                    nativeOnKeyEvent(0, "VR Keyboard", false, KeyEvent.KEYCODE_ENTER, false, 0, 0)
                    onNativeSetKeyboardVisible(false)
                    true
                } else {
                    false
                }
            }
        }
        root.addView(hiddenEdit, FrameLayout.LayoutParams(1, 1, Gravity.TOP or Gravity.START))

        setContentView(root)
        surfaceView.requestFocus()

        val loadErr = libLoadError
        if (loadErr != null) {
            showStartupError(root, "Failed to load native engine:\n$loadErr")
            return
        }

        QuestServices.acquireLowLatencyLocks(this)
        try {
            nativeInit(filesDir.absolutePath, applicationInfo.sourceDir ?: "")
            nativeReady = true
        } catch (t: Throwable) {
            Log.e("xstream", "nativeInit failed", t)
            showStartupError(root, "xStream startup error:\n$t")
        }
    }

    private fun showStartupError(root: FrameLayout, msg: String) {
        val tv = TextView(this).apply {
            text = msg
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.rgb(24, 16, 18))
            textSize = 18f
            setPadding(48, 48, 48, 48)
        }
        root.addView(
            tv,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
            ),
        )
    }

    override fun onStart() {
        super.onStart()
        switchingToXr = false
        QuestServices.acquireLowLatencyLocks(this)
        if (nativeReady && hasPausedOnce) {
            nativeOnLifecycle(false)
        }
    }

    override fun onStop() {
        super.onStop()
        hasPausedOnce = true
        QuestServices.stopRumble()
        if (nativeReady && !switchingToXr) {
            nativeOnLifecycle(true)
            QuestServices.releaseLowLatencyLocks()
        }
    }

    override fun onDestroy() {
        QuestServices.stopRumble()
        if (!switchingToXr) {
            DepthEstimator.setEnabled(this, false)
            QuestServices.releaseLowLatencyLocks()
            if (nativeReady) {
                nativeOnDestroy()
            }
        }
        super.onDestroy()
    }

    /* ==== SurfaceHolder.Callback ==== */

    override fun surfaceCreated(holder: SurfaceHolder) {
        if (!nativeReady) return
        val frame = holder.surfaceFrame
        nativeSetSurface(holder.surface, frame.width(), frame.height())
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        if (!nativeReady) return
        nativeSetSurface(holder.surface, width, height)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        if (!nativeReady) return
        nativeSetSurface(null, 0, 0)
    }

    /* ==== Gamepad, Keyboard & Quest Laser Pointer Input ==== */

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (!nativeReady) return super.dispatchKeyEvent(event)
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
            if (isGamepad || event.keyCode == KeyEvent.KEYCODE_BACK || !hiddenEdit.hasFocus()) {
                nativeOnKeyEvent(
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
        }
        return super.dispatchKeyEvent(event)
    }

    override fun dispatchGenericMotionEvent(event: MotionEvent): Boolean {
        if (!nativeReady) return super.dispatchGenericMotionEvent(event)
        if ((event.source and InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK &&
            event.action == MotionEvent.ACTION_MOVE
        ) {
            if (event.deviceId > 0) {
                QuestServices.activeGamepadDeviceId = event.deviceId
            }
            QuestServices.extractGamepadAxes(event, axesScratch)
            nativeOnGamepadAxes(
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

        if (event.action == MotionEvent.ACTION_SCROLL) {
            val vscroll = event.getAxisValue(MotionEvent.AXIS_VSCROLL)
            val step = if (vscroll > 0f) 1 else if (vscroll < 0f) -1 else 0
            if (step != 0) {
                nativeOnPointerEvent(3, 0, 0, step)
                return true
            }
        }

        return super.dispatchGenericMotionEvent(event)
    }

    private fun handlePointerEvent(v: View, event: MotionEvent): Boolean {
        if (!nativeReady) return false
        val w = v.width.coerceAtLeast(1)
        val h = v.height.coerceAtLeast(1)
        val nx = ((event.x / w) * 10000f).roundToInt().coerceIn(0, 10000)
        val ny = ((event.y / h) * 10000f).roundToInt().coerceIn(0, 10000)
        return when (event.actionMasked) {
            MotionEvent.ACTION_HOVER_MOVE, MotionEvent.ACTION_MOVE -> {
                nativeOnPointerEvent(1, nx, ny, 0)
                true
            }
            MotionEvent.ACTION_DOWN -> {
                nativeOnPointerEvent(2, nx, ny, 0)
                true
            }
            else -> false
        }
    }

    /* ==== Native -> Kotlin Callbacks ==== */

    @Suppress("unused")
    fun onNativeRumble(left: Float, right: Float, durationMs: Int) {
        QuestServices.rumble(left, right, durationMs)
    }

    @Suppress("unused")
    fun onNativeStopRumble() {
        QuestServices.stopRumble()
    }

    @Suppress("unused")
    fun onNativeSetKeyboardVisible(visible: Boolean) {
        runOnUiThread {
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager ?: return@runOnUiThread
            if (visible) {
                suppressTextWatcher = true
                hiddenEdit.setText(" ")
                hiddenEdit.setSelection(1)
                suppressTextWatcher = false
                hiddenEdit.requestFocus()
                imm.showSoftInput(hiddenEdit, InputMethodManager.SHOW_FORCED)
            } else {
                imm.hideSoftInputFromWindow(hiddenEdit.windowToken, 0)
                surfaceView.requestFocus()
            }
        }
    }

    @Suppress("unused")
    fun onNativeRequestXrMode(enableXr: Boolean) {
        if (!enableXr || switchingToXr) return
        runOnUiThread {
            if (switchingToXr) return@runOnUiThread
            switchingToXr = true
            nativeSetSurface(null, 0, 0)
            try {
                startActivity(Intent(this, XStreamXrActivity::class.java))
                finish()
            } catch (t: Throwable) {
                Log.e("xstream", "Failed to launch XStreamXrActivity", t)
                switchingToXr = false
            }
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
