package com.xstream.quest

import android.app.Activity
import android.content.Context
import android.graphics.Color
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Bundle
import android.os.CombinedVibration
import android.os.PowerManager
import android.os.VibrationEffect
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
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * Bare-metal Meta Quest 3 / Horizon OS 2D flat-panel host Activity for xStream.
 *
 * Keeps the Android side ultra-thin (~250 LOC):
 * - Owns a full-bleed Vulkan SurfaceView (auto-resizes cleanly as user drags the 2D panel).
 * - Holds WIFI_MODE_FULL_LOW_LATENCY + PARTIAL_WAKE_LOCK to kill Wi-Fi 6E power-save jitter.
 * - Routes Bluetooth Xbox / DualSense / Quest Touch buttons, axes, and laser pointer straight
 *   into Rust `libxstream.so` via JNI (intercepting KEYCODE_BACK so B never closes the app).
 * - Drives dual-motor controller rumble via Android 12+ InputDevice.getVibratorManager().
 * - Opens Horizon OS's native floating VR keyboard when activating the Cloud UI Search bar.
 */
class XStreamActivity : Activity(), SurfaceHolder.Callback {

    private lateinit var surfaceView: SurfaceView
    private lateinit var hiddenEdit: EditText
    private var wifiLock: WifiManager.WifiLock? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var hasPausedOnce = false
    private var activeGamepadDeviceId: Int = -1
    private var suppressTextWatcher = false
    private var nativeReady = false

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

        // Invisible 1x1 EditText used solely to summon Horizon OS's floating VR keyboard for Search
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

        acquireLowLatencyLocks()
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

    private fun acquireLowLatencyLocks() {
        try {
            val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
            if (wm != null && wifiLock == null) {
                val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                } else {
                    @Suppress("DEPRECATION")
                    WifiManager.WIFI_MODE_FULL_HIGH_PERF
                }
                wifiLock = wm.createWifiLock(mode, "xStream:LowLatencyWifi").apply {
                    setReferenceCounted(false)
                    acquire()
                }
            }
        } catch (_: Throwable) {
        }

        try {
            val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
            if (pm != null && wakeLock == null) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "xStream:StreamingWake").apply {
                    setReferenceCounted(false)
                    acquire()
                }
            }
        } catch (_: Throwable) {
        }
    }

    private fun releaseLowLatencyLocks() {
        try {
            wifiLock?.let { if (it.isHeld) it.release() }
            wifiLock = null
        } catch (_: Throwable) {
        }
        try {
            wakeLock?.let { if (it.isHeld) it.release() }
            wakeLock = null
        } catch (_: Throwable) {
        }
    }

    override fun onStart() {
        super.onStart()
        acquireLowLatencyLocks()
        if (nativeReady && hasPausedOnce) {
            nativeOnLifecycle(false)
        }
    }

    override fun onStop() {
        super.onStop()
        hasPausedOnce = true
        onNativeStopRumble()
        if (nativeReady) {
            nativeOnLifecycle(true)
        }
        releaseLowLatencyLocks()
    }

    override fun onDestroy() {
        onNativeStopRumble()
        releaseLowLatencyLocks()
        if (nativeReady) {
            nativeOnDestroy()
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

    private fun isGamepadSource(source: Int): Boolean {
        return (source and InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD ||
            (source and InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
    }

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (!nativeReady) return super.dispatchKeyEvent(event)
        val isGamepad = isGamepadSource(event.source)
        val dev = event.device
        val devName = dev?.name ?: ""
        if (isGamepad && event.deviceId > 0) {
            activeGamepadDeviceId = event.deviceId
        }

        // Let system volume keys pass through to Quest OS volume slider
        if (event.keyCode == KeyEvent.KEYCODE_VOLUME_UP ||
            event.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN ||
            event.keyCode == KeyEvent.KEYCODE_VOLUME_MUTE
        ) {
            return super.dispatchKeyEvent(event)
        }

        val isDown = event.action == KeyEvent.ACTION_DOWN
        val isUp = event.action == KeyEvent.ACTION_UP
        if (isDown || isUp) {
            // Always intercept gamepad buttons + KEYCODE_BACK so pressing B works in Xbox games/UI!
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
            val dev = event.device
            if (event.deviceId > 0) {
                activeGamepadDeviceId = event.deviceId
            }
            val lx = event.getAxisValue(MotionEvent.AXIS_X)
            val ly = event.getAxisValue(MotionEvent.AXIS_Y)
            var rx = event.getAxisValue(MotionEvent.AXIS_Z)
            var ry = event.getAxisValue(MotionEvent.AXIS_RZ)
            if (rx == 0f && ry == 0f) {
                val altRx = event.getAxisValue(MotionEvent.AXIS_RX)
                val altRy = event.getAxisValue(MotionEvent.AXIS_RY)
                if (altRx != 0f || altRy != 0f) {
                    rx = altRx
                    ry = altRy
                }
            }
            val lt = maxOf(
                event.getAxisValue(MotionEvent.AXIS_LTRIGGER),
                event.getAxisValue(MotionEvent.AXIS_BRAKE),
            )
            val rt = maxOf(
                event.getAxisValue(MotionEvent.AXIS_RTRIGGER),
                event.getAxisValue(MotionEvent.AXIS_GAS),
            )
            val hatX = event.getAxisValue(MotionEvent.AXIS_HAT_X)
            val hatY = event.getAxisValue(MotionEvent.AXIS_HAT_Y)

            nativeOnGamepadAxes(
                event.deviceId,
                dev?.name ?: "",
                lx,
                ly,
                rx,
                ry,
                lt,
                rt,
                hatX,
                hatY,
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

    /* ==== Native -> Kotlin Callbacks (Dual-Motor Rumble & Quest VR Keyboard) ==== */

    @Suppress("unused")
    fun onNativeRumble(left: Float, right: Float, durationMs: Int) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        val dev = findRumbleDevice() ?: return
        val vm = dev.vibratorManager
        val ids = vm.vibratorIds
        if (ids.isEmpty()) return

        val dur = durationMs.coerceIn(14, 2500).toLong()
        val lAmp = (left.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
        val rAmp = (right.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
        if (lAmp == 0 && rAmp == 0) {
            vm.cancel()
            return
        }

        try {
            val builder = CombinedVibration.startParallel()
            var added = false
            if (ids.size >= 2) {
                if (lAmp > 0) {
                    builder.addVibrator(ids[0], VibrationEffect.createOneShot(dur, lAmp))
                    added = true
                }
                if (rAmp > 0) {
                    builder.addVibrator(ids[1], VibrationEffect.createOneShot(dur, rAmp))
                    added = true
                }
            } else {
                val amp = maxOf(lAmp, rAmp)
                if (amp > 0) {
                    builder.addVibrator(ids[0], VibrationEffect.createOneShot(dur, amp))
                    added = true
                }
            }
            if (added) {
                vm.vibrate(builder.combine())
            }
        } catch (_: Throwable) {
        }
    }

    @Suppress("unused")
    fun onNativeStopRumble() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        try {
            for (id in InputDevice.getDeviceIds()) {
                val dev = InputDevice.getDevice(id) ?: continue
                if (dev.vibratorManager.vibratorIds.isNotEmpty()) {
                    dev.vibratorManager.cancel()
                }
            }
        } catch (_: Throwable) {
        }
    }

    private fun findRumbleDevice(): InputDevice? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
        if (activeGamepadDeviceId > 0) {
            val dev = InputDevice.getDevice(activeGamepadDeviceId)
            if (dev != null && dev.vibratorManager.vibratorIds.isNotEmpty()) {
                return dev
            }
        }
        for (id in InputDevice.getDeviceIds()) {
            val dev = InputDevice.getDevice(id) ?: continue
            if (isGamepadSource(dev.sources) && dev.vibratorManager.vibratorIds.isNotEmpty()) {
                return dev
            }
        }
        return null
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
}
