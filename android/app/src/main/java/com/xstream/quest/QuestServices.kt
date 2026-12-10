package com.xstream.quest

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.CombinedVibration
import android.os.PowerManager
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.VibratorManager
import android.view.InputDevice
import android.view.InputEvent
import android.view.MotionEvent
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Shared Meta Quest 3 platform helpers used by both the 2D panel (`XStreamActivity`)
 * and immersive OpenXR (`XStreamXrActivity`) activities in our Hybrid app.
 *
 * All slow Android Binder IPCs (controller rumble, battery/thermal polling) are offloaded onto a
 * single low-priority background executor (`xstream-quest-io`) so the render/WebRTC threads never
 * stall on system_server calls.
 */
object QuestServices {
    @Volatile
    var activeGamepadDeviceId: Int = -1

    private var wifiLock: WifiManager.WifiLock? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private val ioExec = Executors.newSingleThreadExecutor { r ->
        Thread(r, "xstream-quest-io").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }

    // Track which InputDevice IDs have already reported their name to Rust so hot-path 125-250 Hz
    // gamepad motion/key events skip `event.device` (InputDevice lookup) and JNI UTF-8 conversion.
    private val seenDeviceIds = ConcurrentHashMap.newKeySet<Int>()

    // Cached active rumble device/manager (only accessed on `ioExec`).
    private var cachedRumbleDevId: Int = -1
    private var cachedRumbleVm: VibratorManager? = null
    private var cachedRumbleIds: IntArray = IntArray(0)

    // Coalesced latest rumble command so bursts collapse to the newest state with 0 backlog.
    private val rumbleLock = Any()
    private var pendingRumbleValid = false
    private var pendingRumbleStop = false
    private var pendingRumbleLeft = 0f
    private var pendingRumbleRight = 0f
    private var pendingRumbleDurMs = 0
    private val rumbleTaskScheduled = AtomicBoolean(false)

    // Cached non-blocking power/thermal telemetry snapshot (`[mW, charging, pct, thermal]`).
    @Volatile
    private var cachedTelemetry: IntArray = intArrayOf(-1, 0, -1, 0)
    private val lastTelemetryRefreshMs = AtomicLong(0L)
    private val telemetryRefreshInFlight = AtomicBoolean(false)
    private var cachedBatteryManager: BatteryManager? = null
    private var cachedPowerManager: PowerManager? = null
    private val batteryIntentFilter = IntentFilter(Intent.ACTION_BATTERY_CHANGED)

    fun isGamepadSource(source: Int): Boolean {
        return (source and InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD ||
            (source and InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
    }

    /**
     * Returns the device's human-readable name on the FIRST event seen for `deviceId`, and `""`
     * thereafter. Rust caches the name on first insert and `android_jni.c` skips `GetStringUTFChars`
     * for empty strings, eliminating per-event Binder lookups and JNI string churn at 125-250 Hz.
     */
    fun deviceNameOnce(deviceId: Int, event: InputEvent): String {
        if (deviceId <= 0) return ""
        return if (seenDeviceIds.add(deviceId)) {
            event.device?.name ?: ""
        } else {
            ""
        }
    }

    @Synchronized
    fun acquireLowLatencyLocks(context: Context) {
        val appCtx = context.applicationContext
        try {
            val wm = appCtx.getSystemService(Context.WIFI_SERVICE) as? WifiManager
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
            val pm = appCtx.getSystemService(Context.POWER_SERVICE) as? PowerManager
            if (pm != null && wakeLock == null) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "xStream:StreamingWake").apply {
                    setReferenceCounted(false)
                    acquire()
                }
            }
        } catch (_: Throwable) {
        }
    }

    @Synchronized
    fun releaseLowLatencyLocks() {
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

    /**
     * Non-blocking rumble dispatch: coalesces rapid Xbox vibration packets and executes the
     * Android `VibratorManager` Binder IPC on `xstream-quest-io` so the render/input loop never stalls.
     */
    fun rumble(left: Float, right: Float, durationMs: Int) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        synchronized(rumbleLock) {
            pendingRumbleValid = true
            pendingRumbleStop = false
            pendingRumbleLeft = left
            pendingRumbleRight = right
            pendingRumbleDurMs = durationMs
        }
        scheduleRumbleDrain()
    }

    fun stopRumble() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        synchronized(rumbleLock) {
            pendingRumbleValid = true
            pendingRumbleStop = true
            pendingRumbleLeft = 0f
            pendingRumbleRight = 0f
            pendingRumbleDurMs = 0
        }
        scheduleRumbleDrain()
    }

    private fun scheduleRumbleDrain() {
        if (!rumbleTaskScheduled.compareAndSet(false, true)) return
        ioExec.execute {
            while (true) {
                var stop: Boolean
                var left: Float
                var right: Float
                var durMs: Int
                synchronized(rumbleLock) {
                    if (!pendingRumbleValid) {
                        rumbleTaskScheduled.set(false)
                        // Re-check in case a producer wrote right before clearing the flag.
                        if (!pendingRumbleValid || !rumbleTaskScheduled.compareAndSet(false, true)) {
                            return@execute
                        }
                    }
                    pendingRumbleValid = false
                    stop = pendingRumbleStop
                    left = pendingRumbleLeft
                    right = pendingRumbleRight
                    durMs = pendingRumbleDurMs
                }
                if (stop) {
                    executeStopRumbleOnIo()
                } else {
                    executeRumbleOnIo(left, right, durMs)
                }
            }
        }
    }

    private fun executeRumbleOnIo(left: Float, right: Float, durationMs: Int) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        val vm = ensureRumbleManagerOnIo() ?: return
        val ids = cachedRumbleIds
        if (ids.isEmpty()) return

        val dur = durationMs.coerceIn(14, 2500).toLong()
        val lAmp = (left.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
        val rAmp = (right.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
        if (lAmp == 0 && rAmp == 0) {
            try {
                vm.cancel()
            } catch (_: Throwable) {
                invalidateRumbleCacheOnIo()
            }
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
            invalidateRumbleCacheOnIo()
        }
    }

    private fun executeStopRumbleOnIo() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return
        val vm = cachedRumbleVm
        if (vm != null) {
            try {
                vm.cancel()
                return
            } catch (_: Throwable) {
                invalidateRumbleCacheOnIo()
            }
        }
        // Fallback only if no cached controller existed yet.
        try {
            val curId = activeGamepadDeviceId
            if (curId > 0) {
                val dev = InputDevice.getDevice(curId)
                if (dev != null && dev.vibratorManager.vibratorIds.isNotEmpty()) {
                    dev.vibratorManager.cancel()
                }
            }
        } catch (_: Throwable) {
        }
    }

    private fun invalidateRumbleCacheOnIo() {
        cachedRumbleDevId = -1
        cachedRumbleVm = null
        cachedRumbleIds = IntArray(0)
    }

    private fun ensureRumbleManagerOnIo(): VibratorManager? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
        val curId = activeGamepadDeviceId
        val existingVm = cachedRumbleVm
        if (existingVm != null && cachedRumbleIds.isNotEmpty() && (curId <= 0 || curId == cachedRumbleDevId)) {
            return existingVm
        }
        if (curId > 0) {
            val dev = InputDevice.getDevice(curId)
            if (dev != null) {
                val vm = dev.vibratorManager
                val ids = vm.vibratorIds
                if (ids.isNotEmpty()) {
                    cachedRumbleDevId = curId
                    cachedRumbleVm = vm
                    cachedRumbleIds = ids
                    return vm
                }
            }
        }
        for (id in InputDevice.getDeviceIds()) {
            val dev = InputDevice.getDevice(id) ?: continue
            if (isGamepadSource(dev.sources)) {
                val vm = dev.vibratorManager
                val ids = vm.vibratorIds
                if (ids.isNotEmpty()) {
                    cachedRumbleDevId = id
                    cachedRumbleVm = vm
                    cachedRumbleIds = ids
                    return vm
                }
            }
        }
        invalidateRumbleCacheOnIo()
        return null
    }

    /**
     * Returns the latest cached Quest 3 battery wattage (mW), charging flag, battery percentage,
     * and Android thermal status (`[milliwatts, charging, batteryPct, thermalStatus]`) with ZERO
     * Binder IPCs on the caller's thread, triggering an asynchronous refresh at most once per second.
     */
    fun readPowerTelemetry(context: Context): IntArray {
        val now = SystemClock.elapsedRealtime()
        val last = lastTelemetryRefreshMs.get()
        if (now - last >= 1000L && telemetryRefreshInFlight.compareAndSet(false, true)) {
            val appCtx = context.applicationContext
            ioExec.execute {
                try {
                    cachedTelemetry = pollPowerTelemetryOnIo(appCtx)
                    lastTelemetryRefreshMs.set(SystemClock.elapsedRealtime())
                } catch (_: Throwable) {
                } finally {
                    telemetryRefreshInFlight.set(false)
                }
            }
        }
        return cachedTelemetry
    }

    private fun pollPowerTelemetryOnIo(appCtx: Context): IntArray {
        var milliwatts = -1
        var charging = 0
        var batteryPct = -1
        var thermalStatus = 0

        try {
            val bm = cachedBatteryManager
                ?: (appCtx.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager)?.also {
                    cachedBatteryManager = it
                }
            val intent = appCtx.registerReceiver(null, batteryIntentFilter)
            val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
            if (status == BatteryManager.BATTERY_STATUS_CHARGING ||
                status == BatteryManager.BATTERY_STATUS_FULL
            ) {
                charging = 1
            }
            val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
            val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
            if (level >= 0 && scale > 0) {
                batteryPct = ((level * 100f) / scale).roundToInt().coerceIn(0, 100)
            }
            val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
            if (bm != null && voltageMv > 0) {
                var currentUa = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                if (currentUa == Int.MIN_VALUE || currentUa == 0) {
                    currentUa = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE)
                }
                if (currentUa != Int.MIN_VALUE && currentUa != 0) {
                    val amps = if (abs(currentUa) > 10_000) {
                        abs(currentUa) / 1_000_000.0
                    } else {
                        abs(currentUa) / 1_000.0
                    }
                    val volts = if (voltageMv > 100_000) voltageMv / 1_000_000.0 else voltageMv / 1_000.0
                    val mw = (amps * volts * 1_000.0).roundToInt()
                    if (mw in 200..60_000) {
                        milliwatts = mw
                    }
                }
            }
        } catch (_: Throwable) {
        }

        try {
            val pm = cachedPowerManager
                ?: (appCtx.getSystemService(Context.POWER_SERVICE) as? PowerManager)?.also {
                    cachedPowerManager = it
                }
            if (pm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                thermalStatus = pm.currentThermalStatus
            }
        } catch (_: Throwable) {
        }

        return intArrayOf(milliwatts, charging, batteryPct, thermalStatus)
    }

    fun extractGamepadAxes(event: MotionEvent, out: FloatArray) {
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
        out[0] = lx
        out[1] = ly
        out[2] = rx
        out[3] = ry
        out[4] = lt
        out[5] = rt
        out[6] = hatX
        out[7] = hatY
    }
}
