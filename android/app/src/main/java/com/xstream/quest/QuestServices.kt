package com.xstream.quest

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.CombinedVibration
import android.os.PowerManager
import android.os.VibrationEffect
import android.view.InputDevice
import android.view.MotionEvent
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Shared Meta Quest 3 platform helpers used by both the 2D panel (`XStreamActivity`)
 * and immersive OpenXR (`XStreamXrActivity`) activities in our Hybrid app.
 */
object QuestServices {
    @Volatile
    var activeGamepadDeviceId: Int = -1

    private var wifiLock: WifiManager.WifiLock? = null
    private var wakeLock: PowerManager.WakeLock? = null

    fun isGamepadSource(source: Int): Boolean {
        return (source and InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD ||
            (source and InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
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

    fun rumble(left: Float, right: Float, durationMs: Int) {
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

    fun stopRumble() {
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
        val curId = activeGamepadDeviceId
        if (curId > 0) {
            val dev = InputDevice.getDevice(curId)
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

    /**
     * Reads live Quest 3 battery wattage (mW), charging flag, battery percentage, and Android
     * thermal headroom status (`0=COOL, 1=LIGHT, 2=WARM, 3=HOT, 4+=CRIT`).
     * Returns `[milliwatts, charging (0/1), batteryPct (-1 if unknown), thermalStatus]`.
     */
    fun readPowerTelemetry(context: Context): IntArray {
        val appCtx = context.applicationContext
        var milliwatts = -1
        var charging = 0
        var batteryPct = -1
        var thermalStatus = 0

        try {
            val bm = appCtx.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
            val intent = appCtx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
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
                // BATTERY_PROPERTY_CURRENT_NOW is in microamperes (µA) on Android/Quest 3.
                var currentUa = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                if (currentUa == Int.MIN_VALUE || currentUa == 0) {
                    currentUa = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE)
                }
                if (currentUa != Int.MIN_VALUE && currentUa != 0) {
                    // Some kernels report mA instead of µA; Quest 3 reports µA (~1_500_000 for 6W).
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
            val pm = appCtx.getSystemService(Context.POWER_SERVICE) as? PowerManager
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
