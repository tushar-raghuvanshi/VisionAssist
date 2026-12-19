package com.njbeats2008.visionassist

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import androidx.core.content.ContextCompat
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

data class SpatialCue(
    val distanceMeters: Float,
    val azimuthDeg: Float, // negative = left, 0 = ahead, positive = right
    val urgency: HazardUrgency,
    val isOverhead: Boolean,
    val isApproachingFast: Boolean,
    val timestampMs: Long = SystemClock.elapsedRealtime(),
)

/**
 * Real-time directional stereo sonar (ILD + ITD) and distance-coded haptics.
 * Uses a persistent 24 kHz stereo AudioTrack while Navigation is active to eliminate
 * clicks and Bluetooth A2DP wake-up clipping, and pauses cleanly when inactive.
 */
class SpatialFeedbackEngine(
    context: Context,
    private val onFallbackHaptic: (strong: Boolean) -> Unit,
) {
    companion object {
        private const val SAMPLE_RATE = 24000
        private const val CHUNK_FRAMES = 480 // 20 ms per audio write
        private const val MAX_ITD_SAMPLES = 11 // ~0.46 ms interaural time difference
        private const val CUE_STALE_MS = 900L
        private const val TWO_PI = 2.0 * PI
    }

    private val appContext = context.applicationContext
    private val vibrator: Vibrator? = try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vm = appContext.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
            vm?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            appContext.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        }
    } catch (_: Exception) {
        null
    }

    @Volatile private var isReleased = false
    @Volatile private var isActive = false
    @Volatile private var isSonarEnabled = true
    @Volatile private var isTtsSpeaking = false
    @Volatile private var currentCue: SpatialCue? = null

    private val wakeLockObj = Object()
    private val workerThread = Thread({ runAudioLoop() }, "VisionAssist-SpatialSonar").apply {
        isDaemon = true
        start()
    }

    // Reusable zero-GC synthesis buffers (accessed only on workerThread)
    private val monoPulse = FloatArray(SAMPLE_RATE / 5) // up to 200 ms
    private val stereoChunk = ShortArray(CHUNK_FRAMES * 2)
    private var activePulseLen = 0
    private var activePulsePos = 0
    private var activeGainL = 0f
    private var activeGainR = 0f
    private var activeItdSamples = 0
    private var lastPulseMs = 0L
    private var lastHapticMs = 0L

    fun setActive(active: Boolean) {
        isActive = active
        if (!active) {
            currentCue = null
        }
        synchronized(wakeLockObj) { wakeLockObj.notifyAll() }
    }

    fun setSonarEnabled(enabled: Boolean) {
        isSonarEnabled = enabled
        if (!enabled) {
            currentCue = null
        }
        synchronized(wakeLockObj) { wakeLockObj.notifyAll() }
    }

    fun setTtsSpeaking(speaking: Boolean) {
        isTtsSpeaking = speaking
    }

    fun updateCue(cue: SpatialCue?) {
        currentCue = cue
    }

    fun release() {
        isReleased = true
        isActive = false
        currentCue = null
        synchronized(wakeLockObj) { wakeLockObj.notifyAll() }
        try {
            workerThread.join(300L)
        } catch (_: InterruptedException) {
        }
    }

    private fun runAudioLoop() {
        var track: AudioTrack? = null
        try {
            val minBufBytes = AudioTrack.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_OUT_STEREO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(CHUNK_FRAMES * 4)
            val bufBytes = max(minBufBytes, CHUNK_FRAMES * 4 * 3)

            track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                        .build()
                )
                .setBufferSizeInBytes(bufBytes)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()

            var trackPlaying = false

            while (!isReleased) {
                val shouldStream = isActive && isSonarEnabled
                if (!shouldStream) {
                    if (trackPlaying) {
                        try {
                            track.pause()
                            track.flush()
                        } catch (_: Exception) {
                        }
                        trackPlaying = false
                        activePulseLen = 0
                        activePulsePos = 0
                    }
                    synchronized(wakeLockObj) {
                        if (!isReleased && !(isActive && isSonarEnabled)) {
                            try {
                                wakeLockObj.wait(250L)
                            } catch (_: InterruptedException) {
                            }
                        }
                    }
                    continue
                }

                if (!trackPlaying) {
                    track.play()
                    trackPlaying = true
                    lastPulseMs = 0L
                }

                val now = SystemClock.elapsedRealtime()
                val cue = currentCue
                if (cue != null && (now - cue.timestampMs) <= CUE_STALE_MS) {
                    val intervalMs = computePulseIntervalMs(cue)
                    if (intervalMs > 0L && activePulsePos >= activePulseLen && (now - lastPulseMs) >= intervalMs) {
                        lastPulseMs = now
                        preparePulse(cue)
                        triggerDistanceHaptic(cue, now)
                    }
                }

                renderNextStereoChunk()
                track.write(stereoChunk, 0, stereoChunk.size, AudioTrack.WRITE_BLOCKING)
            }
        } catch (e: Exception) {
            Log.w("VisionAssist", "SpatialFeedbackEngine stopped: ${e.message}")
        } finally {
            try {
                track?.pause()
                track?.flush()
                track?.release()
            } catch (_: Exception) {
            }
        }
    }

    /** Maps continuous distance and threat speed to parking-sensor pulse interval (ms). */
    private fun computePulseIntervalMs(cue: SpatialCue): Long {
        val d = cue.distanceMeters
        val baseMs = when (cue.urgency) {
            HazardUrgency.CRITICAL -> {
                val t = ((d - 0.65f) / 0.70f).coerceIn(0f, 1f)
                (170f + t * 120f).roundToInt().toLong()
            }
            HazardUrgency.WARNING -> {
                val t = ((d - 1.30f) / 1.40f).coerceIn(0f, 1f)
                (310f + t * 540f).roundToInt().toLong()
            }
            HazardUrgency.INFO -> {
                if (cue.isApproachingFast && d <= 3.6f) 650L else return -1L
            }
        }
        return if (cue.isApproachingFast) max(160L, (baseMs * 0.75f).roundToInt().toLong()) else baseMs
    }

    /** Synthesizes a soft, anti-click harmonic ping with equal-power stereo panning + ITD. */
    private fun preparePulse(cue: SpatialCue) {
        val pan = (cue.azimuthDeg / 36f).coerceIn(-1f, 1f)
        val angle = (pan + 1f) * (PI * 0.25)
        val duck = if (isTtsSpeaking) 0.35f else 1.0f
        val baseAmp = when (cue.urgency) {
            HazardUrgency.CRITICAL -> 0.58f
            HazardUrgency.WARNING -> 0.42f
            HazardUrgency.INFO -> 0.30f
        } * duck

        activeGainL = max(0.14f, cos(angle).toFloat()) * baseAmp
        activeGainR = max(0.14f, sin(angle).toFloat()) * baseAmp
        activeItdSamples = (pan * MAX_ITD_SAMPLES).roundToInt()

        activePulseLen = when {
            cue.isOverhead -> synthesizeOverheadChirp()
            cue.urgency == HazardUrgency.CRITICAL -> synthesizeCriticalDoublePing()
            else -> {
                val freq = if (abs(cue.azimuthDeg) > 16f) 480.0 else 640.0
                synthesizeSinglePing(freqHz = freq, durationMs = 56)
            }
        }
        activePulsePos = 0
    }

    private fun synthesizeSinglePing(freqHz: Double, durationMs: Int): Int {
        val len = min(monoPulse.size, (SAMPLE_RATE * durationMs) / 1000)
        val attackSamples = max(1, (SAMPLE_RATE * 6) / 1000)
        val releaseSamples = max(1, (SAMPLE_RATE * 14) / 1000)
        for (i in 0 until len) {
            val t = i.toDouble() / SAMPLE_RATE
            val wave = 0.78 * sin(TWO_PI * freqHz * t) + 0.22 * sin(TWO_PI * (2.0 * freqHz) * t)
            var env = exp(-48.0 * t)
            if (i < attackSamples) {
                env *= 0.5 * (1.0 - cos(PI * i / attackSamples))
            }
            val rem = len - 1 - i
            if (rem < releaseSamples) {
                env *= 0.5 * (1.0 - cos(PI * rem / releaseSamples))
            }
            monoPulse[i] = (wave * env).toFloat()
        }
        return len
    }

    private fun synthesizeCriticalDoublePing(): Int {
        val pulseLen = (SAMPLE_RATE * 40) / 1000
        val gapLen = (SAMPLE_RATE * 24) / 1000
        val totalLen = min(monoPulse.size, pulseLen * 2 + gapLen)
        val attack = max(1, (SAMPLE_RATE * 5) / 1000)
        val release = max(1, (SAMPLE_RATE * 10) / 1000)
        val freq = 880.0

        for (i in 0 until totalLen) {
            val localIdx = when {
                i < pulseLen -> i
                i >= pulseLen + gapLen -> i - (pulseLen + gapLen)
                else -> -1
            }
            if (localIdx < 0) {
                monoPulse[i] = 0f
                continue
            }
            val t = localIdx.toDouble() / SAMPLE_RATE
            val wave = 0.80 * sin(TWO_PI * freq * t) + 0.20 * sin(TWO_PI * (1.5 * freq) * t)
            var env = exp(-40.0 * t)
            if (localIdx < attack) env *= 0.5 * (1.0 - cos(PI * localIdx / attack))
            val rem = pulseLen - 1 - localIdx
            if (rem < release) env *= 0.5 * (1.0 - cos(PI * rem / release))
            monoPulse[i] = (wave * env).toFloat()
        }
        return totalLen
    }

    private fun synthesizeOverheadChirp(): Int {
        val len = min(monoPulse.size, (SAMPLE_RATE * 72) / 1000)
        val attack = max(1, (SAMPLE_RATE * 6) / 1000)
        val release = max(1, (SAMPLE_RATE * 14) / 1000)
        val fStart = 620.0
        val fEnd = 1040.0
        val durSec = len.toDouble() / SAMPLE_RATE
        val chirpRate = (fEnd - fStart) / durSec

        for (i in 0 until len) {
            val t = i.toDouble() / SAMPLE_RATE
            val phase = TWO_PI * (fStart * t + 0.5 * chirpRate * t * t)
            var env = 1.0
            if (i < attack) env *= 0.5 * (1.0 - cos(PI * i / attack))
            val rem = len - 1 - i
            if (rem < release) env *= 0.5 * (1.0 - cos(PI * rem / release))
            monoPulse[i] = (sin(phase) * env).toFloat()
        }
        return len
    }

    private fun renderNextStereoChunk() {
        val totalWithTail = activePulseLen + abs(activeItdSamples)
        if (activePulseLen == 0 || activePulsePos >= totalWithTail) {
            stereoChunk.fill(0)
            activePulseLen = 0
            activePulsePos = 0
            return
        }

        val itd = activeItdSamples
        for (i in 0 until CHUNK_FRAMES) {
            val idx = activePulsePos + i
            val idxL = if (itd > 0) idx - itd else idx
            val idxR = if (itd < 0) idx + itd else idx

            val sL = if (idxL in 0 until activePulseLen) monoPulse[idxL] * activeGainL else 0f
            val sR = if (idxR in 0 until activePulseLen) monoPulse[idxR] * activeGainR else 0f

            stereoChunk[i * 2] = (sL * 32767f).roundToInt().coerceIn(-32767, 32767).toShort()
            stereoChunk[i * 2 + 1] = (sR * 32767f).roundToInt().coerceIn(-32767, 32767).toShort()
        }
        activePulsePos += CHUNK_FRAMES
    }

    private fun triggerDistanceHaptic(cue: SpatialCue, nowMs: Long) {
        val strong = cue.urgency == HazardUrgency.CRITICAL
        if (!strong && cue.distanceMeters > 1.85f) return

        val minHapticGap = if (strong) 240L else 550L
        if (nowMs - lastHapticMs < minHapticGap) return
        lastHapticMs = nowMs

        val hasVibratePerm = ContextCompat.checkSelfPermission(
            appContext,
            Manifest.permission.VIBRATE,
        ) == PackageManager.PERMISSION_GRANTED

        val vib = vibrator
        if (hasVibratePerm && vib != null && vib.hasVibrator()) {
            try {
                val durationMs = if (strong) 55L else 24L
                val amplitude = if (strong) 230 else 110
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    vib.vibrate(VibrationEffect.createOneShot(durationMs, amplitude))
                } else {
                    @Suppress("DEPRECATION")
                    vib.vibrate(durationMs)
                }
                return
            } catch (_: SecurityException) {
            } catch (_: Exception) {
            }
        }
        onFallbackHaptic(strong)
    }
}