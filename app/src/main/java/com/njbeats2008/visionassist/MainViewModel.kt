package com.njbeats2008.visionassist

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

enum class AppMode { HOME, NAVIGATION, READER }
enum class ThinkMode { AUTO, ON, OFF }

private data class NavCooldownEntry(
    val timestampMs: Long,
    val lastDistanceMeters: Float,
    val lastUrgency: HazardUrgency,
)

private data class ParsedDateCandidate(
    val normalizedText: String,
    val sortKey: Int, // YYYY * 10000 + MM * 100 + DD
    val explicitRole: String?, // "MFG", "EXP", or null
    val rawLine: String,
)

private data class StampAnalysis(
    val summaryForLlm: String,
    val hasAnyDate: Boolean,
    val hasAnyNumber: Boolean,
)

private class PreparedCapture(
    val fullImageBytes: ByteArray,
    val smartCropImageBytes: ByteArray?,
    val labelZoomImageBytes: ByteArray?,
    val sizeTaggedOcrHints: String,
    val labelZoomOcrHints: String,
    val stampAnalysis: StampAnalysis,
    val ocrMs: Long,
    val labelZoomMs: Long,
    val orientationDeg: Int,
    val usedFallbackStream: Boolean,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val llmManager = LlmManager()
    private val ocrEngine = PpOcrEngine()
    private val navEngine = NavigationEngine()

    private val spatialFeedback = SpatialFeedbackEngine(application) { strong ->
        viewModelScope.launch(Dispatchers.Main.immediate) {
            if (strong) criticalAlertTick++ else gentleHapticTick++
        }
    }

    private var tts: TextToSpeech? = null
    private var ttsReady = false

    // Strict TTS speech-completion state + automatic sonar ducking
    private val isTtsSpeaking = AtomicBoolean(false)
    @Volatile private var activeSpeechIsCritical = false
    @Volatile private var lastTtsStartMs = 0L
    @Volatile private var lastTtsEndMs = 0L
    @Volatile private var isActivityForeground = true

    @Volatile private var pendingCapture: CompletableDeferred<PreparedCapture>? = null
    @Volatile private var activePhotoOcrContext: String = ""

    private val latestFrameLock = Any()
    private var latestStreamBitmap: Bitmap? = null
    private var lastStreamCopyMs = 0L

    // Background stream throttling & track-aware cooldowns
    @Volatile private var isListeningForVoice = false
    private val isStreamBusy = AtomicBoolean(false)
    @Volatile private var lastStreamProcessMs = 0L
    private val recentSpokenSigns = LinkedHashMap<String, Long>()
    @Volatile private var lastPendingFastKey: String? = null
    private val recentSpokenTracks = LinkedHashMap<Int, NavCooldownEntry>()
    private val recentSpokenLabels = LinkedHashMap<String, NavCooldownEntry>()
    @Volatile private var latestNavSnapshot: NavFrameResult? = null

    var appMode by mutableStateOf(AppMode.HOME)
        private set
    var statusText by mutableStateOf("Starting up...")
        private set
    var navHeadline by mutableStateOf("Point phone ahead to scan path")
        private set
    var navTelemetry by mutableStateOf("L: --  |  C: --  |  R: --")
        private set
    var isNavPaused by mutableStateOf(false)
        private set
    var isSonarEnabled by mutableStateOf(true)
        private set
    var isNavReady by mutableStateOf(false)
        private set
    var navBackend by mutableStateOf("")
        private set
    var criticalAlertTick by mutableIntStateOf(0)
        private set
    var gentleHapticTick by mutableIntStateOf(0)
        private set
    var isFastOcrEnabled by mutableStateOf(false)
        private set
    var fastOcrText by mutableStateOf("Fast OCR: Off")
        private set
    var thinkMode by mutableStateOf(ThinkMode.AUTO)
        private set
    var activeBackend by mutableStateOf("")
        private set
    var ocrBackend by mutableStateOf("")
        private set
    var isModelReady by mutableStateOf(false)
        private set
    var isThinking by mutableStateOf(false)
        private set
    var hasActivePhoto by mutableStateOf(false)
        private set

    init {
        tts = TextToSpeech(application) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val defaultLocale = Locale.getDefault()
                val preferredLocale = if (defaultLocale.language == "en") defaultLocale else Locale.US
                val result = tts?.setLanguage(preferredLocale)
                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    tts?.language = Locale.US
                }
                tts?.setSpeechRate(1.05f)
                tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) {
                        isTtsSpeaking.set(true)
                        spatialFeedback.setTtsSpeaking(true)
                        lastTtsStartMs = SystemClock.elapsedRealtime()
                    }

                    override fun onDone(utteranceId: String?) {
                        isTtsSpeaking.set(false)
                        activeSpeechIsCritical = false
                        spatialFeedback.setTtsSpeaking(false)
                        lastTtsEndMs = SystemClock.elapsedRealtime()
                    }

                    @Deprecated("Deprecated in Java")
                    override fun onError(utteranceId: String?) {
                        isTtsSpeaking.set(false)
                        activeSpeechIsCritical = false
                        spatialFeedback.setTtsSpeaking(false)
                        lastTtsEndMs = SystemClock.elapsedRealtime()
                    }

                    override fun onError(utteranceId: String?, errorCode: Int) {
                        isTtsSpeaking.set(false)
                        activeSpeechIsCritical = false
                        spatialFeedback.setTtsSpeaking(false)
                        lastTtsEndMs = SystemClock.elapsedRealtime()
                    }
                })
                ttsReady = true
            }
        }
        loadModels()
    }

    private fun loadModels() {
        viewModelScope.launch {
            val app = getApplication<Application>()
            val llmFile = File(app.filesDir, "model.litertlm")
            val detFile = File(app.filesDir, "ppocr_det_fp16.tflite")
            val recFile = File(app.filesDir, "ppocr_rec_fp16.tflite")
            val dictFile = File(app.filesDir, "ppocrv5_dict.txt")
            val yoloDetFile = File(app.filesDir, "yolo26n.tflite")
            val yoloDepthFile = File(app.filesDir, "yolo26n-depth.tflite")

            val missingCore = listOf(llmFile, detFile, recFile, dictFile).filterNot { it.exists() }
            if (missingCore.isNotEmpty()) {
                statusText = "Missing model file(s):\n${missingCore.joinToString("\n") { it.name }}"
                return@launch
            }

            statusText = "Loading PP-OCRv5, YOLO26 & Gemma 4 E2B..."
            try {
                ocrBackend = ocrEngine.initialize(
                    detPath = detFile.absolutePath,
                    recPath = recFile.absolutePath,
                    dictPath = dictFile.absolutePath,
                )

                if (yoloDetFile.exists() && yoloDepthFile.exists()) {
                    try {
                        navBackend = navEngine.initialize(
                            detPath = yoloDetFile.absolutePath,
                            depthPath = yoloDepthFile.absolutePath,
                        )
                        isNavReady = true
                    } catch (e: Exception) {
                        Log.w("VisionAssist", "YOLO26 nav init failed: ${e.message}")
                        isNavReady = false
                    }
                } else {
                    isNavReady = false
                }

                val initResult = llmManager.initialize(
                    modelPath = llmFile.absolutePath,
                    cacheDir = app.cacheDir.absolutePath,
                )
                activeBackend = initResult.backendLabel
                isModelReady = true

                val navPart = if (isNavReady) " | Nav: YOLO26 $navBackend" else " | Nav: Missing"
                val diagLine = initResult.gpuDiagnostic?.let { "\nNote: $it" }.orEmpty()
                statusText = "Ready (VLM: $activeBackend | OCR: $ocrBackend$navPart).$diagLine"
                speak(
                    if (isNavReady) {
                        "Ready. Volume Up for navigation, Volume Down for reader."
                    } else {
                        "Ready. Press Volume Down for reader mode."
                    },
                    flush = true,
                )
            } catch (e: Exception) {
                Log.e("VisionAssist", "Init failed", e)
                statusText = "Failed to load models:\n${e.message}"
            }
        }
    }

    private fun syncSonarActiveState() {
        val shouldRun = isActivityForeground && appMode == AppMode.NAVIGATION && !isNavPaused && isNavReady
        spatialFeedback.setActive(shouldRun)
    }

    fun setActivityForeground(foreground: Boolean) {
        isActivityForeground = foreground
        syncSonarActiveState()
    }

    fun enterNavigationMode() {
        if (!isModelReady) return
        if (!isNavReady) {
            speak("Navigation models are not loaded.", flush = true)
            return
        }
        cancelPendingCapture()
        stopTtsCleanly()
        tts?.setSpeechRate(1.30f)
        navEngine.resetTemporalState()
        synchronized(recentSpokenTracks) {
            recentSpokenTracks.clear()
            recentSpokenLabels.clear()
        }
        latestNavSnapshot = null
        lastTtsEndMs = 0L
        isNavPaused = false
        navHeadline = "Scanning path ahead..."
        navTelemetry = "L: --  |  C: --  |  R: --"
        appMode = AppMode.NAVIGATION
        syncSonarActiveState()
        speak("Navigation on.", flush = true)
    }

    fun enterReaderMode() {
        if (!isModelReady) return
        stopTtsCleanly()
        tts?.setSpeechRate(1.05f)
        navEngine.resetTemporalState()
        isNavPaused = false
        appMode = AppMode.READER
        syncSonarActiveState()
        if (statusText.startsWith("Ready") || statusText.startsWith("Starting")) {
            statusText = "Reader ready.\nPress Volume Down to capture and ask."
        }
        speak("Reader mode.", flush = true)
    }

    fun returnToHome() {
        cancelPendingCapture()
        stopTtsCleanly()
        tts?.setSpeechRate(1.05f)
        navEngine.resetTemporalState()
        appMode = AppMode.HOME
        syncSonarActiveState()
        speak("Home. Volume Up for navigation, Volume Down for reader.", flush = true)
    }

    fun toggleNavPause() {
        if (appMode != AppMode.NAVIGATION) return
        isNavPaused = !isNavPaused
        syncSonarActiveState()
        if (isNavPaused) {
            stopTtsCleanly()
            navHeadline = "Navigation paused"
            speak("Paused.", flush = true)
        } else {
            navEngine.resetTemporalState()
            synchronized(recentSpokenTracks) {
                recentSpokenTracks.clear()
                recentSpokenLabels.clear()
            }
            lastTtsEndMs = 0L
            navHeadline = "Scanning path ahead..."
            speak("Resumed.", flush = true)
        }
    }

    fun toggleSpatialSonar() {
        isSonarEnabled = !isSonarEnabled
        spatialFeedback.setSonarEnabled(isSonarEnabled)
        speak(if (isSonarEnabled) "Spatial sonar on." else "Spatial sonar off.", flush = true)
    }

    fun updateScreenGravity(gx: Float, gy: Float, gz: Float) {
        navEngine.updateScreenGravity(gx, gy, gz)
    }

    fun updateCameraIntrinsics(focalMm: Float, sensorLongMm: Float, sensorShortMm: Float) {
        navEngine.updateCameraIntrinsics(focalMm, sensorLongMm, sensorShortMm)
    }

    /** Speaks a concise on-demand spatial readout of path clearance and nearest tracked obstacle. */
    fun announceSurroundingsNow() {
        if (appMode != AppMode.NAVIGATION) return
        val snap = latestNavSnapshot
        if (snap == null) {
            speak("Still scanning.", flush = true)
            return
        }
        val hazard = snap.primaryHazard
        val phrase = if (hazard != null) {
            val labelCap = hazard.label.replaceFirstChar { it.titlecase(Locale.US) }
            val escape = snap.suggestedEscape?.let { ", $it" }.orEmpty()
            "$labelCap ${hazard.zone.spoken}, ${formatMetersSpoken(hazard.distanceMeters)}$escape."
        } else if (snap.centerClearanceMeters.isFinite()) {
            "Path clear, ${formatMetersSpoken(snap.centerClearanceMeters)}."
        } else {
            "Path clear ahead."
        }
        speak(phrase, flush = true, isCritical = false)
    }

    fun toggleFastOcrInReader() {
        isFastOcrEnabled = !isFastOcrEnabled
        lastPendingFastKey = null
        fastOcrText = if (isFastOcrEnabled) "Fast OCR: On" else "Fast OCR: Off"
        speak(if (isFastOcrEnabled) "Fast reading on." else "Fast reading off.", flush = true)
    }

    fun cycleThinkMode() {
        thinkMode = when (thinkMode) {
            ThinkMode.AUTO -> ThinkMode.ON
            ThinkMode.ON -> ThinkMode.OFF
            ThinkMode.OFF -> ThinkMode.AUTO
        }
        val spoken = when (thinkMode) {
            ThinkMode.AUTO -> "Thinking auto."
            ThinkMode.ON -> "Thinking on."
            ThinkMode.OFF -> "Thinking off."
        }
        speak(spoken, flush = true)
    }

    fun setVoiceListening(active: Boolean) {
        isListeningForVoice = active
        if (active) {
            lastPendingFastKey = null
            stopTtsCleanly()
        }
    }

    /** Continuous headless 720p stream: keeps 3A warm, caches fallback frame, and runs ONLY the active mode's engine. */
    fun onNavigationFrame(image: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        val mode = appMode
        val needFallbackSnapshot = (mode == AppMode.READER) && (now - lastStreamCopyMs >= 500L)

        val runNav = mode == AppMode.NAVIGATION &&
                isModelReady &&
                isNavReady &&
                !isNavPaused &&
                (now - lastStreamProcessMs >= 45L)

        val runFastOcr = mode == AppMode.READER &&
                isModelReady &&
                !isThinking &&
                !isListeningForVoice &&
                isFastOcrEnabled &&
                (now - lastStreamProcessMs >= 1200L)

        val shouldProcess = (runNav || runFastOcr) && isStreamBusy.compareAndSet(false, true)

        if (!needFallbackSnapshot && !shouldProcess) {
            image.close()
            return
        }

        val upright = try {
            image.use { proxy -> extractUprightBitmap(proxy) }
        } catch (e: Exception) {
            if (shouldProcess) isStreamBusy.set(false)
            return
        }

        if (needFallbackSnapshot) {
            lastStreamCopyMs = now
            val copyForFallback = upright.copy(Bitmap.Config.ARGB_8888, false)
            synchronized(latestFrameLock) {
                latestStreamBitmap?.recycle()
                latestStreamBitmap = copyForFallback
            }
        }

        if (shouldProcess) {
            lastStreamProcessMs = now
            viewModelScope.launch(Dispatchers.Default) {
                try {
                    if (runNav) {
                        val navResult = navEngine.analyzeFrame(upright)
                        if (appMode == AppMode.NAVIGATION && !isNavPaused) {
                            handleNavResult(navResult)
                        }
                    } else if (runFastOcr) {
                        val page = ocrEngine.recognizeFastSigns(upright)
                        if (page.lines.isEmpty()) {
                            lastPendingFastKey = null
                        } else if (appMode == AppMode.READER && !isListeningForVoice && !isThinking) {
                            handleFastOcrResult(page)
                        }
                    }
                } catch (e: Exception) {
                    Log.w("VisionAssist", "Stream processing error: ${e.message}")
                } finally {
                    upright.recycle()
                    isStreamBusy.set(false)
                }
            }
        } else {
            upright.recycle()
        }
    }

    private fun handleNavResult(result: NavFrameResult) {
        latestNavSnapshot = result
        if (result.phoneAimedOffHorizon) {
            spatialFeedback.updateCue(null)
            navHeadline = "Hold phone level ahead"
            navTelemetry = "Pitch: ${result.pitchDeg}° (paused while lowered)"
            return
        }

        val lStr = if (result.leftClearanceMeters.isFinite()) "${"%.1f".format(result.leftClearanceMeters)}m" else "--"
        val cStr = if (result.centerClearanceMeters.isFinite()) "${"%.1f".format(result.centerClearanceMeters)}m" else "--"
        val rStr = if (result.rightClearanceMeters.isFinite()) "${"%.1f".format(result.rightClearanceMeters)}m" else "--"
        val speedStr = if (result.closingSpeedMps > 0.25f) " | v:${"%.1f".format(result.closingSpeedMps)}" else ""
        val trkStr = if (result.trackedCount > 0) " | Trk:${result.trackedCount}" else ""
        navTelemetry = "L: $lStr  |  C: $cStr  |  R: $rStr\n[Det:${result.detMs}ms | Depth:${result.depthMs}ms | Pitch:${result.pitchDeg}° | Flr:${"%.1f".format(result.floorHeightMeters)}m$speedStr$trkStr]"

        val hazard = result.primaryHazard
        if (hazard == null) {
            spatialFeedback.updateCue(null)
            navHeadline = "Path clear ahead"
            return
        }

        // Feed continuous spatial sonar & distance-coded haptics every frame (< 20 ms reaction)
        spatialFeedback.updateCue(
            SpatialCue(
                distanceMeters = hazard.distanceMeters,
                azimuthDeg = hazard.azimuthDeg,
                urgency = hazard.urgency,
                isOverhead = hazard.isOverhead,
                isApproachingFast = hazard.isApproachingFast,
            )
        )

        val distStr = "%.1f".format(hazard.distanceMeters)
        val fastTag = if (hazard.isApproachingFast) " [FAST]" else ""
        val escapeSuffix = result.suggestedEscape?.let { " ($it)" }.orEmpty()
        navHeadline = "${hazard.label.replaceFirstChar { it.titlecase(Locale.US) }} ${hazard.zone.spoken} — ${distStr}m$fastTag$escapeSuffix"

        if (hazard.urgency == HazardUrgency.INFO) return

        val now = SystemClock.elapsedRealtime()
        val incomingCritical = hazard.urgency == HazardUrgency.CRITICAL
        val speakingNow = isCurrentlySpeaking(now)

        // Strict utterance arbitration: never cut off active speech unless CRITICAL overrides non-critical
        if (speakingNow) {
            if (!incomingCritical || activeSpeechIsCritical || (now - lastTtsStartMs < 250L)) {
                return
            }
        } else {
            val minGapAfterSpeechMs = if (incomingCritical) 650L else 1200L
            if (lastTtsEndMs > 0L && (now - lastTtsEndMs) < minGapAfterSpeechMs) {
                return
            }
        }

        // Track-ID aware TTS cooldown: announce once per tracked object, repeat only on escalation or major closure
        val labelKey = "${hazard.label}_${hazard.zone.name}"
        val sameTrackCooldownMs = if (incomingCritical) 2200L else 4500L
        val sameLabelCooldownMs = if (incomingCritical) 1800L else 3400L

        val shouldSpeak = synchronized(recentSpokenTracks) {
            recentSpokenTracks.entries.removeAll { now - it.value.timestampMs > 10000L }
            recentSpokenLabels.entries.removeAll { now - it.value.timestampMs > 10000L }

            val prevByTrack = recentSpokenTracks[hazard.trackId]
            val prevByLabel = recentSpokenLabels[labelKey]

            val escalated = prevByTrack != null &&
                    prevByTrack.lastUrgency != HazardUrgency.CRITICAL &&
                    incomingCritical
            val closedSignificantly = prevByTrack != null &&
                    (prevByTrack.lastDistanceMeters - hazard.distanceMeters) >= 0.70f &&
                    (now - prevByTrack.timestampMs) >= 1100L

            val trackReady = prevByTrack == null ||
                    escalated ||
                    closedSignificantly ||
                    (now - prevByTrack.timestampMs) >= sameTrackCooldownMs

            val labelReady = prevByLabel == null ||
                    escalated ||
                    (now - prevByLabel.timestampMs) >= sameLabelCooldownMs

            if (trackReady && labelReady) {
                val entry = NavCooldownEntry(now, hazard.distanceMeters, hazard.urgency)
                recentSpokenTracks[hazard.trackId] = entry
                recentSpokenLabels[labelKey] = entry
                true
            } else {
                false
            }
        }

        if (!shouldSpeak || appMode != AppMode.NAVIGATION || isNavPaused) return

        val labelCap = hazard.label.replaceFirstChar { it.titlecase(Locale.US) }
        val escapeCue = if (incomingCritical || hazard.distanceMeters <= 1.85f) {
            result.suggestedEscape?.let { ", $it" }.orEmpty()
        } else {
            ""
        }

        val phrase = when {
            incomingCritical && hazard.isApproachingFast ->
                "Watch out! Fast $labelCap ${hazard.zone.spoken}$escapeCue."
            incomingCritical ->
                "Stop! $labelCap ${hazard.zone.spoken}$escapeCue."
            hazard.isApproachingFast ->
                "Approaching $labelCap ${hazard.zone.spoken}, ${formatMetersSpoken(hazard.distanceMeters)}."
            else ->
                "$labelCap ${hazard.zone.spoken}, ${formatMetersSpoken(hazard.distanceMeters)}$escapeCue."
        }

        speak(phrase, flush = incomingCritical && speakingNow, isCritical = incomingCritical)
    }

    private fun isCurrentlySpeaking(nowMs: Long): Boolean {
        val engineSpeaking = try {
            tts?.isSpeaking == true
        } catch (_: Exception) {
            false
        }
        if (!isTtsSpeaking.get() && !engineSpeaking) return false
        if (nowMs - lastTtsStartMs > 2600L && !engineSpeaking) {
            isTtsSpeaking.set(false)
            activeSpeechIsCritical = false
            spatialFeedback.setTtsSpeaking(false)
            return false
        }
        return true
    }

    private fun formatMetersSpoken(meters: Float): String {
        return when {
            meters < 1.0f -> "1 meter"
            meters < 1.25f -> "1 meter"
            else -> "${"%.1f".format(meters)} meters"
        }
    }

    private fun handleFastOcrResult(page: OcrPageResult) {
        val topLines = page.lines.take(2)
        val candidate = topLines.joinToString(" ") { it.text }
        val key = candidate.lowercase(Locale.US).replace(Regex("[^a-z0-9]"), "")
        val avgConf = topLines.map { it.confidence }.average().toFloat()
        val confirmed = avgConf >= 0.90f || key == lastPendingFastKey
        lastPendingFastKey = key

        if (confirmed && key.length >= 3) {
            val ts = SystemClock.elapsedRealtime()
            val shouldSpeak = synchronized(recentSpokenSigns) {
                recentSpokenSigns.entries.removeAll { ts - it.value > 8000L }
                if (recentSpokenSigns[key] == null) {
                    recentSpokenSigns[key] = ts
                    true
                } else {
                    false
                }
            }
            if (shouldSpeak && appMode == AppMode.READER && !isListeningForVoice && !isThinking) {
                fastOcrText = "OCR: ${candidate.take(18)}"
                speak(candidate, flush = false)
            }
        }
    }

    // ===================== PHASE 1 FROZEN LOOP B (READER / VLM) =====================

    fun prepareHighResCapture(image: ImageProxy) {
        if (!isModelReady || isThinking) {
            image.close()
            return
        }

        val deferred = CompletableDeferred<PreparedCapture>()
        pendingCapture?.cancel()
        pendingCapture = deferred

        val capturedBitmap = try {
            image.use { proxy -> extractUprightBitmap(proxy) }
        } catch (e: Exception) {
            Log.e("VisionAssist", "High-res decode failed", e)
            deferred.completeExceptionally(e)
            return
        }

        viewModelScope.launch(Dispatchers.Default) {
            try {
                val prepared = processCaptureWithPpOcr(capturedBitmap)
                Log.d(
                    "VisionAssist",
                    "Prep done: OCR ${prepared.ocrMs}ms (labelZoom=${prepared.labelZoomMs}ms) | dates=${prepared.stampAnalysis.hasAnyDate}",
                )
                deferred.complete(prepared)
            } catch (e: Exception) {
                Log.e("VisionAssist", "High-res prep failed", e)
                deferred.completeExceptionally(e)
            }
        }
    }

    fun prepareFromLatestStreamFallback() {
        if (!isModelReady || isThinking) return
        val fallback = synchronized(latestFrameLock) {
            latestStreamBitmap?.copy(Bitmap.Config.ARGB_8888, false)
        } ?: return

        val deferred = CompletableDeferred<PreparedCapture>()
        pendingCapture?.cancel()
        pendingCapture = deferred

        viewModelScope.launch(Dispatchers.Default) {
            try {
                deferred.complete(processCaptureWithPpOcr(fallback, alreadyFallback = true))
            } catch (e: Exception) {
                deferred.completeExceptionally(e)
            }
        }
    }

    fun submitCapturedQuestion(spokenQuestion: String) {
        setVoiceListening(false)
        val question = spokenQuestion.trim().ifEmpty {
            "Identify what this is and read any important text."
        }
        val deferred = pendingCapture
        pendingCapture = null
        if (deferred == null) {
            statusText = "No frame captured yet. Please press Volume Down again."
            speak("No image captured. Please try again.", flush = true)
            return
        }

        viewModelScope.launch {
            isThinking = true
            hasActivePhoto = false
            val useThinking = shouldEnableThinking(question)
            statusText = "Question: \"$question\"\n${if (useThinking) "Analyzing & reasoning..." else "Analyzing..."}"
            speak("Checking.", flush = true)
            val startMs = SystemClock.elapsedRealtime()

            try {
                val capture = deferred.await()
                val labelLookup = isLabelLookupQuestion(question)
                val dateLookup = isDateLookupQuestion(question)
                val textReading = isTextReadingQuestion(question)

                val hasNoOcrEvidence = capture.sizeTaggedOcrHints.isBlank() && capture.labelZoomOcrHints.isBlank()
                if (labelLookup && hasNoOcrEvidence) {
                    val msg = "I cannot read any date or price text clearly from this angle. Please hold the item slightly closer or tilt it to reduce glare, and try again."
                    statusText = "$msg\n\n[SafetyGate: 0.2s | OCR: ${capture.ocrMs}ms]\nOCR: (none)"
                    speak(msg, flush = true)
                    return@launch
                }

                val wantsNameToo = question.lowercase(Locale.US).let {
                    it.contains("name") ||
                            it.contains("brand") ||
                            it.contains("which ") ||
                            it.contains("what product") ||
                            it.contains("what medicine") ||
                            it.contains("what item") ||
                            it.contains("tell me about")
                }
                val chosenImage: ByteArray
                val cropTag: String
                when {
                    labelLookup && !wantsNameToo && capture.labelZoomImageBytes != null -> {
                        chosenImage = capture.labelZoomImageBytes
                        cropTag = "LabelZoom"
                    }
                    (labelLookup || textReading) && capture.smartCropImageBytes != null -> {
                        chosenImage = capture.smartCropImageBytes
                        cropTag = "SmartCrop"
                    }
                    else -> {
                        chosenImage = capture.fullImageBytes
                        cropTag = "FullFrame"
                    }
                }

                val ocrSection = buildOcrPromptSection(
                    sizeTaggedOcr = capture.sizeTaggedOcrHints,
                    labelZoomOcr = capture.labelZoomOcrHints,
                    stampAnalysis = capture.stampAnalysis,
                    prioritizeLabelZoom = labelLookup,
                    isDateQuery = dateLookup,
                )
                activePhotoOcrContext = ocrSection.take(1000)

                val fullReply = StringBuilder()
                val sentenceBuffer = StringBuilder()
                var spokenFirstSentence = false
                var lastSpokenSentence = ""
                var thinkStartMs = 0L
                var thinkEndMs = 0L
                var thoughtChars = 0

                llmManager.startNewPhotoSessionStream(
                    imageBytes = chosenImage,
                    ocrSection = ocrSection,
                    userQuestion = question,
                    enableThinking = useThinking,
                ).collect { chunk ->
                    if (chunk.thoughtText.isNotEmpty()) {
                        val now = SystemClock.elapsedRealtime()
                        if (thinkStartMs == 0L) thinkStartMs = now
                        thinkEndMs = now
                        thoughtChars += chunk.thoughtText.length
                        if (fullReply.isEmpty()) {
                            statusText = "Question: \"$question\"\nReasoning..."
                        }
                    }

                    if (chunk.answerText.isNotEmpty()) {
                        fullReply.append(chunk.answerText)
                        sentenceBuffer.append(chunk.answerText)
                        statusText = stripCaptionFiller(fullReply.toString())

                        val completed = popCompletedSentence(sentenceBuffer)
                        if (completed != null) {
                            val toSpeak = if (!spokenFirstSentence) stripCaptionFiller(completed) else completed
                            if (toSpeak.isNotEmpty() && !toSpeak.equals(lastSpokenSentence, ignoreCase = true)) {
                                lastSpokenSentence = toSpeak
                                speak(toSpeak, flush = !spokenFirstSentence)
                                spokenFirstSentence = true
                            }
                        }
                    }
                }

                val remainingRaw = sentenceBuffer.toString().trim()
                if (remainingRaw.isNotEmpty()) {
                    val toSpeak = if (!spokenFirstSentence) stripCaptionFiller(remainingRaw) else remainingRaw
                    if (toSpeak.isNotEmpty() && !toSpeak.equals(lastSpokenSentence, ignoreCase = true)) {
                        speak(toSpeak, flush = !spokenFirstSentence)
                    }
                }

                val totalSec = (SystemClock.elapsedRealtime() - startMs) / 1000.0
                val thinkTag = if (thoughtChars > 0) {
                    val thinkSec = (thinkEndMs - thinkStartMs) / 1000.0
                    " | Think: ${"%.1f".format(thinkSec)}s"
                } else {
                    ""
                }
                val zoomMsTag = if (capture.labelZoomMs > 0L) " (+${capture.labelZoomMs}ms zoom)" else ""
                val srcTag = if (capture.usedFallbackStream) "Stream" else "HiRes"

                val previewSource = if (labelLookup && capture.labelZoomOcrHints.isNotBlank()) {
                    "ZoomOCR: ${capture.labelZoomOcrHints}"
                } else {
                    "OCR: ${capture.sizeTaggedOcrHints.ifBlank { "(none)" }}"
                }
                val ocrPreview = previewSource.replace("\n", " | ").take(200)
                val displayReply = stripCaptionFiller(fullReply.toString())

                hasActivePhoto = true
                statusText =
                    "$displayReply\n\n[$activeBackend | $srcTag-$cropTag: ${"%.1f".format(totalSec)}s$thinkTag | OCR: ${capture.ocrMs}ms$zoomMsTag]\n$ocrPreview"
            } catch (e: Exception) {
                Log.e("VisionAssist", "Vision inference failed", e)
                statusText = "Vision error:\n${e.message}"
                speak("Sorry, I could not analyze that.", flush = true)
            } finally {
                isThinking = false
            }
        }
    }

    fun cancelPendingCapture() {
        setVoiceListening(false)
        pendingCapture?.cancel()
        pendingCapture = null
    }

    fun askFollowUp(prompt: String) {
        setVoiceListening(false)
        val cleanPrompt = prompt.trim()
        if (!isModelReady || !hasActivePhoto || isThinking || cleanPrompt.isEmpty()) return

        viewModelScope.launch {
            isThinking = true
            val useThinking = shouldEnableThinking(cleanPrompt)
            statusText = "Follow-up: \"$cleanPrompt\"\n${if (useThinking) "Reasoning..." else "Thinking..."}"
            val startMs = SystemClock.elapsedRealtime()
            try {
                val fullReply = StringBuilder()
                val sentenceBuffer = StringBuilder()
                var spokenFirstSentence = false
                var lastSpokenSentence = ""
                var thinkStartMs = 0L
                var thinkEndMs = 0L
                var thoughtChars = 0

                val groundedPrompt = if (activePhotoOcrContext.isNotBlank()) {
                    "Follow-up question: $cleanPrompt\n\nReminder of extracted text from this photo:\n$activePhotoOcrContext"
                } else {
                    cleanPrompt
                }

                llmManager.askFollowUpStream(groundedPrompt, enableThinking = useThinking).collect { chunk ->
                    if (chunk.thoughtText.isNotEmpty()) {
                        val now = SystemClock.elapsedRealtime()
                        if (thinkStartMs == 0L) thinkStartMs = now
                        thinkEndMs = now
                        thoughtChars += chunk.thoughtText.length
                        if (fullReply.isEmpty()) {
                            statusText = "Follow-up: \"$cleanPrompt\"\nReasoning..."
                        }
                    }

                    if (chunk.answerText.isNotEmpty()) {
                        fullReply.append(chunk.answerText)
                        sentenceBuffer.append(chunk.answerText)
                        statusText = stripCaptionFiller(fullReply.toString())

                        val completed = popCompletedSentence(sentenceBuffer)
                        if (completed != null) {
                            val toSpeak = if (!spokenFirstSentence) stripCaptionFiller(completed) else completed
                            if (toSpeak.isNotEmpty() && !toSpeak.equals(lastSpokenSentence, ignoreCase = true)) {
                                lastSpokenSentence = toSpeak
                                speak(toSpeak, flush = !spokenFirstSentence)
                                spokenFirstSentence = true
                            }
                        }
                    }
                }

                val remainingRaw = sentenceBuffer.toString().trim()
                if (remainingRaw.isNotEmpty()) {
                    val toSpeak = if (!spokenFirstSentence) stripCaptionFiller(remainingRaw) else remainingRaw
                    if (toSpeak.isNotEmpty() && !toSpeak.equals(lastSpokenSentence, ignoreCase = true)) {
                        speak(toSpeak, flush = !spokenFirstSentence)
                    }
                }

                val elapsedSec = (SystemClock.elapsedRealtime() - startMs) / 1000.0
                val thinkTag = if (thoughtChars > 0) {
                    val thinkSec = (thinkEndMs - thinkStartMs) / 1000.0
                    " (Think: ${"%.1f".format(thinkSec)}s)"
                } else {
                    ""
                }
                val displayReply = stripCaptionFiller(fullReply.toString())
                statusText = "$displayReply\n\n[Follow-up: ${"%.1f".format(elapsedSec)}s$thinkTag on $activeBackend]"
            } catch (e: Exception) {
                Log.e("VisionAssist", "Follow-up failed", e)
                statusText = "Follow-up error:\n${e.message}"
                speak("Sorry, I could not answer that.", flush = true)
            } finally {
                isThinking = false
            }
        }
    }

    private suspend fun processCaptureWithPpOcr(
        initialBitmap: Bitmap,
        alreadyFallback: Boolean = false,
    ): PreparedCapture {
        var working = initialBitmap
        var usedFallback = alreadyFallback

        if (!alreadyFallback && estimateMeanLuma(working) < 10f) {
            val streamCopy = synchronized(latestFrameLock) {
                latestStreamBitmap?.copy(Bitmap.Config.ARGB_8888, false)
            }
            if (streamCopy != null && estimateMeanLuma(streamCopy) >= 12f) {
                Log.w("VisionAssist", "ImageCapture frame was dark; switched to warm stream frame.")
                working.recycle()
                working = streamCopy
                usedFallback = true
            } else {
                streamCopy?.recycle()
            }
        }

        try {
            val page = ocrEngine.recognizeDetailed(working)
            val boxes = page.lines.map { it.box }
            val sizeTaggedHints = buildSizeTaggedOcrHints(page.lines)

            val anchorBoxes = findLabelAnchorBoxes(page.lines)
            var labelZoomJpeg: ByteArray? = null
            var labelZoomHints = ""
            var labelZoomMs = 0L
            var labelLines: List<OcrLineResult> = emptyList()

            if (anchorBoxes.isNotEmpty()) {
                val labelRoi = buildLabelAnchorRoi(working.width, working.height, anchorBoxes)
                if (labelRoi != null) {
                    val rawLabelPatch = Bitmap.createBitmap(
                        working,
                        labelRoi.left,
                        labelRoi.top,
                        labelRoi.width(),
                        labelRoi.height(),
                    )
                    var orientedLabelPatch: Bitmap? = null
                    try {
                        val labelPage = ocrEngine.recognizeFocusedLabelPatch(rawLabelPatch)
                        labelZoomMs = labelPage.ocrMs
                        labelLines = labelPage.lines
                        labelZoomHints = buildPlainOcrHints(labelPage.lines, maxChars = 700)
                        val labelAngle = if (labelPage.lines.isNotEmpty()) {
                            labelPage.dominantRotationDeg
                        } else {
                            page.dominantRotationDeg
                        }
                        orientedLabelPatch = rotateBitmap(rawLabelPatch, labelAngle)
                        labelZoomJpeg = encodeJpeg(orientedLabelPatch, maxEdgePx = 896)
                    } finally {
                        if (orientedLabelPatch != null && orientedLabelPatch !== rawLabelPatch) {
                            orientedLabelPatch.recycle()
                        }
                        rawLabelPatch.recycle()
                    }
                }
            }

            val stampAnalysis = analyzeStampDatesAndNumbers(labelLines + page.lines)

            val rawCrop = buildSmartCropBitmap(working, boxes)
            val orientedCrop = if (rawCrop != null) {
                rotateBitmap(rawCrop, page.dominantRotationDeg).also {
                    if (it !== rawCrop) rawCrop.recycle()
                }
            } else {
                null
            }

            val orientedFull = rotateBitmap(working, page.dominantRotationDeg)
            try {
                val fullJpeg = encodeJpeg(orientedFull, maxEdgePx = 896)
                val cropJpeg = orientedCrop?.let { encodeJpeg(it, maxEdgePx = 896) }
                return PreparedCapture(
                    fullImageBytes = fullJpeg,
                    smartCropImageBytes = cropJpeg,
                    labelZoomImageBytes = labelZoomJpeg,
                    sizeTaggedOcrHints = sizeTaggedHints,
                    labelZoomOcrHints = labelZoomHints,
                    stampAnalysis = stampAnalysis,
                    ocrMs = page.ocrMs,
                    labelZoomMs = labelZoomMs,
                    orientationDeg = page.dominantRotationDeg,
                    usedFallbackStream = usedFallback,
                )
            } finally {
                orientedCrop?.recycle()
                if (orientedFull !== working) orientedFull.recycle()
            }
        } finally {
            working.recycle()
        }
    }

    private fun analyzeStampDatesAndNumbers(lines: List<OcrLineResult>): StampAnalysis {
        val monthMap = mapOf(
            "JAN" to 1, "JANUARY" to 1,
            "FEB" to 2, "FEBRUARY" to 2,
            "MAR" to 3, "MARCH" to 3,
            "APR" to 4, "APRIL" to 4,
            "MAY" to 5,
            "JUN" to 6, "JUNE" to 6,
            "JUL" to 7, "JULY" to 7,
            "AUG" to 8, "AUGUST" to 8,
            "SEP" to 9, "SEPT" to 9, "SEPTEMBER" to 9,
            "OCT" to 10, "OCTOBER" to 10,
            "NOV" to 11, "NOVEMBER" to 11,
            "DEC" to 12, "DECEMBER" to 12,
        )
        val monthNames = listOf(
            "", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
        )
        val monthPattern =
            "JANUARY|FEBRUARY|MARCH|APRIL|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER|SEPT|JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"

        val isoRegex = Regex("""(?<!\d)(20[1-4]\d)[/.-](0?[1-9]|1[0-2])[/.-](0?[1-9]|[12]\d|3[01])(?!\d)""")
        val dmyRegex = Regex("""(?<!\d)(0?[1-9]|[12]\d|3[01])[/.-](0?[1-9]|1[0-2])[/.-](20[1-4]\d|[1-4]\d)(?!\d)""")
        val fullYearMonthRegex = Regex(
            """(?:(?<!\d)(0?[1-9]|[12]\d|3[01])[\s./-]+)?($monthPattern)[.\s/-]*(20[1-4]\d)(?!\d)""",
            RegexOption.IGNORE_CASE,
        )
        val shortYearMonthRegex = Regex(
            """(?:(?<!\d)(0?[1-9]|[12]\d|3[01])[\s./-]+)?($monthPattern)[.\s/-]+([1-4]\d)(?!\d)""",
            RegexOption.IGNORE_CASE,
        )
        val numericMyRegex = Regex("""(?<!\d)(0[1-9]|1[0-2])\s*[/.-]\s*(20[1-4]\d|[1-4]\d)(?!\d)""")

        val expRoleRegex = Regex("""(EXP|EXPIRE|EXPIRY|USE\s*BY|BEST\s*BEF|BB\b)""", RegexOption.IGNORE_CASE)
        val mfgRoleRegex = Regex("""(MFG|MFD|DOM\b|PKD|PACKED|MANUF)""", RegexOption.IGNORE_CASE)

        val candidates = mutableListOf<ParsedDateCandidate>()
        var hasAnyNumber = false

        fun detectLocalRole(upperLine: String, matchStart: Int, prevUpper: String): String? {
            val localBefore = upperLine.substring(max(0, matchStart - 18), matchStart)
            return when {
                expRoleRegex.containsMatchIn(localBefore) -> "EXP"
                mfgRoleRegex.containsMatchIn(localBefore) -> "MFG"
                expRoleRegex.containsMatchIn(prevUpper) && !mfgRoleRegex.containsMatchIn(prevUpper) -> "EXP"
                mfgRoleRegex.containsMatchIn(prevUpper) && !expRoleRegex.containsMatchIn(prevUpper) -> "MFG"
                else -> null
            }
        }

        fun recordCandidate(yearNum: Int, monthNum: Int, dayNum: Int, role: String?, rawLine: String) {
            if (monthNum !in 1..12 || yearNum !in 2015..2040) return
            val safeDay = if (dayNum in 1..31) dayNum else 0
            val key = yearNum * 10000 + monthNum * 100 + safeDay
            val norm = if (safeDay > 0) {
                "$safeDay ${monthNames[monthNum]} $yearNum"
            } else {
                "${monthNames[monthNum]} $yearNum"
            }
            val existingIdx = candidates.indexOfFirst { it.sortKey / 100 == key / 100 }
            if (existingIdx == -1) {
                candidates.add(ParsedDateCandidate(norm, key, role, rawLine))
            } else {
                val existing = candidates[existingIdx]
                val betterRole = existing.explicitRole ?: role
                val betterText = if (safeDay > 0 && existing.sortKey % 100 == 0) norm else existing.normalizedText
                val betterKey = if (safeDay > 0 && existing.sortKey % 100 == 0) key else existing.sortKey
                candidates[existingIdx] = existing.copy(
                    normalizedText = betterText,
                    sortKey = betterKey,
                    explicitRole = betterRole,
                )
            }
        }

        fun maskRange(chars: CharArray, range: IntRange) {
            for (idx in range) chars[idx] = ' '
        }

        for (i in lines.indices) {
            val raw = lines[i].text.trim()
            if (raw.any { it.isDigit() }) hasAnyNumber = true

            val upper = raw.uppercase(Locale.US)
                .replace(Regex("(?<=[A-Z])0(?=[A-Z])"), "O")
                .replace(Regex("\\b0(?=CT)"), "O")
            val prevUpper = if (i > 0) lines[i - 1].text.uppercase(Locale.US) else ""
            val masked = upper.toCharArray()

            for (m in isoRegex.findAll(upper)) {
                val y = m.groupValues[1].toIntOrNull() ?: continue
                val mo = m.groupValues[2].toIntOrNull() ?: continue
                val d = m.groupValues[3].toIntOrNull() ?: continue
                recordCandidate(y, mo, d, detectLocalRole(upper, m.range.first, prevUpper), raw)
                maskRange(masked, m.range)
            }

            val afterIso = String(masked)
            for (m in dmyRegex.findAll(afterIso)) {
                val d = m.groupValues[1].toIntOrNull() ?: continue
                val mo = m.groupValues[2].toIntOrNull() ?: continue
                val yTok = m.groupValues[3]
                val y = if (yTok.length == 2) 2000 + yTok.toInt() else yTok.toInt()
                recordCandidate(y, mo, d, detectLocalRole(upper, m.range.first, prevUpper), raw)
                maskRange(masked, m.range)
            }

            val afterDmy = String(masked)
            for (m in fullYearMonthRegex.findAll(afterDmy)) {
                val d = m.groupValues[1].toIntOrNull() ?: 0
                val mo = monthMap[m.groupValues[2]] ?: continue
                val y = m.groupValues[3].toIntOrNull() ?: continue
                recordCandidate(y, mo, d, detectLocalRole(upper, m.range.first, prevUpper), raw)
                maskRange(masked, m.range)
            }

            val afterFullMonth = String(masked)
            for (m in shortYearMonthRegex.findAll(afterFullMonth)) {
                val d = m.groupValues[1].toIntOrNull() ?: 0
                val mo = monthMap[m.groupValues[2]] ?: continue
                val yy = m.groupValues[3].toIntOrNull() ?: continue
                if (yy in 15..40) {
                    recordCandidate(2000 + yy, mo, d, detectLocalRole(upper, m.range.first, prevUpper), raw)
                    maskRange(masked, m.range)
                }
            }

            val afterShortMonth = String(masked)
            for (m in numericMyRegex.findAll(afterShortMonth)) {
                val mo = m.groupValues[1].toIntOrNull() ?: continue
                val yTok = m.groupValues[2]
                val y = if (yTok.length == 2) 2000 + yTok.toInt() else yTok.toInt()
                recordCandidate(y, mo, 0, detectLocalRole(upper, m.range.first, prevUpper), raw)
            }
        }

        if (candidates.isEmpty()) {
            return StampAnalysis(summaryForLlm = "", hasAnyDate = false, hasAnyNumber = hasAnyNumber)
        }

        val sorted = candidates.sortedBy { it.sortKey }
        val sb = StringBuilder("Verified date extraction from OCR (cross-check with the photo):\n")

        if (sorted.size >= 2) {
            val explicitMfg = sorted.firstOrNull { it.explicitRole == "MFG" }
            val explicitExp = sorted.lastOrNull { it.explicitRole == "EXP" }
            val mfg = explicitMfg ?: sorted.first()
            val exp = if (explicitExp != null && explicitExp.sortKey >= mfg.sortKey) explicitExp else sorted.last()
            sb.append("- Manufacturing / Packed Date (MFG): ${mfg.normalizedText} (from \"${mfg.rawLine}\")\n")
            sb.append("- Expiry / Best Before Date (EXP): ${exp.normalizedText} (from \"${exp.rawLine}\")")
        } else {
            val only = sorted.first()
            when (only.explicitRole) {
                "EXP" -> sb.append("- Expiry / Best Before Date (EXP): ${only.normalizedText} (from \"${only.rawLine}\")")
                "MFG" -> sb.append("- Manufacturing / Packed Date (MFG) only: ${only.normalizedText} (from \"${only.rawLine}\"). Expiry date was NOT parsed separately—do not report this MFG date as expiry.")
                else -> sb.append("- Single unlabeled date found: ${only.normalizedText} (from \"${only.rawLine}\"). Verify against the photo whether it is MFG or EXP before stating its role.")
            }
        }

        return StampAnalysis(
            summaryForLlm = sb.toString(),
            hasAnyDate = true,
            hasAnyNumber = true,
        )
    }

    private fun buildSizeTaggedOcrHints(lines: List<OcrLineResult>): String {
        val filtered = lines.filter { line ->
            val t = line.text.trim()
            val hasDigit = t.any { it.isDigit() }
            val hasEnoughContent = t.length >= 3 || hasDigit
            val confidentEnough = line.confidence >= 0.65f || t.length >= 4 || hasDigit
            t.isNotEmpty() && hasEnoughContent && confidentEnough
        }
        if (filtered.isEmpty()) return ""

        val maxFontPx = filtered.maxOf { max(1, min(it.box.width(), it.box.height())) }.toFloat()
        val seen = LinkedHashSet<String>()
        val sb = StringBuilder()

        for (line in filtered) {
            val text = line.text.trim()
            if (!seen.add(text.lowercase(Locale.US))) continue

            val fontPx = min(line.box.width(), line.box.height()).toFloat()
            val rel = fontPx / maxFontPx
            val tag = when {
                rel >= 0.60f -> "[BIG]"
                rel >= 0.30f -> "[MED]"
                else -> "[SMALL]"
            }
            val formatted = "$tag $text"
            if (sb.length + formatted.length + 1 > 1100) break
            if (sb.isNotEmpty()) sb.append('\n')
            sb.append(formatted)
        }
        return sb.toString()
    }

    private fun buildPlainOcrHints(lines: List<OcrLineResult>, maxChars: Int): String {
        val seen = LinkedHashSet<String>()
        val sb = StringBuilder()
        for (line in lines) {
            val text = line.text.trim()
            if (text.isEmpty() || !seen.add(text.lowercase(Locale.US))) continue
            if (sb.length + text.length + 1 > maxChars) break
            if (sb.isNotEmpty()) sb.append('\n')
            sb.append(text)
        }
        return sb.toString()
    }

    private fun buildOcrPromptSection(
        sizeTaggedOcr: String,
        labelZoomOcr: String,
        stampAnalysis: StampAnalysis,
        prioritizeLabelZoom: Boolean,
        isDateQuery: Boolean,
    ): String {
        val sb = StringBuilder()
        if (stampAnalysis.summaryForLlm.isNotBlank()) {
            sb.append(stampAnalysis.summaryForLlm)
        } else if (isDateQuery) {
            sb.append("Verified date extraction from OCR: No complete date was parsed. Only report a date if you can read it unmistakably in the photo; otherwise say it is not clearly visible and suggest tilting or turning the item.")
        }

        if (prioritizeLabelZoom && labelZoomOcr.isNotBlank()) {
            if (sb.isNotEmpty()) sb.append("\n\n")
            sb.append("Zoomed label/stamp OCR (verify directly against the photo):\n")
            sb.append(labelZoomOcr)
            if (sizeTaggedOcr.isNotBlank()) {
                sb.append("\n\nOverall item OCR (for product/brand context):\n")
                sb.append(sizeTaggedOcr.take(450))
            }
            return sb.toString()
        }

        if (sizeTaggedOcr.isNotBlank()) {
            if (sb.isNotEmpty()) sb.append("\n\n")
            sb.append("Reference OCR sorted by visual size (may contain minor typos; cross-check against the photo):\n")
            sb.append(sizeTaggedOcr)
        }
        return sb.toString()
    }

    private fun findLabelAnchorBoxes(lines: List<OcrLineResult>): List<Rect> {
        val dateAndBatchRegex = Regex(
            """(\b(EXP|EXPIRY|EXPIRE|MFG|MFD|PKD|PACKED|BATCH|LOT|DOM)\b|BEST\s*BEF|USE\s*BY|B\.?\s*NO|\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[.\s/-]*(20[1-4]\d|[1-4]\d)\b|(?<!\d)(0?[1-9]|1[0-2])\s*[/.-]\s*(20[1-4]\d|[1-4]\d)(?!\d))""",
            RegexOption.IGNORE_CASE,
        )
        val priceRegex = Regex(
            """(\b(M\.?R\.?P|PRICE|RS\.?|INR|USD|EUR|TAX|TAXES|INCL)\b|[₹$€£]\s*\d)""",
            RegexOption.IGNORE_CASE,
        )
        val fuzzyStampKeywords = listOf("EXPIRY", "BATCH", "PACKED", "BEFORE", "PRICE", "TAXES")
        val longCodeRegex = Regex("""(?<!\d)\d{7,12}(?!\d)""")

        fun matchesFuzzyStampKeyword(text: String): Boolean {
            val tokens = text.uppercase(Locale.US).split(Regex("[^A-Z]+"))
            return tokens.any { tok ->
                tok.length >= 5 && fuzzyStampKeywords.any { kw -> isWithinEditDistance1(tok, kw) }
            }
        }

        val tier1 = mutableListOf<Rect>()
        val tier2 = mutableListOf<Rect>()
        val tier3 = mutableListOf<Rect>()

        for (line in lines) {
            val t = line.text
            when {
                dateAndBatchRegex.containsMatchIn(t) || matchesFuzzyStampKeyword(t) -> tier1.add(line.box)
                priceRegex.containsMatchIn(t) -> tier2.add(line.box)
                longCodeRegex.containsMatchIn(t) -> tier3.add(line.box)
            }
        }

        return when {
            tier1.isNotEmpty() -> (tier1 + tier2).distinct()
            tier2.isNotEmpty() -> (tier2 + tier3).distinct()
            else -> tier3.distinct()
        }
    }

    private fun isWithinEditDistance1(a: String, b: String): Boolean {
        val lenDiff = abs(a.length - b.length)
        if (lenDiff > 1) return false
        if (lenDiff == 0) {
            var diff = 0
            for (i in a.indices) {
                if (a[i] != b[i] && ++diff > 1) return false
            }
            return true
        }
        val shorter = if (a.length < b.length) a else b
        val longer = if (a.length < b.length) b else a
        var i = 0
        var j = 0
        var edits = 0
        while (i < shorter.length && j < longer.length) {
            if (shorter[i] == longer[j]) {
                i++
                j++
            } else {
                if (++edits > 1) return false
                j++
            }
        }
        return true
    }

    private fun buildLabelAnchorRoi(imgW: Int, imgH: Int, anchors: List<Rect>): Rect? {
        if (anchors.isEmpty()) return null

        fun unionRect(boxes: List<Rect>): Rect {
            var l = imgW
            var t = imgH
            var r = 0
            var b = 0
            for (box in boxes) {
                l = min(l, box.left)
                t = min(t, box.top)
                r = max(r, box.right)
                b = max(b, box.bottom)
            }
            return Rect(l, t, r, b)
        }

        var selected = anchors
        var union = unionRect(selected)
        val rawAreaRatio = (union.width().toFloat() * union.height()) / (imgW.toFloat() * imgH)
        if (rawAreaRatio > 0.45f && anchors.size > 1) {
            val seed = anchors.first()
            val maxDist = max(imgW, imgH) * 0.42f
            selected = anchors.filter { b ->
                val dx = (b.centerX() - seed.centerX()).toFloat()
                val dy = (b.centerY() - seed.centerY()).toFloat()
                dx * dx + dy * dy <= maxDist * maxDist
            }
            union = unionRect(selected)
        }

        val unionW = union.width()
        val unionH = union.height()
        val padLeft = max((unionW * 0.65f).roundToInt(), (imgW * 0.10f).roundToInt())
        val padRight = max((unionW * 1.40f).roundToInt(), (imgW * 0.20f).roundToInt())
        val padTop = max((unionH * 1.10f).roundToInt(), (imgH * 0.12f).roundToInt())
        val padBottom = max((unionH * 1.35f).roundToInt(), (imgH * 0.16f).roundToInt())

        var cropL = (union.left - padLeft).coerceIn(0, imgW - 1)
        var cropT = (union.top - padTop).coerceIn(0, imgH - 1)
        var cropR = (union.right + padRight).coerceIn(cropL + 1, imgW)
        var cropB = (union.bottom + padBottom).coerceIn(cropT + 1, imgH)

        val minW = (imgW * 0.38f).roundToInt()
        val minH = (imgH * 0.32f).roundToInt()
        if (cropR - cropL < minW) {
            val cx = (cropL + cropR) / 2
            cropL = (cx - minW / 2).coerceIn(0, max(0, imgW - minW))
            cropR = min(imgW, cropL + minW)
        }
        if (cropB - cropT < minH) {
            val cy = (cropT + cropB) / 2
            cropT = (cy - minH / 2).coerceIn(0, max(0, imgH - minH))
            cropB = min(imgH, cropT + minH)
        }

        val w = cropR - cropL
        val h = cropB - cropT
        val areaRatio = (w.toFloat() * h) / (imgW.toFloat() * imgH)
        if (w < 120 || h < 120 || areaRatio > 0.78f) return null
        return Rect(cropL, cropT, cropR, cropB)
    }

    private fun buildSmartCropBitmap(source: Bitmap, boxes: List<Rect>): Bitmap? {
        if (boxes.isEmpty()) return null

        var left = source.width
        var top = source.height
        var right = 0
        var bottom = 0
        for (box in boxes) {
            left = min(left, box.left)
            top = min(top, box.top)
            right = max(right, box.right)
            bottom = max(bottom, box.bottom)
        }

        val boxW = right - left
        val boxH = bottom - top
        if (boxes.size == 1 && (boxW < source.width * 0.22f && boxH < source.height * 0.15f)) {
            return null
        }

        val padX = max((boxW * 0.28f).toInt(), 100)
        val padY = max((boxH * 0.28f).toInt(), 100)

        val cropLeft = (left - padX).coerceIn(0, source.width - 1)
        val cropTop = (top - padY).coerceIn(0, source.height - 1)
        val cropRight = (right + padX).coerceIn(cropLeft + 1, source.width)
        val cropBottom = (bottom + padY).coerceIn(cropTop + 1, source.height)

        val cropW = cropRight - cropLeft
        val cropH = cropBottom - cropTop
        val areaRatio = (cropW.toFloat() * cropH) / (source.width.toFloat() * source.height)
        if (cropW < 180 || cropH < 120 || areaRatio > 0.85f) return null

        return Bitmap.createBitmap(source, cropLeft, cropTop, cropW, cropH)
    }

    private fun shouldEnableThinking(question: String): Boolean {
        return when (thinkMode) {
            ThinkMode.ON -> true
            ThinkMode.OFF -> false
            ThinkMode.AUTO -> {
                val q = question.lowercase(Locale.US)
                val deepTerms = listOf(
                    "tell me about", "explain", "used for", "what is it for", "purpose",
                    "expiry", "expire", "exp ", "best before", "use by", "manufacturing", "mfg",
                    "batch", "mrp", "price", "cost", "safe", "warning", "side effect",
                    "dosage", "how to", "compare", "difference", "why", "summarize", "summary",
                )
                deepTerms.any { q.contains(it) }
            }
        }
    }

    private fun isDateLookupQuestion(question: String): Boolean {
        val q = question.lowercase(Locale.US)
        val terms = listOf(
            "expiry", "expire", "exp ", "best before", "use by",
            "mfg", "mfd", "manufactured", "manufacturing", "packed", "pkd", "date",
        )
        return terms.any { q.contains(it) }
    }

    private fun isLabelLookupQuestion(question: String): Boolean {
        if (isDateLookupQuestion(question)) return true
        val q = question.lowercase(Locale.US)
        val terms = listOf("batch", "lot", "mrp", "price", "cost", "rupee", "dollar", "currency")
        return terms.any { q.contains(it) }
    }

    private fun isTextReadingQuestion(question: String): Boolean {
        val q = question.lowercase(Locale.US)
        val terms = listOf(
            "read", "text", "written", "what does it say", "paragraph", "page",
            "document", "ingredients", "composition", "nutrition", "dosage",
            "directions", "instructions", "summary", "summarize",
        )
        return terms.any { q.contains(it) }
    }

    private fun estimateMeanLuma(bitmap: Bitmap): Float {
        val stepX = max(1, bitmap.width / 16)
        val stepY = max(1, bitmap.height / 16)
        var sum = 0L
        var count = 0
        var y = stepY / 2
        while (y < bitmap.height) {
            var x = stepX / 2
            while (x < bitmap.width) {
                val px = bitmap.getPixel(x, y)
                val luma = (((px shr 16) and 0xFF) * 77 + ((px shr 8) and 0xFF) * 150 + (px and 0xFF) * 29) shr 8
                sum += luma
                count++
                x += stepX
            }
            y += stepY
        }
        return if (count > 0) sum.toFloat() / count else 0f
    }

    private fun stripCaptionFiller(text: String): String {
        val cleaned = text.trim()
            .replace(
                Regex(
                    """^(the|this)\s+(provided\s+)?(image|photo|picture)(\s+provided)?\s+(shows|displays|depicts|presents|contains|features)\s+(that\s+)?""",
                    RegexOption.IGNORE_CASE,
                ),
                "",
            )
            .replace(
                Regex(
                    """^(the|this)\s+(provided\s+)?(image|photo|picture)(\s+provided)?\s+is\s+(of\s+)?(?=(a|an|the)\b)""",
                    RegexOption.IGNORE_CASE,
                ),
                "",
            )
            .trim()
        return cleaned.replaceFirstChar {
            if (it.isLowerCase()) it.titlecase(Locale.US) else it.toString()
        }
    }

    private fun popCompletedSentence(buffer: StringBuilder): String? {
        val text = buffer.toString()
        for (match in Regex("""[.!?](\s+|\n)""").findAll(text)) {
            val endIndex = match.range.last + 1
            val candidate = text.substring(0, endIndex).trim()
            if (candidate.length >= 16) {
                buffer.delete(0, endIndex)
                return candidate
            }
        }
        return null
    }

    private fun extractUprightBitmap(image: ImageProxy): Bitmap {
        val original = image.toBitmap()
        val rotation = image.imageInfo.rotationDegrees
        if (rotation == 0) return original

        val rotated = rotateBitmap(original, rotation)
        original.recycle()
        return rotated
    }

    private fun rotateBitmap(source: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return source
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun downscaleIfNeeded(bitmap: Bitmap, maxEdgePx: Int): Bitmap {
        val maxDim = maxOf(bitmap.width, bitmap.height)
        if (maxDim <= maxEdgePx) return bitmap
        val ratio = maxEdgePx.toFloat() / maxDim
        return Bitmap.createScaledBitmap(
            bitmap,
            (bitmap.width * ratio).toInt(),
            (bitmap.height * ratio).toInt(),
            true,
        )
    }

    private fun encodeJpeg(bitmap: Bitmap, maxEdgePx: Int): ByteArray {
        val scaled = downscaleIfNeeded(bitmap, maxEdgePx)
        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 95, out)
        if (scaled !== bitmap) scaled.recycle()
        return out.toByteArray()
    }

    private fun stopTtsCleanly() {
        tts?.stop()
        isTtsSpeaking.set(false)
        activeSpeechIsCritical = false
        spatialFeedback.setTtsSpeaking(false)
    }

    private fun speak(text: String, flush: Boolean, isCritical: Boolean = false) {
        if (ttsReady && text.isNotBlank()) {
            val mode = if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
            isTtsSpeaking.set(true)
            activeSpeechIsCritical = isCritical
            spatialFeedback.setTtsSpeaking(true)
            lastTtsStartMs = SystemClock.elapsedRealtime()
            tts?.speak(text, mode, null, "vision_assist_${SystemClock.elapsedRealtime()}")
        }
    }

    override fun onCleared() {
        cancelPendingCapture()
        synchronized(latestFrameLock) {
            latestStreamBitmap?.recycle()
            latestStreamBitmap = null
        }
        spatialFeedback.release()
        navEngine.close()
        ocrEngine.close()
        llmManager.close()
        tts?.shutdown()
    }
}