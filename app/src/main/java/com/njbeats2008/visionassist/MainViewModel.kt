package com.njbeats2008.visionassist

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.njbeats2008.visionassist.modes.navigation.HazardDetection
import com.njbeats2008.visionassist.modes.navigation.HazardTracker
import com.njbeats2008.visionassist.modes.navigation.YoloDetector
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

enum class AppMode {
    NAVIGATION,
    READING,
}

private class PreparedCapture(
    val fullImageBytes: ByteArray,
    val croppedImageBytes: ByteArray?,
    val ocrHints: String,
    val ocrMs: Long,
    val orientationDeg: Int,
    val usedFallbackStream: Boolean,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val llmManager = LlmManager()
    private val ocrEngine = PpOcrEngine()
    private val yoloDetector = YoloDetector()
    private val hazardTracker = HazardTracker()

    private var tts: TextToSpeech? = null
    private var ttsReady = false

    @Volatile private var pendingCapture: CompletableDeferred<PreparedCapture>? = null
    @Volatile private var latestHazards: List<HazardDetection> = emptyList()

    // Keep one warm fallback frame from ImageAnalysis in case ImageCapture misfires
    private val latestFrameLock = Any()
    private var latestStreamBitmap: Bitmap? = null
    private var lastStreamCopyMs = 0L

    // Fast-loop (Loop A) throttling & gating
    @Volatile private var isListeningForVoice = false
    private val isFastLoopBusy = AtomicBoolean(false)
    @Volatile private var lastFastOcrMs = 0L
    @Volatile private var lastNavMs = 0L
    private val recentSpokenSigns = LinkedHashMap<String, Long>()

    var activeMode by mutableStateOf(AppMode.NAVIGATION)
        private set
    var statusText by mutableStateOf("Starting up...")
        private set
    var fastLoopText by mutableStateOf("Nav: Idle")
        private set
    var isFastLoopEnabled by mutableStateOf(true)
        private set
    var activeBackend by mutableStateOf("")
        private set
    var ocrBackend by mutableStateOf("")
        private set
    var yoloBackend by mutableStateOf("")
        private set
    var isNavReady by mutableStateOf(false)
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
                tts?.language = Locale.US
                ttsReady = true
            }
        }
        loadModels()
    }

    private fun loadModels() {
        viewModelScope.launch {
            val app = getApplication<Application>()
            val yoloFile = File(app.filesDir, "yolo_nav.tflite")
            val llmFile = File(app.filesDir, "model.litertlm")
            val detFile = File(app.filesDir, "ppocr_det_fp16.tflite")
            val recFile = File(app.filesDir, "ppocr_rec_fp16.tflite")
            val dictFile = File(app.filesDir, "ppocrv5_dict.txt")

            val notes = mutableListOf<String>()

            // 1. Load Navigation YOLO independently so Nav Mode works even without Gemma/OCR files
            if (yoloFile.exists()) {
                statusText = "Loading YOLO26n navigation detector..."
                try {
                    yoloBackend = yoloDetector.initialize(yoloFile.absolutePath)
                    isNavReady = true
                    fastLoopText = "Nav ($yoloBackend): Scanning..."
                } catch (e: Exception) {
                    Log.e("VisionAssist", "YOLO init failed", e)
                    notes.add("YOLO failed: ${e.message}")
                }
            } else {
                notes.add("Nav model missing: yolo_nav.tflite")
            }

            // 2. Load Reading OCR + Gemma 4 VLM independently
            val missingReading = listOf(llmFile, detFile, recFile, dictFile).filterNot { it.exists() }
            if (missingReading.isEmpty()) {
                statusText = "Loading PP-OCRv5 & Gemma 4 E2B..."
                try {
                    ocrBackend = ocrEngine.initialize(
                        detPath = detFile.absolutePath,
                        recPath = recFile.absolutePath,
                        dictPath = dictFile.absolutePath,
                    )
                    val initResult = llmManager.initialize(
                        modelPath = llmFile.absolutePath,
                        cacheDir = app.cacheDir.absolutePath,
                    )
                    activeBackend = initResult.backendLabel
                    isModelReady = true
                    initResult.gpuDiagnostic?.let { notes.add("VLM note: $it") }
                } catch (e: Exception) {
                    Log.e("VisionAssist", "Reading/VLM init failed", e)
                    notes.add("VLM/OCR failed: ${e.message}")
                }
            } else {
                notes.add("Reading/VLM files missing: ${missingReading.joinToString(", ") { it.name }}")
            }

            // Default to whichever mode is installed
            if (!isNavReady && isModelReady) {
                activeMode = AppMode.READING
                fastLoopText = "Fast OCR: Listening..."
            }

            statusText = when {
                isNavReady && isModelReady -> {
                    val extra = if (notes.isNotEmpty()) "\n${notes.joinToString("\n")}" else ""
                    "Ready (YOLO: $yoloBackend | VLM: $activeBackend | OCR: $ocrBackend).$extra"
                }
                isNavReady -> {
                    "Navigation Mode ready (YOLO: $yoloBackend).\n${notes.joinToString("\n")}"
                }
                isModelReady -> {
                    "Reading Mode ready (VLM: $activeBackend | OCR: $ocrBackend).\n${notes.joinToString("\n")}"
                }
                else -> {
                    "No model files found in app filesDir:\n${notes.joinToString("\n")}"
                }
            }

            when {
                isNavReady && isModelReady -> speak("Vision assist is ready. Navigation mode.", flush = true)
                isNavReady -> speak("Navigation mode is ready.", flush = true)
                isModelReady -> speak("Vision assist is ready.", flush = true)
            }
        }
    }

    fun switchMode() {
        activeMode = if (activeMode == AppMode.NAVIGATION) AppMode.READING else AppMode.NAVIGATION
        hazardTracker.reset()
        latestHazards = emptyList()

        if (activeMode == AppMode.NAVIGATION) {
            fastLoopText = when {
                !isNavReady -> "Nav: yolo_nav.tflite missing"
                isFastLoopEnabled -> "Nav ($yoloBackend): Scanning..."
                else -> "Nav: Paused"
            }
            speak("Navigation mode.", flush = true)
        } else {
            fastLoopText = when {
                !isModelReady -> "Fast OCR: Reading models missing"
                isFastLoopEnabled -> "Fast OCR: Listening..."
                else -> "Fast OCR: Paused"
            }
            speak("Reading mode.", flush = true)
        }
    }

    fun toggleFastLoop() {
        isFastLoopEnabled = !isFastLoopEnabled
        if (activeMode == AppMode.NAVIGATION) {
            fastLoopText = if (isFastLoopEnabled) "Nav ($yoloBackend): Scanning..." else "Nav: Paused"
            speak(if (isFastLoopEnabled) "Obstacle alerts on." else "Obstacle alerts paused.", flush = true)
        } else {
            fastLoopText = if (isFastLoopEnabled) "Fast OCR: Listening..." else "Fast OCR: Paused"
            speak(if (isFastLoopEnabled) "Fast reading on." else "Fast reading paused.", flush = true)
        }
    }

    fun setVoiceListening(active: Boolean) {
        isListeningForVoice = active
        if (active) {
            tts?.stop()
        }
    }

    /** Continuous headless 720p stream: keeps 3A autofocus warm and feeds Loop A (YOLO Nav or Fast OCR). */
    fun onNavigationFrame(image: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        val needFallbackSnapshot = now - lastStreamCopyMs >= 500L

        val canRunLoopA = !isThinking && !isListeningForVoice && isFastLoopEnabled
        val needFastNav = activeMode == AppMode.NAVIGATION &&
                isNavReady &&
                canRunLoopA &&
                (now - lastNavMs >= 400L) &&
                isFastLoopBusy.compareAndSet(false, true)

        val needFastOcr = activeMode == AppMode.READING &&
                isModelReady &&
                canRunLoopA &&
                (now - lastFastOcrMs >= 2200L) &&
                isFastLoopBusy.compareAndSet(false, true)

        if (!needFallbackSnapshot && !needFastNav && !needFastOcr) {
            image.close()
            return
        }

        val upright = try {
            image.use { proxy -> extractUprightBitmap(proxy) }
        } catch (e: Exception) {
            if (needFastNav || needFastOcr) isFastLoopBusy.set(false)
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

        when {
            needFastNav -> {
                lastNavMs = now
                viewModelScope.launch {
                    try {
                        val frameResult = yoloDetector.detect(upright)
                        val (hazards, alert) = hazardTracker.evaluate(frameResult.detections)
                        latestHazards = hazards

                        if (alert != null && !isListeningForVoice && !isThinking && activeMode == AppMode.NAVIGATION) {
                            fastLoopText = "Nav (${frameResult.inferenceMs}ms): ${alert.spokenMessage}"
                            speak(alert.spokenMessage, flush = alert.isUrgent)
                        } else if (hazards.isNotEmpty()) {
                            val top = hazards.first()
                            fastLoopText =
                                "Nav (${frameResult.inferenceMs}ms): ${top.label} (${top.zone.name.lowercase()}, ${top.proximity.name.lowercase()})"
                        } else {
                            fastLoopText = "Nav (${frameResult.inferenceMs}ms): Clear"
                        }
                    } catch (e: Exception) {
                        Log.w("VisionAssist", "YOLO Nav error: ${e.message}")
                    } finally {
                        upright.recycle()
                        isFastLoopBusy.set(false)
                    }
                }
            }

            needFastOcr -> {
                lastFastOcrMs = now
                viewModelScope.launch(Dispatchers.Default) {
                    try {
                        val page = ocrEngine.recognizeFastSigns(upright)
                        if (page.lines.isNotEmpty() && !isListeningForVoice && !isThinking && activeMode == AppMode.READING) {
                            val candidate = page.lines.take(2).joinToString(" ") { it.text }
                            val key = candidate.lowercase(Locale.US).replace(Regex("[^a-z0-9]"), "")
                            if (key.length >= 3) {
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
                                if (shouldSpeak && !isListeningForVoice && !isThinking) {
                                    fastLoopText = "Fast OCR (${page.ocrMs}ms): $candidate"
                                    speak(candidate, flush = false)
                                }
                            }
                        }
                    } catch (e: Exception) {
                        Log.w("VisionAssist", "Fast OCR error: ${e.message}")
                    } finally {
                        upright.recycle()
                        isFastLoopBusy.set(false)
                    }
                }
            }

            else -> upright.recycle()
        }
    }

    /** Processes the full-ISP ImageCapture photo (with automatic dark-frame fallback to the live stream). */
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

        val captureInNavMode = activeMode == AppMode.NAVIGATION
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val prepared = processCapture(capturedBitmap, skipOcr = captureInNavMode)
                Log.d(
                    "VisionAssist",
                    "Capture prep (${if (captureInNavMode) "NAV" else "OCR ${prepared.ocrMs}ms"}) | angle=${prepared.orientationDeg}° | fallback=${prepared.usedFallbackStream} | cropped=${prepared.croppedImageBytes != null}",
                )
                deferred.complete(prepared)
            } catch (e: Exception) {
                Log.e("VisionAssist", "High-res prep failed", e)
                deferred.completeExceptionally(e)
            }
        }
    }

    /** Fallback entry if ImageCapture errors out: uses the warm stream frame seamlessly. */
    fun prepareFromLatestStreamFallback() {
        if (!isModelReady || isThinking) return
        val fallback = synchronized(latestFrameLock) {
            latestStreamBitmap?.copy(Bitmap.Config.ARGB_8888, false)
        } ?: return

        val deferred = CompletableDeferred<PreparedCapture>()
        pendingCapture?.cancel()
        pendingCapture = deferred

        val captureInNavMode = activeMode == AppMode.NAVIGATION
        viewModelScope.launch(Dispatchers.Default) {
            try {
                deferred.complete(
                    processCapture(fallback, alreadyFallback = true, skipOcr = captureInNavMode)
                )
            } catch (e: Exception) {
                deferred.completeExceptionally(e)
            }
        }
    }

    fun submitCapturedQuestion(spokenQuestion: String) {
        setVoiceListening(false)
        val isNav = activeMode == AppMode.NAVIGATION
        val question = spokenQuestion.trim().ifEmpty {
            if (isNav) {
                "Is the path directly ahead clear? Mention any obstacles, stairs, curbs, or doorways."
            } else {
                "Describe what is directly in front of me and read any important text."
            }
        }
        val deferred = pendingCapture ?: return
        pendingCapture = null

        viewModelScope.launch {
            isThinking = true
            hasActivePhoto = false
            statusText = "Question: \"$question\"\nAnalyzing..."
            speak("Checking.", flush = true)
            val startMs = SystemClock.elapsedRealtime()

            try {
                val capture = deferred.await()
                val cropBytes = capture.croppedImageBytes
                val useCrop = !isNav && cropBytes != null && !isBroadSceneQuestion(question)
                val chosenImage = if (useCrop && cropBytes != null) cropBytes else capture.fullImageBytes
                val hints = if (isNav) hazardTracker.formatVlmHints(latestHazards) else capture.ocrHints

                val fullReply = StringBuilder()
                val sentenceBuffer = StringBuilder()
                var spokenFirstSentence = false

                llmManager.startNewPhotoSessionStream(
                    imageBytes = chosenImage,
                    ocrHints = hints,
                    userQuestion = question,
                    isNavigationMode = isNav,
                ).collect { chunk ->
                    fullReply.append(chunk)
                    sentenceBuffer.append(chunk)
                    statusText = fullReply.toString()

                    val completed = popCompletedSentence(sentenceBuffer)
                    if (completed != null) {
                        speak(completed, flush = !spokenFirstSentence)
                        spokenFirstSentence = true
                    }
                }

                val remaining = sentenceBuffer.toString().trim()
                if (remaining.isNotEmpty()) {
                    speak(remaining, flush = !spokenFirstSentence)
                }

                val totalSec = (SystemClock.elapsedRealtime() - startMs) / 1000.0
                val cropTag = if (useCrop) "SmartCrop" else "FullFrame"
                val srcTag = if (capture.usedFallbackStream) "Stream" else "HiRes"
                val hintPreview = hints.replace("\n", " | ").take(120).ifBlank { "(none)" }
                val modeTag = if (isNav) "NAV" else "PP-OCRv5($ocrBackend): ${capture.ocrMs}ms"

                hasActivePhoto = true
                statusText =
                    "${fullReply.toString().trim()}\n\n[$activeBackend | $srcTag-$cropTag: ${"%.1f".format(totalSec)}s | $modeTag]\nHints: $hintPreview"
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
            statusText = "Follow-up: \"$cleanPrompt\"\nThinking..."
            val startMs = SystemClock.elapsedRealtime()
            try {
                val fullReply = StringBuilder()
                val sentenceBuffer = StringBuilder()
                var spokenFirstSentence = false

                llmManager.askFollowUpStream(cleanPrompt).collect { chunk ->
                    fullReply.append(chunk)
                    sentenceBuffer.append(chunk)
                    statusText = fullReply.toString()

                    val completed = popCompletedSentence(sentenceBuffer)
                    if (completed != null) {
                        speak(completed, flush = !spokenFirstSentence)
                        spokenFirstSentence = true
                    }
                }

                val remaining = sentenceBuffer.toString().trim()
                if (remaining.isNotEmpty()) {
                    speak(remaining, flush = !spokenFirstSentence)
                }

                val elapsedSec = (SystemClock.elapsedRealtime() - startMs) / 1000.0
                statusText =
                    "${fullReply.toString().trim()}\n\n[Follow-up: ${"%.1f".format(elapsedSec)}s on $activeBackend]"
            } catch (e: Exception) {
                Log.e("VisionAssist", "Follow-up failed", e)
                statusText = "Follow-up error:\n${e.message}"
                speak("Sorry, I could not answer that.", flush = true)
            } finally {
                isThinking = false
            }
        }
    }

    private suspend fun processCapture(
        initialBitmap: Bitmap,
        alreadyFallback: Boolean = false,
        skipOcr: Boolean = false,
    ): PreparedCapture {
        var working = initialBitmap
        var usedFallback = alreadyFallback

        // Dark-frame guard: swap to warm live-stream frame if ImageCapture returned a black frame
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
            if (skipOcr) {
                val fullJpeg = encodeJpeg(working, maxEdgePx = 896)
                return PreparedCapture(
                    fullImageBytes = fullJpeg,
                    croppedImageBytes = null,
                    ocrHints = "",
                    ocrMs = 0L,
                    orientationDeg = 0,
                    usedFallbackStream = usedFallback,
                )
            }

            // Two-stage PP-OCRv5: detects at 640x640, crops lines directly from full-res pixels
            val page = ocrEngine.recognizeDetailed(working)
            val boxes = page.lines.map { it.box }
            val hints = page.lines.joinToString("\n") { it.text }

            // Build tight full-res smart crop BEFORE rotating to dominant reading orientation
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
                    croppedImageBytes = cropJpeg,
                    ocrHints = hints,
                    ocrMs = page.ocrMs,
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

        val padX = max((boxW * 0.22f).toInt(), 80)
        val padY = max((boxH * 0.25f).toInt(), 80)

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
                val luma =
                    (((px shr 16) and 0xFF) * 77 + ((px shr 8) and 0xFF) * 150 + (px and 0xFF) * 29) shr 8
                sum += luma
                count++
                x += stepX
            }
            y += stepY
        }
        return if (count > 0) sum.toFloat() / count else 0f
    }

    private fun isBroadSceneQuestion(question: String): Boolean {
        val q = question.lowercase(Locale.US)
        val sceneTerms = listOf(
            "ahead", "around", "room", "scene", "surroundings", "door", "chair",
            "table", "person", "people", "wearing", "where is", "obstacle", "in front",
        )
        return sceneTerms.any { q.contains(it) }
    }

    private fun popCompletedSentence(buffer: StringBuilder): String? {
        val text = buffer.toString()
        val match = Regex("""[.!?](\s+|\n)""").find(text) ?: return null
        val endIndex = match.range.last + 1
        val sentence = text.substring(0, endIndex).trim()
        buffer.delete(0, endIndex)
        return sentence.ifEmpty { null }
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

    private fun speak(text: String, flush: Boolean) {
        if (ttsReady && text.isNotBlank()) {
            val mode = if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
            tts?.speak(text, mode, null, "vision_assist_${SystemClock.elapsedRealtime()}")
        }
    }

    override fun onCleared() {
        cancelPendingCapture()
        synchronized(latestFrameLock) {
            latestStreamBitmap?.recycle()
            latestStreamBitmap = null
        }
        yoloDetector.close()
        ocrEngine.close()
        llmManager.close()
        tts?.shutdown()
    }
}
