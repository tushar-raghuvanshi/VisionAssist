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
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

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

    private var tts: TextToSpeech? = null
    private var ttsReady = false

    @Volatile private var pendingCapture: CompletableDeferred<PreparedCapture>? = null

    // Keep one warm fallback frame from ImageAnalysis in case ImageCapture ever misfires
    private val latestFrameLock = Any()
    private var latestStreamBitmap: Bitmap? = null
    private var lastStreamCopyMs = 0L

    // Fast-loop (Loop A) throttling & gating
    @Volatile private var isListeningForVoice = false
    private val isFastOcrBusy = AtomicBoolean(false)
    @Volatile private var lastFastOcrMs = 0L
    private val recentSpokenSigns = LinkedHashMap<String, Long>()

    var statusText by mutableStateOf("Starting up...")
        private set
    var fastLoopText by mutableStateOf("Fast OCR: Idle")
        private set
    var isFastLoopEnabled by mutableStateOf(true)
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
                tts?.language = Locale.US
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

            val missing = listOf(llmFile, detFile, recFile, dictFile).filterNot { it.exists() }
            if (missing.isNotEmpty()) {
                statusText = "Missing model file(s):\n${missing.joinToString("\n") { it.name }}"
                return@launch
            }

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

                val diagLine = initResult.gpuDiagnostic?.let { "\nNote: $it" }.orEmpty()
                statusText =
                    "Ready (VLM: $activeBackend | OCR: PP-OCRv5 $ocrBackend).$diagLine\nPress Volume Down to capture and ask."
                speak("Vision assist is ready.", flush = true)
            } catch (e: Exception) {
                Log.e("VisionAssist", "Init failed", e)
                statusText = "Failed to load models:\n${e.message}"
            }
        }
    }

    fun toggleFastLoop() {
        isFastLoopEnabled = !isFastLoopEnabled
        fastLoopText = if (isFastLoopEnabled) "Fast OCR: Listening..." else "Fast OCR: Paused"
        speak(if (isFastLoopEnabled) "Fast reading on." else "Fast reading paused.", flush = true)
    }

    fun setVoiceListening(active: Boolean) {
        isListeningForVoice = active
        if (active) {
            tts?.stop()
        }
    }

    /** Continuous headless 480p/720p stream: keeps 3A autofocus warm, feeds Loop A Fast OCR, and holds a dark-frame fallback. */
    fun onNavigationFrame(image: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        val needFallbackSnapshot = now - lastStreamCopyMs >= 500L
        val needFastOcr = isModelReady &&
                !isThinking &&
                !isListeningForVoice &&
                isFastLoopEnabled &&
                (now - lastFastOcrMs >= 2200L) &&
                isFastOcrBusy.compareAndSet(false, true)

        if (!needFallbackSnapshot && !needFastOcr) {
            image.close()
            return
        }

        val upright = try {
            image.use { proxy -> extractUprightBitmap(proxy) }
        } catch (e: Exception) {
            if (needFastOcr) isFastOcrBusy.set(false)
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

        if (needFastOcr) {
            lastFastOcrMs = now
            viewModelScope.launch(Dispatchers.Default) {
                try {
                    val page = ocrEngine.recognizeFastSigns(upright)
                    if (page.lines.isNotEmpty() && !isListeningForVoice && !isThinking) {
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
                    isFastOcrBusy.set(false)
                }
            }
        } else {
            upright.recycle()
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

        viewModelScope.launch(Dispatchers.Default) {
            try {
                val prepared = processCaptureWithPpOcr(capturedBitmap)
                Log.d(
                    "VisionAssist",
                    "PP-OCRv5 (${ocrBackend}) ${prepared.ocrMs}ms | angle=${prepared.orientationDeg}° | fallback=${prepared.usedFallbackStream} | cropped=${prepared.croppedImageBytes != null}",
                )
                deferred.complete(prepared)
            } catch (e: Exception) {
                Log.e("VisionAssist", "High-res prep failed", e)
                deferred.completeExceptionally(e)
            }
        }
    }

    /** Fallback entry if ImageCapture itself errored out: uses the warm stream frame seamlessly. */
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
            "Describe what is directly in front of me and read any important text."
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
                val useCrop = capture.croppedImageBytes != null && !isBroadSceneQuestion(question)
                val chosenImage = if (useCrop) capture.croppedImageBytes!! else capture.fullImageBytes

                val fullReply = StringBuilder()
                val sentenceBuffer = StringBuilder()
                var spokenFirstSentence = false

                llmManager.startNewPhotoSessionStream(
                    imageBytes = chosenImage,
                    ocrHints = capture.ocrHints,
                    userQuestion = question,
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
                val ocrPreview = capture.ocrHints
                    .replace("\n", " | ")
                    .take(120)
                    .ifBlank { "(none)" }

                hasActivePhoto = true
                statusText =
                    "${fullReply.toString().trim()}\n\n[$activeBackend | $srcTag-$cropTag: ${"%.1f".format(totalSec)}s | PP-OCRv5($ocrBackend): ${capture.ocrMs}ms]\nOCR: $ocrPreview"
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

    private suspend fun processCaptureWithPpOcr(
        initialBitmap: Bitmap,
        alreadyFallback: Boolean = false,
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
        // Skip cropping on a single tiny stray number like "10"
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
                val luma = (((px shr 16) and 0xFF) * 77 + ((px shr 8) and 0xFF) * 150 + (px and 0xFF) * 29) shr 8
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
        ocrEngine.close()
        llmManager.close()
        tts?.shutdown()
    }
}