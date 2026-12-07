package com.njbeats2008.visionassist

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.roundToInt
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext

data class OcrLineResult(
    val text: String,
    val confidence: Float,
    val box: Rect,
)

data class OcrPageResult(
    val lines: List<OcrLineResult>,
    val ocrMs: Long,
    val dominantRotationDeg: Int,
)

class PpOcrEngine {
    companion object {
        private const val DET_SIZE = 640
        private const val DET_PLANE = DET_SIZE * DET_SIZE
        private const val REC_H = 48
        private const val REC_W = 320
        private const val REC_PLANE = REC_H * REC_W

        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()

    private var environment: Environment? = null
    private var detModel: CompiledModel? = null
    private var recModel: CompiledModel? = null
    private var detInputs: List<TensorBuffer> = emptyList()
    private var detOutputs: List<TensorBuffer> = emptyList()
    private var recInputs: List<TensorBuffer> = emptyList()
    private var recOutputs: List<TensorBuffer> = emptyList()

    private var vocab: List<String> = emptyList()
    private var activeBackend: String = "UNINITIALIZED"
    private var loggedFormatOnce = false

    // Pre-allocated scratch arrays (single-threaded, zero per-frame GC churn)
    private val detPixels = IntArray(DET_PLANE)
    private val detInputFloats = FloatArray(3 * DET_PLANE)
    private val recInputFloats = FloatArray(3 * REC_PLANE)
    private val bfsVisited = ByteArray(DET_PLANE)
    private val bfsQueue = IntArray(DET_PLANE)

    suspend fun initialize(detPath: String, recPath: String, dictPath: String): String =
        withContext(dispatcher) {
            if (detModel != null && recModel != null) return@withContext activeBackend

            val dictLines = File(dictPath).readLines()
            // PP-OCRv5 CTC layout: index 0 = blank, 1..N = dict chars, N+1 = space
            vocab = buildList(dictLines.size + 2) {
                add("")
                addAll(dictLines)
                add(" ")
            }

            val env = environment ?: Environment.create().also { environment = it }

            val loadedBackend = try {
                loadModelsWithAccelerator(detPath, recPath, Accelerator.GPU, env)
                "GPU"
            } catch (e: Exception) {
                Log.w("VisionAssist", "PP-OCRv5 GPU init failed, falling back to CPU: ${e.message}")
                releaseModelsOnly()
                loadModelsWithAccelerator(detPath, recPath, Accelerator.CPU, env)
                "CPU"
            }

            // Warm up once so OpenCL/GPU shaders compile before the first user press
            detInputs[0].writeFloat(detInputFloats)
            detModel!!.run(detInputs, detOutputs)
            detOutputs[0].readFloat()

            recInputs[0].writeFloat(recInputFloats)
            recModel!!.run(recInputs, recOutputs)
            recOutputs[0].readFloat()

            activeBackend = loadedBackend
            Log.i("VisionAssist", "PP-OCRv5 ready on $loadedBackend (vocab=${vocab.size})")
            loadedBackend
        }

    private fun loadModelsWithAccelerator(
        detPath: String,
        recPath: String,
        accelerator: Accelerator,
        env: Environment,
    ) {
        val det = CompiledModel.create(detPath, CompiledModel.Options(accelerator), env)
        val rec = CompiledModel.create(recPath, CompiledModel.Options(accelerator), env)
        detModel = det
        recModel = rec
        detInputs = det.createInputBuffers()
        detOutputs = det.createOutputBuffers()
        recInputs = rec.createInputBuffers()
        recOutputs = rec.createOutputBuffers()
    }

    /** Full high-precision pass for Loop B: detects on 640x640, crops from full-res pixels. */
    suspend fun recognizeDetailed(fullResBitmap: Bitmap): OcrPageResult = withContext(dispatcher) {
        if (detModel == null || recModel == null) {
            return@withContext OcrPageResult(emptyList(), 0L, 0)
        }
        val start = SystemClock.elapsedRealtime()
        val boxes = detectTextBoxes(fullResBitmap, maxBoxes = 20)
        if (boxes.isEmpty()) {
            Log.d("VisionAssist", "PP-OCRv5 det found 0 boxes")
            return@withContext OcrPageResult(emptyList(), SystemClock.elapsedRealtime() - start, 0)
        }

        val results = mutableListOf<OcrLineResult>()
        val angleVotes = mutableMapOf(0 to 0f, 90 to 0f, 180 to 0f, 270 to 0f)

        // Check if the first few horizontal boxes read much better upside down (180°)
        val horizontalBoxes = boxes.filter { it.width() >= it.height() * 0.7f }
        var pageUpsideDown = false
        if (horizontalBoxes.isNotEmpty()) {
            var score0 = 0f
            var score180 = 0f
            for (box in horizontalBoxes.take(3)) {
                val crop = safeCrop(fullResBitmap, box) ?: continue
                try {
                    val (t0, c0) = recognizeCrop(crop)
                    if (t0.length >= 2) score0 += c0 * t0.length
                    if (c0 < 0.72f) {
                        val flipped = rotateBitmap(crop, 180)
                        try {
                            val (t180, c180) = recognizeCrop(flipped)
                            if (t180.length >= 2) score180 += c180 * t180.length
                        } finally {
                            flipped.recycle()
                        }
                    }
                } finally {
                    crop.recycle()
                }
            }
            if (score180 > score0 * 1.25f && score180 > 1.5f) {
                pageUpsideDown = true
            }
        }

        for (box in boxes) {
            val crop = safeCrop(fullResBitmap, box) ?: continue
            try {
                val isVertical = box.height() > box.width() * 1.4f
                val best = if (isVertical) {
                    readBestOfAngles(crop, intArrayOf(90, 270), allowContrastRetry = true)
                } else {
                    val primaryAngle = if (pageUpsideDown) 180 else 0
                    readBestOfAngles(crop, intArrayOf(primaryAngle), allowContrastRetry = true)
                }

                if (best.text.length >= 2 && best.confidence >= 0.45f) {
                    results.add(OcrLineResult(best.text, best.confidence, box))
                    angleVotes[best.angle] =
                        (angleVotes[best.angle] ?: 0f) + best.text.length * best.confidence
                }
            } finally {
                crop.recycle()
            }
        }

        val sorted = sortReadingOrder(results)
        val dominantDeg = angleVotes.maxByOrNull { it.value }?.takeIf { it.value > 0f }?.key ?: 0
        val elapsedMs = SystemClock.elapsedRealtime() - start
        Log.d(
            "VisionAssist",
            "PP-OCRv5 det=${boxes.size} boxes -> kept=${sorted.size} lines in ${elapsedMs}ms",
        )
        OcrPageResult(
            lines = sorted,
            ocrMs = elapsedMs,
            dominantRotationDeg = dominantDeg,
        )
    }

    /** Lightweight pass for Loop A walking sign reading (top 4 largest boxes, 0° only). */
    suspend fun recognizeFastSigns(bitmap: Bitmap): OcrPageResult = withContext(dispatcher) {
        if (detModel == null || recModel == null) {
            return@withContext OcrPageResult(emptyList(), 0L, 0)
        }
        val start = SystemClock.elapsedRealtime()
        val boxes = detectTextBoxes(bitmap, maxBoxes = 10)
            .filter { it.width() >= it.height() && it.height() >= 20 }
            .sortedByDescending { it.width() * it.height() }
            .take(4)

        val results = mutableListOf<OcrLineResult>()
        for (box in boxes) {
            val crop = safeCrop(bitmap, box) ?: continue
            try {
                val (text, conf) = recognizeCrop(crop)
                val letters = text.count { it.isLetter() }
                if (text.length >= 3 && letters >= 2 && conf >= 0.78f) {
                    results.add(OcrLineResult(text, conf, box))
                }
            } finally {
                crop.recycle()
            }
        }

        OcrPageResult(
            lines = sortReadingOrder(results),
            ocrMs = SystemClock.elapsedRealtime() - start,
            dominantRotationDeg = 0,
        )
    }

    private data class AngleRead(val text: String, val confidence: Float, val angle: Int)

    private fun readBestOfAngles(
        crop: Bitmap,
        angles: IntArray,
        allowContrastRetry: Boolean,
    ): AngleRead {
        var best = AngleRead("", 0f, angles[0])
        for (angle in angles) {
            val oriented = if (angle == 0) crop else rotateBitmap(crop, angle)
            try {
                var (text, conf) = recognizeCrop(oriented)
                // Foil-glare fallback: boost local contrast if the first read is uncertain
                if (allowContrastRetry && (conf < 0.70f || text.length < 2)) {
                    val enhanced = stretchContrast(oriented)
                    try {
                        val (eText, eConf) = recognizeCrop(enhanced)
                        if (eConf * eText.length > conf * text.length) {
                            text = eText
                            conf = eConf
                        }
                    } finally {
                        enhanced.recycle()
                    }
                }
                if (conf * text.length > best.confidence * best.text.length) {
                    best = AngleRead(text, conf, angle)
                }
            } finally {
                if (oriented !== crop) oriented.recycle()
            }
        }
        return best
    }

    private fun detectTextBoxes(source: Bitmap, maxBoxes: Int): List<Rect> {
        val scaled = Bitmap.createScaledBitmap(source, DET_SIZE, DET_SIZE, true)
        try {
            scaled.getPixels(detPixels, 0, DET_SIZE, 0, 0, DET_SIZE, DET_SIZE)
        } finally {
            if (scaled !== source) scaled.recycle()
        }

        for (i in 0 until DET_PLANE) {
            val px = detPixels[i]
            val r = ((px shr 16) and 0xFF) / 255f
            val g = ((px shr 8) and 0xFF) / 255f
            val b = (px and 0xFF) / 255f
            detInputFloats[i] = (r - MEAN_R) / STD_R
            detInputFloats[DET_PLANE + i] = (g - MEAN_G) / STD_G
            detInputFloats[2 * DET_PLANE + i] = (b - MEAN_B) / STD_B
        }

        detInputs[0].writeFloat(detInputFloats)
        detModel!!.run(detInputs, detOutputs)
        val probMap = detOutputs[0].readFloat()
        if (probMap.size < DET_PLANE) return emptyList()

        return extractBoxesFromProbMap(probMap, source.width, source.height, maxBoxes)
    }

    private fun extractBoxesFromProbMap(
        probMap: FloatArray,
        origW: Int,
        origH: Int,
        maxBoxes: Int,
    ): List<Rect> {
        bfsVisited.fill(0)
        val candidates = mutableListOf<Pair<Float, Rect>>()
        val scaleX = origW.toFloat() / DET_SIZE
        val scaleY = origH.toFloat() / DET_SIZE

        val thresh = 0.25f
        val boxMeanThresh = 0.45f

        for (y in 0 until DET_SIZE) {
            val rowOffset = y * DET_SIZE
            for (x in 0 until DET_SIZE) {
                val startIdx = rowOffset + x
                if (bfsVisited[startIdx] != 0.toByte() || probMap[startIdx] < thresh) continue

                var head = 0
                var tail = 0
                bfsQueue[tail++] = startIdx
                bfsVisited[startIdx] = 1

                var minX = x
                var maxX = x
                var minY = y
                var maxY = y
                var count = 0
                var probSum = 0f

                while (head < tail) {
                    val idx = bfsQueue[head++]
                    val cy = idx / DET_SIZE
                    val cx = idx - cy * DET_SIZE

                    count++
                    probSum += probMap[idx]
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    if (cx > 0) {
                        val n = idx - 1
                        if (bfsVisited[n] == 0.toByte() && probMap[n] >= thresh) {
                            bfsVisited[n] = 1
                            bfsQueue[tail++] = n
                        }
                    }
                    if (cx + 1 < DET_SIZE) {
                        val n = idx + 1
                        if (bfsVisited[n] == 0.toByte() && probMap[n] >= thresh) {
                            bfsVisited[n] = 1
                            bfsQueue[tail++] = n
                        }
                    }
                    if (cy > 0) {
                        val n = idx - DET_SIZE
                        if (bfsVisited[n] == 0.toByte() && probMap[n] >= thresh) {
                            bfsVisited[n] = 1
                            bfsQueue[tail++] = n
                        }
                    }
                    if (cy + 1 < DET_SIZE) {
                        val n = idx + DET_SIZE
                        if (bfsVisited[n] == 0.toByte() && probMap[n] >= thresh) {
                            bfsVisited[n] = 1
                            bfsQueue[tail++] = n
                        }
                    }
                }

                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (count < 12 || bw < 4 || bh < 4) continue

                val meanScore = probSum / count
                if (meanScore < boxMeanThresh) continue

                // DBNet unclip expansion proportional to area/perimeter
                val area = bw.toFloat() * bh.toFloat()
                val perimeter = 2f * (bw + bh)
                val expand = (area * 1.6f / perimeter).coerceIn(3f, 28f)

                val left = ((minX - expand) * scaleX).roundToInt().coerceIn(0, origW - 1)
                val top = ((minY - expand) * scaleY).roundToInt().coerceIn(0, origH - 1)
                val right = ((maxX + 1 + expand) * scaleX).roundToInt().coerceIn(left + 1, origW)
                val bottom = ((maxY + 1 + expand) * scaleY).roundToInt().coerceIn(top + 1, origH)

                if (right - left >= 10 && bottom - top >= 10) {
                    // Gently prefer prominent brand/heading text over microscopic fine print
                    val rankScore = meanScore * ln(area.toDouble() + 1.0).toFloat()
                    candidates.add(rankScore to Rect(left, top, right, bottom))
                }
            }
        }

        return candidates
            .sortedByDescending { it.first }
            .take(maxBoxes)
            .map { it.second }
    }

    private fun recognizeCrop(crop: Bitmap): Pair<String, Float> {
        val ratio = crop.width.toFloat() / max(1, crop.height).toFloat()
        val resizedW = (REC_H * ratio).roundToInt().coerceIn(1, REC_W)
        val resized = Bitmap.createScaledBitmap(crop, resizedW, REC_H, true)
        val pixels = IntArray(resizedW * REC_H)
        try {
            resized.getPixels(pixels, 0, resizedW, 0, 0, resizedW, REC_H)
        } finally {
            if (resized !== crop) resized.recycle()
        }

        recInputFloats.fill(0f)
        for (y in 0 until REC_H) {
            val srcRow = y * resizedW
            val dstRow = y * REC_W
            for (x in 0 until resizedW) {
                val px = pixels[srcRow + x]
                val dstIdx = dstRow + x
                recInputFloats[dstIdx] = (((px shr 16) and 0xFF) / 255f - 0.5f) / 0.5f
                recInputFloats[REC_PLANE + dstIdx] = (((px shr 8) and 0xFF) / 255f - 0.5f) / 0.5f
                recInputFloats[2 * REC_PLANE + dstIdx] = ((px and 0xFF) / 255f - 0.5f) / 0.5f
            }
        }

        recInputs[0].writeFloat(recInputFloats)
        recModel!!.run(recInputs, recOutputs)
        val rawOutput = recOutputs[0].readFloat()
        return decodeCtc(rawOutput)
    }

    private fun decodeCtc(raw: FloatArray): Pair<String, Float> {
        val numClasses = vocab.size
        if (numClasses == 0 || raw.size < numClasses) return "" to 0f
        val timeSteps = raw.size / numClasses

        val sb = StringBuilder()
        var prevIdx = 0
        var confSum = 0f
        var charCount = 0

        for (t in 0 until timeSteps) {
            val base = t * numClasses
            var bestIdx = 0
            var bestVal = raw[base]
            var rowMin = bestVal
            var rowSum = bestVal

            for (c in 1 until numClasses) {
                val v = raw[base + c]
                rowSum += v
                if (v < rowMin) rowMin = v
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }

            if (bestIdx != 0 && bestIdx != prevIdx) {
                val token = vocab[bestIdx]
                if (token.isNotEmpty()) {
                    // Auto-detect post-softmax probabilities [0, 1] vs raw logits
                    val alreadyProbabilities =
                        rowMin >= -0.02f && bestVal <= 1.02f && rowSum in 0.80f..1.20f

                    val prob = if (alreadyProbabilities) {
                        bestVal.coerceIn(0f, 1f)
                    } else {
                        var sumExp = 0.0
                        for (c in 0 until numClasses) {
                            val diff = raw[base + c] - bestVal
                            if (diff > -15f) sumExp += exp(diff.toDouble())
                        }
                        (1.0 / sumExp).toFloat()
                    }

                    if (!loggedFormatOnce) {
                        loggedFormatOnce = true
                        Log.i(
                            "VisionAssist",
                            "PP-OCRv5 rec format: probs=$alreadyProbabilities (best=$bestVal, min=$rowMin, sum=$rowSum, T=$timeSteps)",
                        )
                    }

                    sb.append(token)
                    confSum += prob
                    charCount++
                }
            }
            prevIdx = bestIdx
        }

        val text = sb.toString().trim()
        val avgConf = if (charCount > 0) confSum / charCount else 0f
        return text to avgConf
    }

    /** Fast percentile contrast stretch to pull faint embossed foil text out of glare. */
    private fun stretchContrast(source: Bitmap): Bitmap {
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        val hist = IntArray(256)
        for (px in pixels) {
            val luma =
                ((((px shr 16) and 0xFF) * 77 + ((px shr 8) and 0xFF) * 150 + (px and 0xFF) * 29) shr 8)
            hist[luma]++
        }

        val total = pixels.size
        val lowCut = (total * 0.03f).toInt()
        val highCut = (total * 0.97f).toInt()
        var acc = 0
        var lo = 0
        var hi = 255
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= lowCut) {
                lo = i
                break
            }
        }
        acc = 0
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= highCut) {
                hi = i
                break
            }
        }

        val span = max(1, hi - lo)
        val out = IntArray(pixels.size)
        for (i in pixels.indices) {
            val px = pixels[i]
            val r = (((((px shr 16) and 0xFF) - lo) * 255) / span).coerceIn(0, 255)
            val g = (((((px shr 8) and 0xFF) - lo) * 255) / span).coerceIn(0, 255)
            val b = ((((px and 0xFF) - lo) * 255) / span).coerceIn(0, 255)
            out[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }

        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun safeCrop(source: Bitmap, box: Rect): Bitmap? {
        val l = box.left.coerceIn(0, source.width - 1)
        val t = box.top.coerceIn(0, source.height - 1)
        val r = box.right.coerceIn(l + 1, source.width)
        val b = box.bottom.coerceIn(t + 1, source.height)
        val w = r - l
        val h = b - t
        if (w < 6 || h < 6) return null
        return Bitmap.createBitmap(source, l, t, w, h)
    }

    private fun rotateBitmap(source: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return source
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun sortReadingOrder(lines: List<OcrLineResult>): List<OcrLineResult> {
        if (lines.size <= 1) return lines
        val avgHeight = lines.map { it.box.height() }.average().toFloat().coerceAtLeast(16f)
        val rowBucket = (avgHeight * 0.65f).toInt().coerceAtLeast(12)
        return lines.sortedWith(
            compareBy<OcrLineResult> { it.box.centerY() / rowBucket }
                .thenBy { it.box.left }
        )
    }

    private fun releaseModelsOnly() {
        detInputs.forEach { it.close() }
        detOutputs.forEach { it.close() }
        recInputs.forEach { it.close() }
        recOutputs.forEach { it.close() }
        detInputs = emptyList()
        detOutputs = emptyList()
        recInputs = emptyList()
        recOutputs = emptyList()
        detModel?.close()
        recModel?.close()
        detModel = null
        recModel = null
    }

    fun close() {
        executor.execute {
            releaseModelsOnly()
            environment?.close()
            environment = null
        }
        executor.shutdown()
    }
}