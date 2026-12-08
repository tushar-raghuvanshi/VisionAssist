package com.njbeats2008.visionassist

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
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

private data class OrientedBox(
    val centerX: Float,
    val centerY: Float,
    val widthPx: Int,
    val heightPx: Int,
    val angleDeg: Float,
    val boundingRect: Rect,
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
        private const val NEUTRAL_PAD_COLOR = 0xFF808080.toInt()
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
    private var isPostSoftmax: Boolean? = null

    private val detPixels = IntArray(DET_PLANE)
    private val detInputFloats = FloatArray(3 * DET_PLANE)
    private val recInputFloats = FloatArray(3 * REC_PLANE)
    private val bfsVisited = ByteArray(DET_PLANE)
    private val bfsQueue = IntArray(DET_PLANE)
    private val deskewPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)

    suspend fun initialize(detPath: String, recPath: String, dictPath: String): String =
        withContext(dispatcher) {
            if (detModel != null && recModel != null) return@withContext activeBackend

            val dictLines = File(dictPath).readLines()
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

    /**
     * Multi-scale Loop B OCR:
     * 1) Full-frame DBNet detection captures large/long text intact across the entire image.
     * 2) 2x2 overlapping high-res tiles capture small edge/corner text and separate stacked small lines.
     * 3) PCA-oriented single-pass upscaled deskewing feeds sharp, level lines to SVTRv2.
     */
    suspend fun recognizeDetailed(fullResBitmap: Bitmap): OcrPageResult = withContext(dispatcher) {
        if (detModel == null || recModel == null) {
            return@withContext OcrPageResult(emptyList(), 0L, 0)
        }
        val start = SystemClock.elapsedRealtime()
        val fullBoxes = detectOrientedBoxes(
            source = fullResBitmap,
            maxBoxes = 22,
            unclipRatio = 1.32f,
            thresh = 0.24f,
            boxMeanThresh = 0.46f,
        )

        val combinedBoxes = if (fullResBitmap.width >= 1100 && fullResBitmap.height >= 800) {
            if (fullBoxes.isEmpty()) {
                // Fast check on center 55% for distant/small objects before concluding scene is text-free
                val cw = (fullResBitmap.width * 0.55f).roundToInt()
                val ch = (fullResBitmap.height * 0.55f).roundToInt()
                val centerRoi = Rect(
                    (fullResBitmap.width - cw) / 2,
                    (fullResBitmap.height - ch) / 2,
                    (fullResBitmap.width + cw) / 2,
                    (fullResBitmap.height + ch) / 2,
                )
                detectBoxesInRoi(fullResBitmap, centerRoi, maxBoxes = 16, unclipRatio = 1.25f)
            } else {
                // Full 2x2 overlapping high-res grid so small text anywhere (center or edges) is captured
                val tileBoxes = mutableListOf<OrientedBox>()
                val tileW = (fullResBitmap.width * 0.60f).roundToInt()
                val tileH = (fullResBitmap.height * 0.60f).roundToInt()
                val xs = intArrayOf(0, fullResBitmap.width - tileW)
                val ys = intArrayOf(0, fullResBitmap.height - tileH)
                for (ty in ys) {
                    for (tx in xs) {
                        val roi = Rect(tx, ty, tx + tileW, ty + tileH)
                        tileBoxes.addAll(
                            detectBoxesInRoi(fullResBitmap, roi, maxBoxes = 16, unclipRatio = 1.24f)
                        )
                    }
                }
                mergeMultiScaleBoxes(fullBoxes, tileBoxes, maxBoxes = 26)
            }
        } else {
            fullBoxes
        }

        if (combinedBoxes.isEmpty()) {
            return@withContext OcrPageResult(emptyList(), SystemClock.elapsedRealtime() - start, 0)
        }

        val results = mutableListOf<OcrLineResult>()
        val angleVotes = mutableMapOf(0 to 0f, 90 to 0f, 180 to 0f, 270 to 0f)
        val allowContrastRetry = combinedBoxes.size <= 18

        // Probe first 3 near-horizontal lines to detect if the overall object is upside down (180 deg)
        val flatBoxes = combinedBoxes.filter { abs(it.angleDeg) <= 45f }
        var pageUpsideDown = false
        if (flatBoxes.isNotEmpty()) {
            var score0 = 0f
            var score180 = 0f
            for (obb in flatBoxes.take(3)) {
                val crop = extractDeskewedCrop(fullResBitmap, obb) ?: continue
                try {
                    val (t0, c0) = recognizeCrop(crop)
                    if (t0.length >= 2) score0 += c0 * t0.length
                    if (c0 < 0.72f && t0.isNotEmpty()) {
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

        for (obb in combinedBoxes) {
            val crop = extractDeskewedCrop(fullResBitmap, obb) ?: continue
            try {
                val isSteep = abs(obb.angleDeg) > 45f
                val best = if (isSteep) {
                    readDeskewedCrop(
                        crop = crop,
                        defaultFlip = 0,
                        tryOppositeFlip = true,
                        allowContrastRetry = allowContrastRetry,
                        retryContrastOnEmpty = false,
                    )
                } else {
                    val defFlip = if (pageUpsideDown) 180 else 0
                    readDeskewedCrop(
                        crop = crop,
                        defaultFlip = defFlip,
                        tryOppositeFlip = false,
                        allowContrastRetry = allowContrastRetry,
                        retryContrastOnEmpty = false,
                    )
                }

                val cleaned = cleanOcrLine(best.text)
                if (cleaned.length >= 2 && best.confidence >= 0.48f) {
                    results.add(OcrLineResult(cleaned, best.confidence, obb.boundingRect))
                    val qDeg = quantizeClockwise90(-obb.angleDeg + best.flipDeg)
                    angleVotes[qDeg] = (angleVotes[qDeg] ?: 0f) + cleaned.length * best.confidence
                }
            } finally {
                crop.recycle()
            }
        }

        val dominantDeg = angleVotes.maxByOrNull { it.value }?.takeIf { it.value > 0f }?.key ?: 0
        val sorted = sortReadingOrder(results, dominantDeg)
        val elapsedMs = SystemClock.elapsedRealtime() - start
        Log.d(
            "VisionAssist",
            "PP-OCRv5 full=${fullBoxes.size} merged=${combinedBoxes.size} -> kept=${sorted.size} (rot=${dominantDeg}°) in ${elapsedMs}ms",
        )
        OcrPageResult(
            lines = sorted,
            ocrMs = elapsedMs,
            dominantRotationDeg = dominantDeg,
        )
    }

    /**
     * Focused tight-unclip (1.12f) + contrast-fallback pass on a cropped 5MP stamp/label patch.
     * Separates densely stacked lines (dates, batch codes, prices) and handles faint/glare text.
     */
    suspend fun recognizeFocusedLabelPatch(patchBitmap: Bitmap): OcrPageResult =
        withContext(dispatcher) {
            if (detModel == null || recModel == null) {
                return@withContext OcrPageResult(emptyList(), 0L, 0)
            }
            val start = SystemClock.elapsedRealtime()
            val rawBoxes = detectOrientedBoxes(
                source = patchBitmap,
                maxBoxes = 14,
                unclipRatio = 1.12f,
                thresh = 0.20f,
                boxMeanThresh = 0.38f,
            )

            val boxes = if (rawBoxes.size < 5 && patchBitmap.width >= 32 && patchBitmap.height >= 32) {
                val enhanced = stretchContrast(patchBitmap)
                try {
                    val enhBoxes = detectOrientedBoxes(
                        source = enhanced,
                        maxBoxes = 14,
                        unclipRatio = 1.12f,
                        thresh = 0.20f,
                        boxMeanThresh = 0.38f,
                    )
                    deduplicateOrientedBoxes(rawBoxes + enhBoxes, maxBoxes = 14)
                } finally {
                    enhanced.recycle()
                }
            } else {
                rawBoxes
            }

            if (boxes.isEmpty()) {
                return@withContext OcrPageResult(emptyList(), SystemClock.elapsedRealtime() - start, 0)
            }

            val results = mutableListOf<OcrLineResult>()
            val angleVotes = mutableMapOf(0 to 0f, 90 to 0f, 180 to 0f, 270 to 0f)

            for (obb in boxes) {
                val crop = extractDeskewedCrop(patchBitmap, obb) ?: continue
                try {
                    val best = readDeskewedCrop(
                        crop = crop,
                        defaultFlip = 0,
                        tryOppositeFlip = true,
                        allowContrastRetry = true,
                        retryContrastOnEmpty = true,
                    )

                    val cleaned = cleanOcrLine(best.text)
                    if (cleaned.length >= 2 && best.confidence >= 0.42f) {
                        results.add(OcrLineResult(cleaned, best.confidence, obb.boundingRect))
                        val qDeg = quantizeClockwise90(-obb.angleDeg + best.flipDeg)
                        angleVotes[qDeg] = (angleVotes[qDeg] ?: 0f) + cleaned.length * best.confidence
                    }
                } finally {
                    crop.recycle()
                }
            }

            val dominantDeg = angleVotes.maxByOrNull { it.value }?.takeIf { it.value > 0f }?.key ?: 0
            val sorted = sortReadingOrder(results, dominantDeg)
            val elapsedMs = SystemClock.elapsedRealtime() - start
            Log.d(
                "VisionAssist",
                "PP-OCRv5 LabelZoom boxes=${boxes.size} -> kept=${sorted.size} (rot=${dominantDeg}°) in ${elapsedMs}ms",
            )
            OcrPageResult(
                lines = sorted,
                ocrMs = elapsedMs,
                dominantRotationDeg = dominantDeg,
            )
        }

    /** Lightweight pass for Loop A walking sign reading (top 4 prominent horizontal boxes). */
    suspend fun recognizeFastSigns(bitmap: Bitmap): OcrPageResult = withContext(dispatcher) {
        if (detModel == null || recModel == null) {
            return@withContext OcrPageResult(emptyList(), 0L, 0)
        }
        val start = SystemClock.elapsedRealtime()
        val boxes = detectOrientedBoxes(
            source = bitmap,
            maxBoxes = 10,
            unclipRatio = 1.40f,
            thresh = 0.25f,
            boxMeanThresh = 0.50f,
        )
            .filter { abs(it.angleDeg) <= 30f && it.heightPx >= 22 }
            .sortedByDescending { it.widthPx * it.heightPx }
            .take(4)

        val results = mutableListOf<OcrLineResult>()
        for (obb in boxes) {
            val crop = extractDeskewedCrop(bitmap, obb) ?: continue
            try {
                val (rawText, conf) = recognizeCrop(crop)
                val text = cleanOcrLine(rawText)
                val letters = text.count { it.isLetter() }
                if (text.length >= 3 && letters >= 2 && conf >= 0.82f) {
                    results.add(OcrLineResult(text, conf, obb.boundingRect))
                }
            } finally {
                crop.recycle()
            }
        }

        OcrPageResult(
            lines = sortReadingOrder(results, 0),
            ocrMs = SystemClock.elapsedRealtime() - start,
            dominantRotationDeg = 0,
        )
    }

    private fun detectBoxesInRoi(
        source: Bitmap,
        roi: Rect,
        maxBoxes: Int,
        unclipRatio: Float,
    ): List<OrientedBox> {
        val tileCrop = safeCropRect(source, roi) ?: return emptyList()
        return try {
            val localBoxes = detectOrientedBoxes(
                source = tileCrop,
                maxBoxes = maxBoxes,
                unclipRatio = unclipRatio,
                thresh = 0.23f,
                boxMeanThresh = 0.45f,
            )
            localBoxes.map { obb ->
                OrientedBox(
                    centerX = obb.centerX + roi.left,
                    centerY = obb.centerY + roi.top,
                    widthPx = obb.widthPx,
                    heightPx = obb.heightPx,
                    angleDeg = obb.angleDeg,
                    boundingRect = Rect(
                        (obb.boundingRect.left + roi.left).coerceIn(0, source.width - 1),
                        (obb.boundingRect.top + roi.top).coerceIn(0, source.height - 1),
                        (obb.boundingRect.right + roi.left).coerceIn(1, source.width),
                        (obb.boundingRect.bottom + roi.top).coerceIn(1, source.height),
                    ),
                )
            }
        } finally {
            tileCrop.recycle()
        }
    }

    /**
     * Fuses full-frame and high-res tile detections:
     * - Replaces a full-frame box if >= 2 thinner non-overlapping tile boxes sit inside it (un-merges stacked small lines).
     * - Preserves full-frame boxes for intact long lines spanning tile seams.
     * - Adds newly discovered small boxes from anywhere in the 2x2 grid.
     */
    private fun mergeMultiScaleBoxes(
        fullBoxes: List<OrientedBox>,
        rawTileBoxes: List<OrientedBox>,
        maxBoxes: Int,
    ): List<OrientedBox> {
        val cleanTiles = deduplicateOrientedBoxes(
            rawTileBoxes.sortedByDescending { it.boundingRect.width() * it.boundingRect.height() },
            maxBoxes = 48,
        )

        val keptFull = mutableListOf<OrientedBox>()
        for (fb in fullBoxes) {
            val fRect = fb.boundingRect
            val containedThinTiles = cleanTiles.filter { tb ->
                val tRect = tb.boundingRect
                val interArea = intersectionArea(fRect, tRect)
                val tArea = max(1, tRect.width() * tRect.height()).toFloat()
                (interArea / tArea) > 0.60f && tb.heightPx < fb.heightPx * 0.72f
            }
            if (containedThinTiles.size < 2) {
                keptFull.add(fb)
            }
        }

        val merged = keptFull.toMutableList()
        for (tb in cleanTiles) {
            val tRect = tb.boundingRect
            val tArea = max(1, tRect.width() * tRect.height()).toFloat()
            val duplicate = merged.any { existing ->
                val eRect = existing.boundingRect
                val interArea = intersectionArea(tRect, eRect)
                if (interArea <= 0f) {
                    false
                } else {
                    val eArea = max(1, eRect.width() * eRect.height()).toFloat()
                    val iou = interArea / (tArea + eArea - interArea)
                    val selfOverlap = interArea / tArea
                    val existingOverlap = interArea / eArea
                    iou > 0.30f || selfOverlap > 0.55f || existingOverlap > 0.70f
                }
            }
            if (!duplicate) {
                merged.add(tb)
                if (merged.size >= maxBoxes) break
            }
        }
        return merged.take(maxBoxes)
    }

    private fun deduplicateOrientedBoxes(boxes: List<OrientedBox>, maxBoxes: Int): List<OrientedBox> {
        val result = mutableListOf<OrientedBox>()
        for (cand in boxes) {
            val cRect = cand.boundingRect
            val cArea = max(1, cRect.width() * cRect.height()).toFloat()
            val duplicate = result.any { existing ->
                val eRect = existing.boundingRect
                val interArea = intersectionArea(cRect, eRect)
                if (interArea <= 0f) {
                    false
                } else {
                    val eArea = max(1, eRect.width() * eRect.height()).toFloat()
                    val iou = interArea / (cArea + eArea - interArea)
                    val selfOverlap = interArea / cArea
                    iou > 0.30f || selfOverlap > 0.65f
                }
            }
            if (!duplicate) {
                result.add(cand)
                if (result.size >= maxBoxes) break
            }
        }
        return result
    }

    private fun intersectionArea(a: Rect, b: Rect): Float {
        val l = max(a.left, b.left)
        val t = max(a.top, b.top)
        val r = min(a.right, b.right)
        val bot = min(a.bottom, b.bottom)
        if (r <= l || bot <= t) return 0f
        return (r - l).toFloat() * (bot - t).toFloat()
    }

    private data class DeskewRead(val text: String, val confidence: Float, val flipDeg: Int)

    private fun readDeskewedCrop(
        crop: Bitmap,
        defaultFlip: Int,
        tryOppositeFlip: Boolean,
        allowContrastRetry: Boolean,
        retryContrastOnEmpty: Boolean,
    ): DeskewRead {
        val primary = recognizeWithOptionalContrast(
            crop = crop,
            flipDeg = defaultFlip,
            allowContrastRetry = allowContrastRetry,
            retryContrastOnEmpty = retryContrastOnEmpty,
        )
        if (!tryOppositeFlip || (primary.confidence >= 0.74f && primary.text.length >= 3)) {
            return primary
        }
        if (!retryContrastOnEmpty && primary.text.isEmpty()) {
            return primary
        }

        val altFlip = if (defaultFlip == 0) 180 else 0
        val secondary = recognizeWithOptionalContrast(
            crop = crop,
            flipDeg = altFlip,
            allowContrastRetry = allowContrastRetry,
            retryContrastOnEmpty = false,
        )
        return if (secondary.confidence * secondary.text.length > primary.confidence * primary.text.length) {
            secondary
        } else {
            primary
        }
    }

    private fun recognizeWithOptionalContrast(
        crop: Bitmap,
        flipDeg: Int,
        allowContrastRetry: Boolean,
        retryContrastOnEmpty: Boolean,
    ): DeskewRead {
        val oriented = if (flipDeg == 0) crop else rotateBitmap(crop, flipDeg)
        try {
            var (text, conf) = recognizeCrop(oriented)
            val worthContrastRetry = allowContrastRetry &&
                    conf < 0.65f &&
                    (text.isNotEmpty() || retryContrastOnEmpty)
            if (worthContrastRetry) {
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
            return DeskewRead(text, conf, flipDeg)
        } finally {
            if (oriented !== crop) oriented.recycle()
        }
    }

    /** Single-pass bilinear deskew and upscale to >= 48px height so small text avoids double resampling blur. */
    private fun extractDeskewedCrop(source: Bitmap, obb: OrientedBox): Bitmap? {
        if (obb.widthPx < 6 || obb.heightPx < 6) return null
        val targetScale = if (obb.heightPx < REC_H) {
            min(3.0f, REC_H.toFloat() / obb.heightPx.toFloat())
        } else {
            1.0f
        }
        val outW = (obb.widthPx * targetScale).roundToInt().coerceIn(8, 2400)
        val outH = (obb.heightPx * targetScale).roundToInt().coerceIn(8, 600)

        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(NEUTRAL_PAD_COLOR)
        val matrix = Matrix().apply {
            postTranslate(-obb.centerX, -obb.centerY)
            postRotate(-obb.angleDeg)
            if (targetScale != 1.0f) postScale(targetScale, targetScale)
            postTranslate(outW * 0.5f, outH * 0.5f)
        }
        canvas.drawBitmap(source, matrix, deskewPaint)
        return out
    }

    private fun quantizeClockwise90(rawDeg: Float): Int {
        val norm = ((rawDeg % 360f) + 360f) % 360f
        return (((norm + 45f).toInt() / 90) * 90) % 360
    }

    private fun detectOrientedBoxes(
        source: Bitmap,
        maxBoxes: Int,
        unclipRatio: Float = 1.32f,
        thresh: Float = 0.24f,
        boxMeanThresh: Float = 0.46f,
    ): List<OrientedBox> {
        val scale = min(DET_SIZE.toFloat() / source.width, DET_SIZE.toFloat() / source.height)
        val newW = (source.width * scale).roundToInt().coerceIn(1, DET_SIZE)
        val newH = (source.height * scale).roundToInt().coerceIn(1, DET_SIZE)

        val scaled = Bitmap.createScaledBitmap(source, newW, newH, true)
        try {
            scaled.getPixels(detPixels, 0, newW, 0, 0, newW, newH)
        } finally {
            if (scaled !== source) scaled.recycle()
        }

        detInputFloats.fill(0f)
        for (y in 0 until newH) {
            val srcRow = y * newW
            val dstRow = y * DET_SIZE
            for (x in 0 until newW) {
                val px = detPixels[srcRow + x]
                val dstIdx = dstRow + x
                val r = ((px shr 16) and 0xFF) / 255f
                val g = ((px shr 8) and 0xFF) / 255f
                val b = (px and 0xFF) / 255f
                detInputFloats[dstIdx] = (r - MEAN_R) / STD_R
                detInputFloats[DET_PLANE + dstIdx] = (g - MEAN_G) / STD_G
                detInputFloats[2 * DET_PLANE + dstIdx] = (b - MEAN_B) / STD_B
            }
        }

        detInputs[0].writeFloat(detInputFloats)
        detModel!!.run(detInputs, detOutputs)
        val probMap = detOutputs[0].readFloat()
        if (probMap.size < DET_PLANE) return emptyList()

        return extractOrientedBoxesFromProbMap(
            probMap = probMap,
            activeW = newW,
            activeH = newH,
            invScale = 1f / scale,
            origW = source.width,
            origH = source.height,
            maxBoxes = maxBoxes,
            unclipRatio = unclipRatio,
            thresh = thresh,
            boxMeanThresh = boxMeanThresh,
        )
    }

    private fun extractOrientedBoxesFromProbMap(
        probMap: FloatArray,
        activeW: Int,
        activeH: Int,
        invScale: Float,
        origW: Int,
        origH: Int,
        maxBoxes: Int,
        unclipRatio: Float,
        thresh: Float,
        boxMeanThresh: Float,
    ): List<OrientedBox> {
        bfsVisited.fill(0)
        val candidates = mutableListOf<Pair<Float, OrientedBox>>()

        for (y in 0 until activeH) {
            val rowOffset = y * DET_SIZE
            for (x in 0 until activeW) {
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
                var sumX = 0.0
                var sumY = 0.0
                var probSum = 0f

                while (head < tail) {
                    val idx = bfsQueue[head++]
                    val cy = idx / DET_SIZE
                    val cx = idx - cy * DET_SIZE

                    sumX += cx
                    sumY += cy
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
                    if (cx + 1 < activeW) {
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
                    if (cy + 1 < activeH) {
                        val n = idx + DET_SIZE
                        if (bfsVisited[n] == 0.toByte() && probMap[n] >= thresh) {
                            bfsVisited[n] = 1
                            bfsQueue[tail++] = n
                        }
                    }
                }

                val count = tail
                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (count < 8 || bw < 3 || bh < 3) continue

                val meanScore = probSum / count
                if (meanScore < boxMeanThresh) continue

                val meanX = (sumX / count).toFloat()
                val meanY = (sumY / count).toFloat()
                var cxx = 0.0
                var cyy = 0.0
                var cxy = 0.0
                for (k in 0 until count) {
                    val idx = bfsQueue[k]
                    val py = idx / DET_SIZE
                    val px = idx - py * DET_SIZE
                    val dx = px - meanX
                    val dy = py - meanY
                    cxx += dx * dx
                    cyy += dy * dy
                    cxy += dx * dy
                }

                var theta = 0.5 * atan2(2.0 * cxy, cxx - cyy)
                var cosT = cos(theta).toFloat()
                var sinT = sin(theta).toFloat()

                var uMin = Float.POSITIVE_INFINITY
                var uMax = Float.NEGATIVE_INFINITY
                var vMin = Float.POSITIVE_INFINITY
                var vMax = Float.NEGATIVE_INFINITY
                for (k in 0 until count) {
                    val idx = bfsQueue[k]
                    val py = idx / DET_SIZE
                    val px = idx - py * DET_SIZE
                    val dx = px - meanX
                    val dy = py - meanY
                    val u = dx * cosT + dy * sinT
                    val v = -dx * sinT + dy * cosT
                    if (u < uMin) uMin = u
                    if (u > uMax) uMax = u
                    if (v < vMin) vMin = v
                    if (v > vMax) vMax = v
                }

                var lenU = uMax - uMin + 1f
                var lenV = vMax - vMin + 1f
                if (lenV > lenU) {
                    theta += Math.PI / 2.0
                    cosT = cos(theta).toFloat()
                    sinT = sin(theta).toFloat()
                    val tmpLen = lenU
                    lenU = lenV
                    lenV = tmpLen
                    val oldUMin = uMin
                    val oldUMax = uMax
                    uMin = vMin
                    uMax = vMax
                    vMin = -oldUMax
                    vMax = -oldUMin
                }

                val obbArea = lenU * lenV
                val obbPerim = 2f * (lenU + lenV)
                val expandV = (obbArea * unclipRatio / obbPerim).coerceIn(1.8f, 18f)
                val expandU = (expandV * 1.45f).coerceIn(2.8f, 26f)

                var rawAngleDeg = Math.toDegrees(theta).toFloat()
                while (rawAngleDeg > 90f) rawAngleDeg -= 180f
                while (rawAngleDeg < -90f) rawAngleDeg += 180f

                val axisCenterX = ((minX + maxX + 1) * 0.5f) * invScale
                val axisCenterY = ((minY + maxY + 1) * 0.5f) * invScale

                val centerX: Float
                val centerY: Float
                val widthPx: Int
                val heightPx: Int
                val angleDeg: Float

                // Guard against noisy PCA angles on near-square short tokens (e.g. "10", "50", "EXP")
                val aspectRatio = lenU / max(1f, lenV)
                when {
                    aspectRatio < 1.55f || abs(rawAngleDeg) < 4f -> {
                        angleDeg = 0f
                        centerX = axisCenterX
                        centerY = axisCenterY
                        widthPx = ((bw + 2f * expandU) * invScale).roundToInt()
                        heightPx = ((bh + 2f * expandV) * invScale).roundToInt()
                    }
                    abs(abs(rawAngleDeg) - 90f) < 4f -> {
                        angleDeg = 90f
                        centerX = axisCenterX
                        centerY = axisCenterY
                        widthPx = ((bh + 2f * expandU) * invScale).roundToInt()
                        heightPx = ((bw + 2f * expandV) * invScale).roundToInt()
                    }
                    else -> {
                        angleDeg = rawAngleDeg
                        val du = (uMin + uMax) * 0.5f
                        val dv = (vMin + vMax) * 0.5f
                        centerX = (meanX + du * cosT - dv * sinT) * invScale
                        centerY = (meanY + du * sinT + dv * cosT) * invScale
                        widthPx = ((lenU + 2f * expandU) * invScale).roundToInt()
                        heightPx = ((lenV + 2f * expandV) * invScale).roundToInt()
                    }
                }

                if (widthPx < 8 || heightPx < 8) continue

                val padX = if (abs(angleDeg) > 45f) expandV else expandU
                val padY = if (abs(angleDeg) > 45f) expandU else expandV
                val left = ((minX - padX) * invScale).roundToInt().coerceIn(0, origW - 1)
                val top = ((minY - padY) * invScale).roundToInt().coerceIn(0, origH - 1)
                val right = ((maxX + 1 + padX) * invScale).roundToInt().coerceIn(left + 1, origW)
                val bottom = ((maxY + 1 + padY) * invScale).roundToInt().coerceIn(top + 1, origH)

                val obb = OrientedBox(
                    centerX = centerX,
                    centerY = centerY,
                    widthPx = widthPx,
                    heightPx = heightPx,
                    angleDeg = angleDeg,
                    boundingRect = Rect(left, top, right, bottom),
                )
                val rankScore = meanScore * ln(obbArea.toDouble() + 1.0).toFloat()
                candidates.add(rankScore to obb)
            }
        }

        return candidates
            .sortedByDescending { it.first }
            .take(maxBoxes)
            .map { it.second }
    }

    /** Tiles wide lines (> 5.0x height, 32% overlap) so SVTRv2's 40 CTC timesteps preserve word spaces. */
    private fun recognizeCrop(crop: Bitmap): Pair<String, Float> {
        val ratio = crop.width.toFloat() / max(1, crop.height).toFloat()
        if (ratio <= 5.0f) {
            return recognizeSingleTile(crop)
        }

        val tileW = (crop.height * 4.6f).roundToInt().coerceAtLeast(crop.height * 2)
        val stride = (tileW * 0.68f).roundToInt().coerceAtLeast(1)

        var merged = ""
        var confSum = 0f
        var tileCount = 0
        var startX = 0

        while (startX < crop.width) {
            val endX = min(crop.width, startX + tileW)
            val width = endX - startX
            if (width < crop.height / 2) break

            val tile = Bitmap.createBitmap(crop, startX, 0, width, crop.height)
            try {
                val (piece, conf) = recognizeSingleTile(tile)
                if (piece.isNotBlank()) {
                    merged = if (merged.isEmpty()) piece else mergeOverlappingText(merged, piece)
                    confSum += conf
                    tileCount++
                }
            } finally {
                tile.recycle()
            }

            if (endX >= crop.width) break
            startX += stride
        }

        return merged to (if (tileCount > 0) confSum / tileCount else 0f)
    }

    private fun mergeOverlappingText(left: String, right: String): String {
        val l = left.trimEnd()
        val r = right.trimStart()
        if (l.isEmpty()) return r
        if (r.isEmpty()) return l

        val lWindowStart = max(0, l.length - 24)
        val lTail = l.substring(lWindowStart).lowercase()
        val rHeadLen = min(r.length, 24)
        val rHead = r.substring(0, rHeadLen).lowercase()

        var bestLen = 0
        var bestLIdx = -1
        var bestRIdx = -1

        for (i in lTail.indices) {
            for (j in rHead.indices) {
                var k = 0
                while (i + k < lTail.length && j + k < rHead.length && lTail[i + k] == rHead[j + k]) {
                    k++
                }
                if (k >= 2 && k > bestLen) {
                    val distFromLeftEnd = lTail.length - (i + k)
                    val distFromRightStart = j
                    if (distFromLeftEnd <= 6 && distFromRightStart <= 6) {
                        bestLen = k
                        bestLIdx = i
                        bestRIdx = j
                    }
                }
            }
        }

        if (bestLen >= 2) {
            val cutLeft = lWindowStart + bestLIdx
            return l.substring(0, cutLeft) + r.substring(bestRIdx)
        }
        return "$l $r"
    }

    private fun recognizeSingleTile(crop: Bitmap): Pair<String, Float> {
        val ratio = crop.width.toFloat() / max(1, crop.height).toFloat()
        val resizedW = (REC_H * ratio).roundToInt().coerceIn(1, REC_W)
        val resized = if (crop.width == resizedW && crop.height == REC_H) {
            crop
        } else {
            Bitmap.createScaledBitmap(crop, resizedW, REC_H, true)
        }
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

            for (c in 1 until numClasses) {
                val v = raw[base + c]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }

            if (bestIdx != 0 && bestIdx != prevIdx) {
                val token = vocab[bestIdx]
                if (token.isNotEmpty()) {
                    val alreadyProbs = isPostSoftmax ?: detectPostSoftmax(raw, base, numClasses, bestVal).also {
                        isPostSoftmax = it
                        Log.i("VisionAssist", "PP-OCRv5 cached rec format: probs=$it (T=$timeSteps)")
                    }

                    val prob = if (alreadyProbs) {
                        bestVal.coerceIn(0f, 1f)
                    } else {
                        var sumExp = 0.0
                        for (c in 0 until numClasses) {
                            val diff = raw[base + c] - bestVal
                            if (diff > -15f) sumExp += exp(diff.toDouble())
                        }
                        (1.0 / sumExp).toFloat()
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

    private fun detectPostSoftmax(raw: FloatArray, base: Int, numClasses: Int, bestVal: Float): Boolean {
        var rowMin = raw[base]
        var rowSum = 0f
        for (c in 0 until numClasses) {
            val v = raw[base + c]
            rowSum += v
            if (v < rowMin) rowMin = v
        }
        return rowMin >= -0.02f && bestVal <= 1.02f && rowSum in 0.80f..1.20f
    }

    /** Removes stray CJK/fullwidth symbol misreads from the multilingual dictionary for English TTS output. */
    private fun cleanOcrLine(raw: String): String {
        val filtered = raw.filterNot { ch ->
            val code = ch.code
            (code in 0x4E00..0x9FFF) ||
                    (code in 0x3040..0x30FF) ||
                    (code in 0xAC00..0xD7AF) ||
                    (code in 0x3000..0x303F)
        }
        return filtered
            .replace(Regex("[¥\uFFE5](?!\\s*\\d)"), "")
            .replace(Regex("\\s{2,}"), " ")
            .trim()
    }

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

    private fun safeCropRect(source: Bitmap, box: Rect): Bitmap? {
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

    /** Sorts detected lines in the true upright reading frame (0/90/180/270 deg). */
    private fun sortReadingOrder(lines: List<OcrLineResult>, rotationDeg: Int): List<OcrLineResult> {
        if (lines.size <= 1) return lines
        val avgHeight = lines.map { min(it.box.width(), it.box.height()) }.average().toFloat().coerceAtLeast(16f)
        val rowBucket = (avgHeight * 0.65f).toInt().coerceAtLeast(12)

        fun readRow(r: Rect): Int = when (rotationDeg) {
            90 -> r.centerX()
            180 -> -r.centerY()
            270 -> -r.centerX()
            else -> r.centerY()
        }

        fun readCol(r: Rect): Int = when (rotationDeg) {
            90 -> -r.centerY()
            180 -> -r.centerX()
            270 -> r.centerY()
            else -> r.centerX()
        }

        return lines.sortedWith(
            compareBy<OcrLineResult> { Math.floorDiv(readRow(it.box), rowBucket) }
                .thenBy { readCol(it.box) }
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