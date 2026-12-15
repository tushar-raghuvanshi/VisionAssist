package com.njbeats2008.visionassist.modes.navigation

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext

data class RawDetection(
    val label: String,
    val confidence: Float,
    val box: RectF, // Normalized [0f..1f] in upright camera frame
)

data class YoloFrameResult(
    val detections: List<RawDetection>,
    val inferenceMs: Long,
)

class YoloDetector {
    companion object {
        private const val INPUT_SIZE = 320
        private const val INPUT_PLANE = INPUT_SIZE * INPUT_SIZE
        private const val CONF_THRESHOLD = 0.42f

        // COCO class IDs relevant to pedestrian navigation
        private val NAV_CLASSES = mapOf(
            0 to "person",
            1 to "bicycle",
            2 to "car",
            3 to "motorcycle",
            5 to "bus",
            7 to "truck",
            13 to "bench",
            15 to "cat",
            16 to "dog",
            19 to "cow",
            24 to "backpack",
            28 to "suitcase",
            56 to "chair",
            57 to "couch",
            58 to "potted plant",
            60 to "dining table",
        )
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()

    private var environment: Environment? = null
    private var model: CompiledModel? = null
    private var inputBuffers: List<TensorBuffer> = emptyList()
    private var outputBuffers: List<TensorBuffer> = emptyList()
    private var activeBackend = "UNINITIALIZED"

    // Pre-allocated scratch buffers to avoid per-frame GC stalls
    private val letterboxBitmap =
        Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val pixels = IntArray(INPUT_PLANE)
    private val inputFloats = FloatArray(3 * INPUT_PLANE)

    suspend fun initialize(modelPath: String): String = withContext(dispatcher) {
        if (model != null) return@withContext activeBackend

        val env = environment ?: Environment.create().also { environment = it }
        val backend = try {
            loadWithAccelerator(modelPath, Accelerator.GPU, env)
            "GPU"
        } catch (e: Exception) {
            Log.w("VisionAssist", "YOLO GPU init failed, falling back to CPU: ${e.message}")
            releaseModel()
            loadWithAccelerator(modelPath, Accelerator.CPU, env)
            "CPU"
        }

        // Warm up shaders once at startup
        inputBuffers[0].writeFloat(inputFloats)
        model!!.run(inputBuffers, outputBuffers)
        outputBuffers[0].readFloat()

        activeBackend = backend
        Log.i("VisionAssist", "YOLO navigation detector ready on $backend")
        backend
    }

    private fun loadWithAccelerator(
        modelPath: String,
        accelerator: Accelerator,
        env: Environment,
    ) {
        val compiled = CompiledModel.create(modelPath, CompiledModel.Options(accelerator), env)
        model = compiled
        inputBuffers = compiled.createInputBuffers()
        outputBuffers = compiled.createOutputBuffers()
    }

    suspend fun detect(uprightBitmap: Bitmap): YoloFrameResult = withContext(dispatcher) {
        val activeModel = model ?: return@withContext YoloFrameResult(emptyList(), 0L)
        val startMs = SystemClock.elapsedRealtime()

        val srcW = uprightBitmap.width.toFloat()
        val srcH = uprightBitmap.height.toFloat()
        val scale = min(INPUT_SIZE / srcW, INPUT_SIZE / srcH)
        val scaledW = (srcW * scale).roundToInt()
        val scaledH = (srcH * scale).roundToInt()
        val padX = (INPUT_SIZE - scaledW) / 2f
        val padY = (INPUT_SIZE - scaledH) / 2f

        // Letterbox into 320x320 with neutral gray (114, 114, 114)
        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        val scaled = Bitmap.createScaledBitmap(uprightBitmap, scaledW, scaledH, true)
        try {
            letterboxCanvas.drawBitmap(scaled, padX, padY, null)
        } finally {
            if (scaled !== uprightBitmap) scaled.recycle()
        }

        letterboxBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        // Planar NCHW RGB [0.0f .. 1.0f] -> (1, 3, 320, 320)
        for (i in 0 until INPUT_PLANE) {
            val px = pixels[i]
            inputFloats[i] = ((px shr 16) and 0xFF) / 255f
            inputFloats[INPUT_PLANE + i] = ((px shr 8) and 0xFF) / 255f
            inputFloats[2 * INPUT_PLANE + i] = (px and 0xFF) / 255f
        }

        inputBuffers[0].writeFloat(inputFloats)
        activeModel.run(inputBuffers, outputBuffers)
        val raw = outputBuffers[0].readFloat()

        // Expected output: [1, max_det, 6] -> [x1, y1, x2, y2, confidence, classId]
        val numDetections = raw.size / 6
        val results = ArrayList<RawDetection>(8)

        for (i in 0 until numDetections) {
            val base = i * 6
            val score = raw[base + 4]
            if (score < CONF_THRESHOLD) continue

            val classId = raw[base + 5].roundToInt()
            val label = NAV_CLASSES[classId] ?: continue

            var x1 = raw[base]
            var y1 = raw[base + 1]
            var x2 = raw[base + 2]
            var y2 = raw[base + 3]

            // Safety check if coordinates are normalized [0..1] instead of pixels [0..320]
            if (max(x2, y2) <= 1.5f) {
                x1 *= INPUT_SIZE
                y1 *= INPUT_SIZE
                x2 *= INPUT_SIZE
                y2 *= INPUT_SIZE
            }

            // Undo letterbox padding and normalize to [0f..1f] in original frame
            val origX1 = ((x1 - padX) / scale / srcW).coerceIn(0f, 1f)
            val origY1 = ((y1 - padY) / scale / srcH).coerceIn(0f, 1f)
            val origX2 = ((x2 - padX) / scale / srcW).coerceIn(0f, 1f)
            val origY2 = ((y2 - padY) / scale / srcH).coerceIn(0f, 1f)

            if (origX2 - origX1 > 0.02f && origY2 - origY1 > 0.02f) {
                results.add(
                    RawDetection(
                        label = label,
                        confidence = score,
                        box = RectF(origX1, origY1, origX2, origY2),
                    )
                )
            }
        }

        YoloFrameResult(
            detections = results.sortedByDescending { it.confidence },
            inferenceMs = SystemClock.elapsedRealtime() - startMs,
        )
    }

    private fun releaseModel() {
        inputBuffers.forEach { it.close() }
        outputBuffers.forEach { it.close() }
        inputBuffers = emptyList()
        outputBuffers = emptyList()
        model?.close()
        model = null
    }

    fun close() {
        executor.execute {
            releaseModel()
            environment?.close()
            environment = null
            letterboxBitmap.recycle()
        }
        executor.shutdown()
    }
}
