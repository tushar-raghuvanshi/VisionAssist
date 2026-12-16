package com.njbeats2008.visionassist

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import java.util.concurrent.Executors
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext

data class EngineInitResult(
    val backendLabel: String,
    val gpuDiagnostic: String? = null,
)

class LlmManager {
    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()

    private var engine: Engine? = null
    private var conversation: Conversation? = null

    private fun defaultConversationConfig(isNavigationMode: Boolean = false) = ConversationConfig(
        systemInstruction = Contents.of(
            if (isNavigationMode) {
                "You are a concise navigation assistant for a blind pedestrian. Answer in one or two short spoken sentences with no markdown. " +
                        "Prioritize clear walking paths, obstacles, stairs, curbs, doorways, and vehicles. " +
                        "Trust the image first and cross-check any detected obstacle hints against it."
            } else {
                "You are a concise visual assistant for a blind user. Answer in one or two short spoken sentences with no markdown. " +
                        "Trust the image first and cross-check any OCR hints against it. " +
                        "For medicines, if the name or expiry date is not clearly readable, say so and ask the user to tilt the strip. " +
                        "Do not treat storage temperatures (C), dosages (mg), or batch codes as expiry dates."
            }
        ),
        samplerConfig = SamplerConfig(
            topK = 1,
            topP = 1.0,
            temperature = 0.0,
        ),
    )

    /** Prioritizes GPU text decoding + CPU vision encoding, with automatic cross-device fallbacks. */
    suspend fun initialize(modelPath: String, cacheDir: String): EngineInitResult =
        withContext(dispatcher) {
            if (engine != null) return@withContext EngineInitResult("READY")

            val candidates = listOf(
                Triple("GPU_TXT+CPU_VIS", Backend.GPU(), Backend.CPU()),
                Triple("GPU+GPU", Backend.GPU(), Backend.GPU()),
                Triple("CPU+CPU", Backend.CPU(), Backend.CPU()),
            )

            var firstGpuError: String? = null

            for ((label, textBackend, visionBackend) in candidates) {
                try {
                    val candidateEngine = Engine(
                        EngineConfig(
                            modelPath = modelPath,
                            backend = textBackend,
                            visionBackend = visionBackend,
                            maxNumTokens = 1024,
                            cacheDir = cacheDir,
                        )
                    )
                    candidateEngine.initialize()
                    engine = candidateEngine
                    Log.i("VisionAssist", "Initialized LiteRT-LM on $label")
                    return@withContext EngineInitResult(
                        backendLabel = label,
                        gpuDiagnostic = if (label == "GPU_TXT+CPU_VIS") null else firstGpuError,
                    )
                } catch (e: Exception) {
                    val reason = "${e.javaClass.simpleName}: ${e.message}"
                    Log.w("VisionAssist", "Backend $label failed: $reason")
                    if (firstGpuError == null && label != "CPU+CPU") {
                        firstGpuError = "$label failed ($reason)"
                    }
                }
            }

            error("All LiteRT-LM backends failed. First error: $firstGpuError")
        }

    /** Always sends the image to Gemma 4, with OCR or YOLO hints passed strictly as untrusted context. */
    fun startNewPhotoSessionStream(
        imageBytes: ByteArray,
        ocrHints: String,
        userQuestion: String,
        isNavigationMode: Boolean = false,
    ): Flow<String> = flow {
        val activeEngine = engine ?: error("Model is not initialized yet.")

        conversation?.close()
        conversation = null

        val newConv = activeEngine.createConversation(defaultConversationConfig(isNavigationMode))
        conversation = newConv

        val hintHeader = if (isNavigationMode) {
            "Detected obstacle hints (verify against the image before using):"
        } else {
            "Noisy OCR hints (verify against the image before using):"
        }

        val prompt = if (ocrHints.isNotBlank()) {
            "$hintHeader\n$ocrHints\n\nUser question: $userQuestion"
        } else {
            "User question: $userQuestion"
        }

        val multimodalInput = Contents.of(
            Content.ImageBytes(imageBytes),
            Content.Text(prompt),
        )

        newConv.sendMessageAsync(multimodalInput).collect { chunk ->
            val piece = chunk.toString()
            if (piece.isNotEmpty()) emit(piece)
        }
    }.flowOn(dispatcher)

    /** Streams a follow-up answer on the active photo session. */
    fun askFollowUpStream(prompt: String): Flow<String> = flow {
        val activeConv = conversation ?: error("Capture a scene first before asking a follow-up.")
        activeConv.sendMessageAsync(prompt).collect { chunk ->
            val piece = chunk.toString()
            if (piece.isNotEmpty()) emit(piece)
        }
    }.flowOn(dispatcher)

    fun close() {
        executor.execute {
            conversation?.close()
            conversation = null
            engine?.close()
            engine = null
        }
        executor.shutdown()
    }
}
