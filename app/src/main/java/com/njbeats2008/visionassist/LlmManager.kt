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

data class LlmStreamChunk(
    val answerText: String,
    val thoughtText: String,
)

class LlmManager {
    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()

    private var engine: Engine? = null
    private var conversation: Conversation? = null

    private fun defaultConversationConfig() = ConversationConfig(
        systemInstruction = Contents.of(
            "You are a direct spoken visual assistant for a blind user. Speak in plain, natural English with no markdown, bullet points, or filler. " +
                    "Never start with photo-caption phrases like 'The image shows', 'The image displays', 'The image provided', or 'This image'. " +
                    "Trust the photo first. OCR lines are tagged by visual size: [BIG] lines usually identify the main brand or title, while [SMALL] lines are secondary details, promotions, or fine print. Never merge promotional text or stray fragments into the main product name. " +
                    "If a product category is unclear from the photo and text, report only what is clearly visible without guessing. " +
                    "For expiry dates, manufacturing dates, batch numbers, or prices, cross-check zoomed OCR carefully against the image (accounting for minor OCR character swaps), and if the date or number is not clearly legible, say it is unreadable and suggest tilting the item slightly to reduce glare. " +
                    "Never treat storage temperatures, dosages, weights, or batch codes as expiry dates. " +
                    "If internal thinking is enabled, keep your reasoning very brief (2 to 3 short checks) and give a concise 1 to 3 sentence spoken answer."
        ),
        samplerConfig = SamplerConfig(
            topK = 24,
            topP = 0.85,
            temperature = 0.25,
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
                            maxNumTokens = 2048,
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

    /** Places the user's question before size-tagged OCR so vision leads instead of parroting OCR. */
    fun startNewPhotoSessionStream(
        imageBytes: ByteArray,
        ocrSection: String,
        userQuestion: String,
        enableThinking: Boolean,
    ): Flow<LlmStreamChunk> = flow {
        val activeEngine = engine ?: error("Model is not initialized yet.")

        conversation?.close()
        conversation = null

        val newConv = activeEngine.createConversation(defaultConversationConfig())
        conversation = newConv

        val prompt = if (ocrSection.isNotBlank()) {
            "User question: $userQuestion\n\n$ocrSection"
        } else {
            "User question: $userQuestion"
        }

        val multimodalInput = Contents.of(
            Content.ImageBytes(imageBytes),
            Content.Text(prompt),
        )
        val extraContext = mapOf<String, Any>("enable_thinking" to enableThinking)

        newConv.sendMessageAsync(multimodalInput, extraContext = extraContext).collect { chunk ->
            val thought = chunk.channels["thought"]?.toString().orEmpty()
            val answer = chunk.toString()
            if (answer.isNotEmpty() || thought.isNotEmpty()) {
                emit(LlmStreamChunk(answerText = answer, thoughtText = thought))
            }
        }
    }.flowOn(dispatcher)

    /** Streams a follow-up answer on the active photo session with optional thinking mode. */
    fun askFollowUpStream(prompt: String, enableThinking: Boolean): Flow<LlmStreamChunk> = flow {
        val activeConv = conversation ?: error("Capture a scene first before asking a follow-up.")
        val extraContext = mapOf<String, Any>("enable_thinking" to enableThinking)

        activeConv.sendMessageAsync(prompt, extraContext = extraContext).collect { chunk ->
            val thought = chunk.channels["thought"]?.toString().orEmpty()
            val answer = chunk.toString()
            if (answer.isNotEmpty() || thought.isNotEmpty()) {
                emit(LlmStreamChunk(answerText = answer, thoughtText = thought))
            }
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