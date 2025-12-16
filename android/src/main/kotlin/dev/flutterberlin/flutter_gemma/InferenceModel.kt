package dev.flutterberlin.flutter_gemma

import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.genai.llminference.GraphOptions
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession
import java.io.File
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.asSharedFlow

private const val TAG = "InferenceModel"

// Supported Qualcomm SoCs for NPU acceleration
private val SUPPORTED_NPU_SOCS = setOf(
    "kona",     // SM8250 (Snapdragon 865)
    "lahaina",  // SM8350 (Snapdragon 888)
    "taro",     // SM8450 (Snapdragon 8 Gen 1)
    "kalama",   // SM8550 (Snapdragon 8 Gen 2)
    "pineapple",// SM8650 (Snapdragon 8 Gen 3)
    "sun"       // SM8750 (Snapdragon 8 Elite)
)

// Enum generated via Pigeon
enum class PreferredBackendEnum(val value: Int) {
    UNKNOWN(0), CPU(1), GPU(2), GPU_FLOAT16(3), GPU_MIXED(4), GPU_FULL(5), TPU(6),
    NPU(7), NPU_FALLBACK(8)
}

// Configuration data classes

data class InferenceModelConfig(
    val modelPath: String,
    val maxTokens: Int,
    val supportedLoraRanks: List<Int>?,
    val preferredBackend: PreferredBackendEnum?,
    val maxNumImages: Int?,
)

data class InferenceSessionConfig(
    val temperature: Float,
    val randomSeed: Int,
    val topK: Int,
    val topP: Float?,
    val loraPath: String?,
    val enableVisionModality: Boolean?,
)

// Updated InferenceModel

class InferenceModel(
    context: Context,
    val config: InferenceModelConfig
) {
    val llmInference: LlmInference

    private val _partialResults = MutableSharedFlow<Pair<String, Boolean>>(
        extraBufferCapacity = 1,
        onBufferOverflow = BufferOverflow.DROP_OLDEST
    )
    val partialResults: SharedFlow<Pair<String, Boolean>> = _partialResults.asSharedFlow()

    private val _errors = MutableSharedFlow<Throwable>(
        extraBufferCapacity = 1,
        onBufferOverflow = BufferOverflow.DROP_OLDEST
    )
    val errors: SharedFlow<Throwable> = _errors.asSharedFlow()

    private val modelExists: Boolean
        get() = File(config.modelPath).exists()

    init {
        if (!modelExists) {
            throw IllegalArgumentException("Model not found at path: ${config.modelPath}")
        }
        try {
            val optionsBuilder = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(config.modelPath)
                .setMaxTokens(config.maxTokens)
                .apply {
                    config.supportedLoraRanks?.let { setSupportedLoraRanks(it) }
                    config.preferredBackend?.let { backend ->
                        val mediaPipeBackend = mapToMediaPipeBackend(backend)
                        setPreferredBackend(mediaPipeBackend)
                        Log.d(TAG, "Using backend: $mediaPipeBackend (requested: $backend)")
                    }
                    config.maxNumImages?.let { setMaxNumImages(it) }
                }
            val options = optionsBuilder.build()
            llmInference = LlmInference.createFromOptions(context, options)
        } catch (e: Exception) {
            throw RuntimeException("Failed to initialize LlmInference: ${e.message}", e)
        }
    }

    companion object {
        /**
         * Check if NPU (Qualcomm QNN) acceleration is available on this device.
         * Currently checks for supported SoC hardware.
         *
         * TODO: When MediaPipe adds NPU support, also check for QNN runtime:
         * try { System.loadLibrary("QnnHtp"); return true } catch (e: UnsatisfiedLinkError) { return false }
         */
        fun isNpuAvailable(): Boolean {
            val hardware = Build.HARDWARE.lowercase()
            val supported = SUPPORTED_NPU_SOCS.any { hardware.contains(it) }
            Log.d(TAG, "NPU availability check: hardware=$hardware, supported=$supported")
            return supported
        }

        /**
         * Get the best available backend for this device.
         * Priority: NPU > GPU > CPU
         *
         * Note: NPU is currently mapped to GPU until MediaPipe adds NPU support.
         */
        fun getBestAvailableBackend(): PreferredBackendEnum {
            return when {
                isNpuAvailable() -> {
                    Log.d(TAG, "Best backend: NPU_FALLBACK (NPU-capable device)")
                    PreferredBackendEnum.NPU_FALLBACK
                }
                else -> {
                    Log.d(TAG, "Best backend: GPU (non-NPU device)")
                    PreferredBackendEnum.GPU
                }
            }
        }

        /**
         * Maps our PreferredBackendEnum to MediaPipe's LlmInference.Backend.
         *
         * Note: NPU and NPU_FALLBACK are currently mapped to GPU because MediaPipe
         * doesn't support NPU directly yet. When MediaPipe adds NPU support or we
         * integrate QNN delegate, this mapping will be updated.
         */
        private fun mapToMediaPipeBackend(backend: PreferredBackendEnum): LlmInference.Backend {
            return when (backend) {
                PreferredBackendEnum.UNKNOWN -> LlmInference.Backend.CPU
                PreferredBackendEnum.CPU -> LlmInference.Backend.CPU
                PreferredBackendEnum.GPU -> LlmInference.Backend.GPU
                PreferredBackendEnum.GPU_FLOAT16 -> LlmInference.Backend.GPU
                PreferredBackendEnum.GPU_MIXED -> LlmInference.Backend.GPU
                PreferredBackendEnum.GPU_FULL -> LlmInference.Backend.GPU
                PreferredBackendEnum.TPU -> LlmInference.Backend.CPU // TPU not supported, fallback
                PreferredBackendEnum.NPU -> {
                    // NPU requested - use GPU as best available until MediaPipe NPU support
                    Log.i(TAG, "NPU requested but not yet supported in MediaPipe, using GPU")
                    LlmInference.Backend.GPU
                }
                PreferredBackendEnum.NPU_FALLBACK -> {
                    // NPU with fallback - use GPU as best available
                    Log.i(TAG, "NPU_FALLBACK requested, using GPU (NPU support coming in future MediaPipe)")
                    LlmInference.Backend.GPU
                }
            }
        }
    }

    fun createSession(config: InferenceSessionConfig): InferenceModelSession {
        return InferenceModelSession(llmInference, config, _partialResults, _errors)
    }

    fun close() {
        llmInference.close()
    }
}

// Updated InferenceModelSession

class InferenceModelSession(
    private val llmInference: LlmInference,
    val config: InferenceSessionConfig,
    private val resultFlow: MutableSharedFlow<Pair<String, Boolean>>,
    private val errorFlow: MutableSharedFlow<Throwable>
) {
    private val session: LlmInferenceSession

    init {
        val sessionOptionsBuilder = LlmInferenceSession.LlmInferenceSessionOptions.builder()
            .setTemperature(config.temperature)
            .setRandomSeed(config.randomSeed)
            .setTopK(config.topK)
            .apply {
                config.topP?.let { setTopP(it) }
                config.loraPath?.let { setLoraPath(it) }
                config.enableVisionModality?.let { enableVision ->
                    setGraphOptions(
                        GraphOptions.builder()
                            .setEnableVisionModality(enableVision)
                            .build()
                    )
                }
            }

        val sessionOptions = sessionOptionsBuilder.build()
        session = LlmInferenceSession.createFromOptions(llmInference, sessionOptions)
    }

    fun sizeInTokens(prompt: String): Int = session.sizeInTokens(prompt)

    fun addQueryChunk(prompt: String) = session.addQueryChunk(prompt)

    fun addImage(imageBytes: ByteArray) {
        val bitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            ?: throw IllegalArgumentException("Failed to decode image bytes")
        val mpImage = BitmapImageBuilder(bitmap).build()
        session.addImage(mpImage)
    }

    fun generateResponse(): String = session.generateResponse()

    fun generateResponseAsync() {
        session.generateResponseAsync { result, done ->
            result?.let {
                resultFlow.tryEmit(it to done)
            }
        }
    }

    fun stopGeneration() {
        session.cancelGenerateResponseAsync()
    }

    fun close() {
        session.close()
    }
}