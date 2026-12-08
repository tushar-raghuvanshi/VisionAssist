package com.njbeats2008.visionassist

import android.Manifest
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.speech.RecognizerIntent
import android.util.Log
import android.util.Size
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.ViewModelProvider
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private lateinit var viewModel: MainViewModel
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var hasCameraPermission = false
    private var awaitingFollowUpVoice = false
    private var isCaptureInFlight = false
    private var imageCapture: ImageCapture? = null

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (granted) bindDualCameraStreams()
    }

    private val voiceLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val spoken = if (result.resultCode == Activity.RESULT_OK) {
            result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
        } else {
            null
        }

        if (awaitingFollowUpVoice) {
            if (!spoken.isNullOrBlank()) {
                viewModel.askFollowUp(spoken)
            } else {
                viewModel.setVoiceListening(false)
            }
        } else {
            if (result.resultCode == Activity.RESULT_OK) {
                viewModel.submitCapturedQuestion(spoken.orEmpty())
            } else {
                viewModel.cancelPendingCapture()
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        viewModel = ViewModelProvider(this)[MainViewModel::class.java]
        hasCameraPermission =
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                    PackageManager.PERMISSION_GRANTED

        if (hasCameraPermission) {
            bindDualCameraStreams()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    HardwareFirstScreen(
                        viewModel = viewModel,
                        onCaptureAndAsk = { triggerCaptureAndVoiceQuestion() },
                        onFollowUp = { triggerFollowUpVoice() },
                        onToggleFastLoop = { viewModel.toggleFastLoop() },
                        onCycleThinkMode = { viewModel.cycleThinkMode() },
                    )
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event?.repeatCount == 0) {
            when (keyCode) {
                KeyEvent.KEYCODE_VOLUME_DOWN -> {
                    triggerCaptureAndVoiceQuestion()
                    return true
                }
                KeyEvent.KEYCODE_VOLUME_UP -> {
                    triggerFollowUpVoice()
                    return true
                }
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    /** Dual headless stream: 720p ImageAnalysis (3A lock + Loop A) + flash-free 5MP ImageCapture. */
    private fun bindDualCameraStreams() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener(
            {
                try {
                    val cameraProvider = cameraProviderFuture.get()

                    val navResolution = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(1280, 720),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                            )
                        )
                        .build()

                    val imageAnalysis = ImageAnalysis.Builder()
                        .setResolutionSelector(navResolution)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also { analysis ->
                            analysis.setAnalyzer(cameraExecutor) { proxy ->
                                viewModel.onNavigationFrame(proxy)
                            }
                        }

                    val captureResolution = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(2560, 1920),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                            )
                        )
                        .build()

                    val capture = ImageCapture.Builder()
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                        .setFlashMode(ImageCapture.FLASH_MODE_OFF)
                        .setResolutionSelector(captureResolution)
                        .build()

                    imageCapture = capture

                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        imageAnalysis,
                        capture,
                    )
                } catch (e: Exception) {
                    Log.e("VisionAssist", "Dual stream camera bind failed", e)
                }
            },
            ContextCompat.getMainExecutor(this),
        )
    }

    private fun triggerCaptureAndVoiceQuestion() {
        val capture = imageCapture ?: return
        if (!hasCameraPermission || !viewModel.isModelReady || viewModel.isThinking || isCaptureInFlight) return

        isCaptureInFlight = true
        window.decorView.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        awaitingFollowUpVoice = false
        viewModel.setVoiceListening(true)

        window.decorView.postDelayed(
            {
                if (isFinishing || isDestroyed) {
                    isCaptureInFlight = false
                    return@postDelayed
                }
                capture.takePicture(
                    ContextCompat.getMainExecutor(this),
                    object : ImageCapture.OnImageCapturedCallback() {
                        override fun onCaptureSuccess(image: ImageProxy) {
                            isCaptureInFlight = false
                            viewModel.prepareHighResCapture(image)
                            launchSpeechPrompt("Ask about what is in front of you")
                        }

                        override fun onError(exception: ImageCaptureException) {
                            isCaptureInFlight = false
                            Log.e("VisionAssist", "High-res capture failed, falling back to stream", exception)
                            viewModel.prepareFromLatestStreamFallback()
                            launchSpeechPrompt("Ask about what is in front of you")
                        }
                    },
                )
            },
            140L,
        )
    }

    private fun triggerFollowUpVoice() {
        if (!viewModel.hasActivePhoto || viewModel.isThinking || isCaptureInFlight) return

        window.decorView.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        awaitingFollowUpVoice = true
        viewModel.setVoiceListening(true)
        launchSpeechPrompt("Ask a follow-up")
    }

    private fun launchSpeechPrompt(prompt: String) {
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM,
            )
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault())
            putExtra(RecognizerIntent.EXTRA_PROMPT, prompt)
        }
        try {
            voiceLauncher.launch(intent)
        } catch (e: ActivityNotFoundException) {
            Log.e("VisionAssist", "Speech recognizer not available", e)
            viewModel.cancelPendingCapture()
        }
    }
}

@Composable
fun HardwareFirstScreen(
    viewModel: MainViewModel,
    onCaptureAndAsk: () -> Unit,
    onFollowUp: () -> Unit,
    onToggleFastLoop: () -> Unit,
    onCycleThinkMode: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Button(
            onClick = onCaptureAndAsk,
            enabled = viewModel.isModelReady && !viewModel.isThinking,
            shape = RoundedCornerShape(24.dp),
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        ) {
            Text(
                text = if (viewModel.isThinking) {
                    "ANALYZING..."
                } else {
                    "VOLUME DOWN / TAP\nCAPTURE + ASK"
                },
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
        }

        Text(
            text = viewModel.statusText,
            style = MaterialTheme.typography.bodyLarge,
            textAlign = TextAlign.Center,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp),
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OutlinedButton(
                onClick = onToggleFastLoop,
                modifier = Modifier.weight(1.4f),
            ) {
                Text(
                    text = viewModel.fastLoopText,
                    textAlign = TextAlign.Center,
                    maxLines = 1,
                )
            }

            OutlinedButton(
                onClick = onCycleThinkMode,
                modifier = Modifier.weight(0.8f),
            ) {
                Text(
                    text = "Think: ${viewModel.thinkMode.name}",
                    textAlign = TextAlign.Center,
                    maxLines = 1,
                )
            }
        }

        Button(
            onClick = onFollowUp,
            enabled = viewModel.hasActivePhoto && !viewModel.isThinking,
            shape = RoundedCornerShape(24.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = MaterialTheme.colorScheme.secondary,
            ),
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        ) {
            Text(
                text = if (viewModel.hasActivePhoto) {
                    "VOLUME UP / TAP\nASK FOLLOW-UP"
                } else {
                    "CAPTURE A SCENE FIRST"
                },
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
        }
    }
}