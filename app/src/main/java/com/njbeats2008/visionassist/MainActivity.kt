package com.njbeats2008.visionassist

import android.Manifest
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import android.os.Bundle
import android.speech.RecognizerIntent
import android.util.Log
import android.util.Size
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.Surface
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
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
import androidx.compose.material3.Surface as ComposeSurface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.ViewModelProvider
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

class MainActivity : ComponentActivity(), SensorEventListener {
    private lateinit var viewModel: MainViewModel
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var hasCameraPermission = false
    private var awaitingFollowUpVoice = false
    private var isCaptureInFlight = false
    private var imageCapture: ImageCapture? = null

    // IMU gravity sensor (with low-pass accelerometer fallback for cross-device compatibility)
    private lateinit var sensorManager: SensorManager
    private var gravitySensor: Sensor? = null
    private var usingRawAccelFallback = false
    private val filteredAccel = floatArrayOf(0f, 9.81f, 0f)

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
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        gravitySensor = sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)
        if (gravitySensor == null) {
            gravitySensor = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
            usingRawAccelFallback = true
        }

        readBackCameraIntrinsics()

        hasCameraPermission =
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                    PackageManager.PERMISSION_GRANTED

        if (hasCameraPermission) {
            bindDualCameraStreams()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }

        onBackPressedDispatcher.addCallback(
            this,
            object : OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    if (viewModel.appMode != AppMode.HOME) {
                        viewModel.returnToHome()
                    } else {
                        finish()
                    }
                }
            },
        )

        setContent {
            MaterialTheme {
                ComposeSurface(modifier = Modifier.fillMaxSize()) {
                    VisionAssistRoot(
                        viewModel = viewModel,
                        onEnterNavigation = { viewModel.enterNavigationMode() },
                        onEnterReader = { viewModel.enterReaderMode() },
                        onReturnHome = { viewModel.returnToHome() },
                        onScanPathNow = { viewModel.announceSurroundingsNow() },
                        onToggleNavPause = { viewModel.toggleNavPause() },
                        onToggleSonar = { viewModel.toggleSpatialSonar() },
                        onCaptureAndAsk = { triggerCaptureAndVoiceQuestion() },
                        onFollowUp = { triggerFollowUpVoice() },
                        onToggleFastOcr = { viewModel.toggleFastOcrInReader() },
                        onCycleThinkMode = { viewModel.cycleThinkMode() },
                    )
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.setActivityForeground(true)
        gravitySensor?.let { sensor ->
            sensorManager.registerListener(this, sensor, SensorManager.SENSOR_DELAY_UI)
        }
    }

    override fun onPause() {
        super.onPause()
        viewModel.setActivityForeground(false)
        sensorManager.unregisterListener(this)
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }

    override fun onSensorChanged(event: SensorEvent) {
        val rawX: Float
        val rawY: Float
        val rawZ: Float
        if (usingRawAccelFallback) {
            val alpha = 0.18f
            filteredAccel[0] = alpha * event.values[0] + (1f - alpha) * filteredAccel[0]
            filteredAccel[1] = alpha * event.values[1] + (1f - alpha) * filteredAccel[1]
            filteredAccel[2] = alpha * event.values[2] + (1f - alpha) * filteredAccel[2]
            rawX = filteredAccel[0]
            rawY = filteredAccel[1]
            rawZ = filteredAccel[2]
        } else {
            rawX = event.values[0]
            rawY = event.values[1]
            rawZ = event.values[2]
        }

        // Remap natural device gravity into current upright display coordinates
        val rot = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            display?.rotation ?: Surface.ROTATION_0
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.rotation
        }
        val sx: Float
        val sy: Float
        when (rot) {
            Surface.ROTATION_90 -> {
                sx = -rawY
                sy = rawX
            }
            Surface.ROTATION_180 -> {
                sx = -rawX
                sy = -rawY
            }
            Surface.ROTATION_270 -> {
                sx = rawY
                sy = -rawX
            }
            else -> {
                sx = rawX
                sy = rawY
            }
        }
        viewModel.updateScreenGravity(sx, sy, rawZ)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    /** Queries the primary back camera's physical focal length and sensor size for metric 3D projection. */
    private fun readBackCameraIntrinsics() {
        try {
            val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (id in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(id)
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                if (facing == CameraCharacteristics.LENS_FACING_BACK) {
                    val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
                    val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                    if (focal != null && sensor != null) {
                        viewModel.updateCameraIntrinsics(
                            focalMm = focal,
                            sensorLongMm = max(sensor.width, sensor.height),
                            sensorShortMm = min(sensor.width, sensor.height),
                        )
                        return
                    }
                }
            }
        } catch (e: Exception) {
            Log.w("VisionAssist", "Camera intrinsics lookup failed, using defaults: ${e.message}")
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event?.repeatCount == 0) {
            when (viewModel.appMode) {
                AppMode.HOME -> when (keyCode) {
                    KeyEvent.KEYCODE_VOLUME_UP -> {
                        viewModel.enterNavigationMode()
                        return true
                    }
                    KeyEvent.KEYCODE_VOLUME_DOWN -> {
                        viewModel.enterReaderMode()
                        return true
                    }
                }
                AppMode.NAVIGATION -> when (keyCode) {
                    KeyEvent.KEYCODE_VOLUME_UP -> {
                        viewModel.announceSurroundingsNow()
                        return true
                    }
                    KeyEvent.KEYCODE_VOLUME_DOWN -> {
                        viewModel.toggleNavPause()
                        return true
                    }
                }
                AppMode.READER -> when (keyCode) {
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
        }
        return super.onKeyDown(keyCode, event)
    }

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
        if (viewModel.appMode != AppMode.READER ||
            !hasCameraPermission ||
            !viewModel.isModelReady ||
            viewModel.isThinking ||
            isCaptureInFlight
        ) {
            return
        }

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
        if (viewModel.appMode != AppMode.READER ||
            !viewModel.hasActivePhoto ||
            viewModel.isThinking ||
            isCaptureInFlight
        ) {
            return
        }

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
fun VisionAssistRoot(
    viewModel: MainViewModel,
    onEnterNavigation: () -> Unit,
    onEnterReader: () -> Unit,
    onReturnHome: () -> Unit,
    onScanPathNow: () -> Unit,
    onToggleNavPause: () -> Unit,
    onToggleSonar: () -> Unit,
    onCaptureAndAsk: () -> Unit,
    onFollowUp: () -> Unit,
    onToggleFastOcr: () -> Unit,
    onCycleThinkMode: () -> Unit,
) {
    val view = LocalView.current
    LaunchedEffect(viewModel.criticalAlertTick) {
        if (viewModel.criticalAlertTick > 0) {
            view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        }
    }
    LaunchedEffect(viewModel.gentleHapticTick) {
        if (viewModel.gentleHapticTick > 0) {
            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
    }

    when (viewModel.appMode) {
        AppMode.HOME -> HomeModeHubScreen(
            viewModel = viewModel,
            onEnterNavigation = onEnterNavigation,
            onEnterReader = onEnterReader,
        )
        AppMode.NAVIGATION -> NavigationModeScreen(
            viewModel = viewModel,
            onScanPathNow = onScanPathNow,
            onToggleNavPause = onToggleNavPause,
            onToggleSonar = onToggleSonar,
            onSwitchToReader = onEnterReader,
            onReturnHome = onReturnHome,
        )
        AppMode.READER -> ReaderModeScreen(
            viewModel = viewModel,
            onCaptureAndAsk = onCaptureAndAsk,
            onFollowUp = onFollowUp,
            onToggleFastOcr = onToggleFastOcr,
            onCycleThinkMode = onCycleThinkMode,
            onSwitchToNav = onEnterNavigation,
            onReturnHome = onReturnHome,
        )
    }
}

@Composable
private fun HomeModeHubScreen(
    viewModel: MainViewModel,
    onEnterNavigation: () -> Unit,
    onEnterReader: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Button(
            onClick = onEnterNavigation,
            enabled = viewModel.isModelReady && viewModel.isNavReady,
            shape = RoundedCornerShape(24.dp),
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        ) {
            Text(
                text = "WALKING NAVIGATION\n(VOLUME UP / TAP)\nObstacles & Distance",
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
        }

        Text(
            text = viewModel.statusText,
            style = MaterialTheme.typography.bodyMedium,
            textAlign = TextAlign.Center,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp),
        )

        Button(
            onClick = onEnterReader,
            enabled = viewModel.isModelReady,
            shape = RoundedCornerShape(24.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = MaterialTheme.colorScheme.secondary,
            ),
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        ) {
            Text(
                text = "READ & ASK ASSISTANT\n(VOLUME DOWN / TAP)\nMedicines, Labels & Q&A",
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
        }
    }
}

@Composable
private fun NavigationModeScreen(
    viewModel: MainViewModel,
    onScanPathNow: () -> Unit,
    onToggleNavPause: () -> Unit,
    onToggleSonar: () -> Unit,
    onSwitchToReader: () -> Unit,
    onReturnHome: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Button(
            onClick = onScanPathNow,
            shape = RoundedCornerShape(24.dp),
            modifier = Modifier
                .fillMaxWidth()
                .weight(0.9f),
        ) {
            Text(
                text = "VOLUME UP / TAP\nANNOUNCE PATH NOW",
                style = MaterialTheme.typography.headlineSmall,
                textAlign = TextAlign.Center,
            )
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 4.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = viewModel.navHeadline,
                style = MaterialTheme.typography.titleLarge,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
            Text(
                text = viewModel.navTelemetry,
                style = MaterialTheme.typography.bodyMedium,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .weight(0.5f),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OutlinedButton(
                onClick = onToggleNavPause,
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier
                    .weight(1.3f)
                    .fillMaxSize(),
            ) {
                Text(
                    text = if (viewModel.isNavPaused) "RESUME\n(VOL DOWN)" else "PAUSE\n(VOL DOWN)",
                    style = MaterialTheme.typography.titleMedium,
                    textAlign = TextAlign.Center,
                )
            }

            OutlinedButton(
                onClick = onToggleSonar,
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier
                    .weight(0.9f)
                    .fillMaxSize(),
            ) {
                Text(
                    text = if (viewModel.isSonarEnabled) "SONAR:\nON" else "SONAR:\nOFF",
                    style = MaterialTheme.typography.titleMedium,
                    textAlign = TextAlign.Center,
                )
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .weight(0.55f),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Button(
                onClick = onSwitchToReader,
                shape = RoundedCornerShape(20.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.secondary,
                ),
                modifier = Modifier
                    .weight(1.3f)
                    .fillMaxSize(),
            ) {
                Text(
                    text = "SWITCH TO\nREADER MODE",
                    style = MaterialTheme.typography.titleMedium,
                    textAlign = TextAlign.Center,
                )
            }

            OutlinedButton(
                onClick = onReturnHome,
                shape = RoundedCornerShape(20.dp),
                modifier = Modifier
                    .weight(0.7f)
                    .fillMaxSize(),
            ) {
                Text(
                    text = "HOME",
                    style = MaterialTheme.typography.titleMedium,
                    textAlign = TextAlign.Center,
                )
            }
        }
    }
}

@Composable
private fun ReaderModeScreen(
    viewModel: MainViewModel,
    onCaptureAndAsk: () -> Unit,
    onFollowUp: () -> Unit,
    onToggleFastOcr: () -> Unit,
    onCycleThinkMode: () -> Unit,
    onSwitchToNav: () -> Unit,
    onReturnHome: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OutlinedButton(
                onClick = onReturnHome,
                modifier = Modifier.weight(0.7f),
            ) {
                Text("HOME", maxLines = 1)
            }
            OutlinedButton(
                onClick = onSwitchToNav,
                enabled = viewModel.isNavReady && !viewModel.isThinking,
                modifier = Modifier.weight(1.3f),
            ) {
                Text("SWITCH TO NAVIGATION", maxLines = 1)
            }
        }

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
                onClick = onToggleFastOcr,
                modifier = Modifier.weight(1.2f),
            ) {
                Text(
                    text = viewModel.fastOcrText,
                    textAlign = TextAlign.Center,
                    maxLines = 1,
                )
            }

            OutlinedButton(
                onClick = onCycleThinkMode,
                modifier = Modifier.weight(0.9f),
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