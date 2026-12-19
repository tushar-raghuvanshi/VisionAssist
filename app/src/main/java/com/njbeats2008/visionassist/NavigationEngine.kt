package com.njbeats2008.visionassist

import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext

enum class NavZone(val spoken: String, val shortTag: String) {
    LEFT("on your left", "L"),
    AHEAD("ahead", "C"),
    RIGHT("on your right", "R"),
}

enum class HazardUrgency { CRITICAL, WARNING, INFO }

data class NavObstacle(
    val trackId: Int,
    val label: String,
    val confidence: Float,
    val distanceMeters: Float, // Latency-compensated lead distance in meters
    val closingSpeedMps: Float,
    val azimuthDeg: Float,
    val zone: NavZone,
    val urgency: HazardUrgency,
    val isVehicle: Boolean,
    val isApproachingFast: Boolean,
    val isUnlabeledBarrier: Boolean = false,
    val isOverhead: Boolean = false,
)

data class NavFrameResult(
    val primaryHazard: NavObstacle?,
    val obstacleCount: Int,
    val trackedCount: Int,
    val leftClearanceMeters: Float,
    val centerClearanceMeters: Float,
    val rightClearanceMeters: Float,
    val closingSpeedMps: Float,
    val ttcSeconds: Float,
    val suggestedEscape: String?, // "left clear", "right clear", "path blocked", or null
    val pitchDeg: Int,
    val floorHeightMeters: Float,
    val phoneAimedOffHorizon: Boolean,
    val detMs: Long,
    val depthMs: Long,
)

private data class GravityVec(val x: Float, val y: Float, val z: Float)
private data class CameraIntrinsics(
    val focalMm: Float,
    val sensorLongMm: Float,
    val sensorShortMm: Float,
)

private data class SpatialDet3D(
    val classId: Int,
    val score: Float,
    val xCenter: Float,
    val xMin: Float,
    val xMax: Float,
    val zFwd: Float,
    val nx1: Float,
    val ny1: Float,
    val nx2: Float,
    val ny2: Float,
)

private class SpatialTrack(
    val id: Int,
    var x: Float,
    var z: Float,
    var vx: Float,
    var vz: Float, // positive = closing toward user (-dZ/dt)
    var halfWidthX: Float,
    var nx1: Float,
    var ny1: Float,
    var nx2: Float,
    var ny2: Float,
    var bestClassId: Int,
    var lastScore: Float,
    val classVotes: HashMap<Int, Float>,
    var hits: Int = 1,
    var missedFrames: Int = 0,
)

class NavigationEngine {
    companion object {
        private const val DET_SIZE = 640
        private const val DET_PLANE = DET_SIZE * DET_SIZE
        private const val DEPTH_SIZE = 512
        private const val DEPTH_PLANE = DEPTH_SIZE * DEPTH_SIZE
        private const val LETTERBOX_GRAY = 114f / 255f

        private const val PERSON_CONF_THRESHOLD = 0.60f
        private const val VEHICLE_CONF_THRESHOLD = 0.45f
        private const val DEFAULT_CONF_THRESHOLD = 0.52f

        // 32x48 Stixel World grid + 16-bin Virtual 2D LiDAR (-40° .. +40°)
        private const val GRID_COLS = 32
        private const val GRID_ROWS = 48
        private const val GRID_TOTAL = GRID_COLS * GRID_ROWS
        private const val NUM_BINS = 16
        private const val HALF_LIDAR_FOV_DEG = 40f

        private const val BODY_HALF_WIDTH_M = 0.42f
        private const val STIXEL_START_ABOVE_FLOOR_M = 0.16f
        private const val STIXEL_TOP_ABOVE_FLOOR_M = 0.30f
        private const val STIXEL_MIN_HEIGHT_M = 0.18f
        private const val MAX_OBSTACLE_ABOVE_CAM_M = 0.65f

        // 3D alpha-beta tracker gains
        private const val TRACK_ALPHA = 0.65f
        private const val TRACK_BETA = 0.25f
        private const val FAST_APPROACH_MPS = 1.55f

        private val COCO_NAMES = arrayOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush",
        )

        private val OBSTACLE_CLASS_IDS = setOf(
            0, 1, 2, 3, 5, 6, 7,             // person & vehicles
            10, 11, 12, 13,                  // hydrant, stop sign, meter, bench
            15, 16, 17, 18, 19,              // domestic & street animals
            24, 28,                          // backpack, suitcase
            56, 57, 58, 59, 60, 72,          // chair, couch, plant, bed, dining table, refrigerator
        )

        private val VEHICLE_CLASS_IDS = setOf(1, 2, 3, 5, 6, 7)
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()

    private var environment: Environment? = null
    private var detModel: CompiledModel? = null
    private var depthModel: CompiledModel? = null
    private var detInputs: List<TensorBuffer> = emptyList()
    private var detOutputs: List<TensorBuffer> = emptyList()
    private var depthInputs: List<TensorBuffer> = emptyList()
    private var depthOutputs: List<TensorBuffer> = emptyList()

    private var activeBackend: String = "UNINITIALIZED"

    @Volatile private var latestGravity = GravityVec(0f, 9.81f, 0f)
    @Volatile private var intrinsics = CameraIntrinsics(4.5f, 6.4f, 4.8f)

    // Temporal ground-plane & 3D multi-object tracker state (single-thread executor only)
    private var emaLeft = Float.NaN
    private var emaCenter = Float.NaN
    private var emaRight = Float.NaN
    private var emaFloorA = 0f
    private var emaFloorB = -1.15f
    private var floorLocked = false
    private var lastFrameTsMs = 0L

    private var nextTrackId = 1
    private val semanticTracks = mutableListOf<SpatialTrack>()
    private var barrierTrackId = -1
    private var barrierZ = Float.NaN
    private var barrierVz = 0f
    private var barrierAzDeg = 0f
    private var barrierHits = 0
    private var barrierMisses = 0
    private var barrierOverhead = false

    // Preallocated zero-GC hot buffers
    private val detPixels = IntArray(DET_PLANE)
    private val detInputFloats = FloatArray(3 * DET_PLANE)
    private val depthPixels = IntArray(DEPTH_PLANE)
    private val depthInputFloats = FloatArray(3 * DEPTH_PLANE)
    private val sampleScratch = FloatArray(64)

    // 32x48 column-major 3D grid & RANSAC buffers
    private val gridValid = BooleanArray(GRID_TOTAL)
    private val gridX = FloatArray(GRID_TOTAL)
    private val gridY = FloatArray(GRID_TOTAL)
    private val gridZ = FloatArray(GRID_TOTAL)
    private val floorCandZ = FloatArray(GRID_TOTAL)
    private val floorCandY = FloatArray(GRID_TOTAL)
    private val binClearance = FloatArray(NUM_BINS)
    private val tunnelStixelZ = FloatArray(GRID_COLS)
    private val tunnelStixelX = FloatArray(GRID_COLS)
    private val tunnelOrder = IntArray(GRID_COLS)
    private val runZScratch = FloatArray(GRID_ROWS)

    fun updateScreenGravity(gx: Float, gy: Float, gz: Float) {
        val norm = sqrt(gx * gx + gy * gy + gz * gz)
        if (norm > 1.0f) {
            latestGravity = GravityVec(gx, gy, gz)
        }
    }

    fun updateCameraIntrinsics(focalMm: Float, sensorLongMm: Float, sensorShortMm: Float) {
        if (focalMm > 0.5f && sensorLongMm > 1.0f && sensorShortMm > 1.0f) {
            intrinsics = CameraIntrinsics(focalMm, sensorLongMm, sensorShortMm)
            Log.i(
                "VisionAssist",
                "Camera intrinsics: f=${"%.2f".format(focalMm)}mm sensor=${"%.2f".format(sensorLongMm)}x${"%.2f".format(sensorShortMm)}mm",
            )
        }
    }

    suspend fun initialize(detPath: String, depthPath: String): String = withContext(dispatcher) {
        if (detModel != null && depthModel != null) return@withContext activeBackend

        val env = environment ?: Environment.create().also { environment = it }

        val (detLoaded, detTag) = loadSingleModel(detPath, env, "YOLO26n")
        val (depthLoaded, depthTag) = loadSingleModel(depthPath, env, "YOLO26n-Depth")

        detModel = detLoaded
        depthModel = depthLoaded
        detInputs = detLoaded.createInputBuffers()
        detOutputs = detLoaded.createOutputBuffers()
        depthInputs = depthLoaded.createInputBuffers()
        depthOutputs = depthLoaded.createOutputBuffers()

        detInputFloats.fill(LETTERBOX_GRAY)
        detInputs[0].writeFloat(detInputFloats)
        detLoaded.run(detInputs, detOutputs)
        detOutputs[0].readFloat()

        depthInputFloats.fill(0.5f)
        depthInputs[0].writeFloat(depthInputFloats)
        depthLoaded.run(depthInputs, depthOutputs)
        depthOutputs[0].readFloat()

        activeBackend = if (detTag == depthTag) detTag else "$detTag/$depthTag"
        Log.i("VisionAssist", "NavigationEngine ready on $activeBackend")
        activeBackend
    }

    fun resetTemporalState() {
        executor.execute {
            emaLeft = Float.NaN
            emaCenter = Float.NaN
            emaRight = Float.NaN
            emaFloorA = 0f
            emaFloorB = -1.15f
            floorLocked = false
            lastFrameTsMs = 0L
            semanticTracks.clear()
            nextTrackId = 1
            resetBarrierTrack()
        }
    }

    private fun resetBarrierTrack() {
        barrierTrackId = -1
        barrierZ = Float.NaN
        barrierVz = 0f
        barrierAzDeg = 0f
        barrierHits = 0
        barrierMisses = 0
        barrierOverhead = false
    }

    private fun loadSingleModel(
        path: String,
        env: Environment,
        label: String,
    ): Pair<CompiledModel, String> {
        return try {
            CompiledModel.create(path, CompiledModel.Options(Accelerator.GPU), env) to "GPU"
        } catch (e: Exception) {
            Log.w("VisionAssist", "$label GPU init failed, falling back to CPU: ${e.message}")
            CompiledModel.create(path, CompiledModel.Options(Accelerator.CPU), env) to "CPU"
        }
    }

    private data class RawDet(
        val nx1: Float,
        val ny1: Float,
        val nx2: Float,
        val ny2: Float,
        val score: Float,
        val classId: Int,
    )

    private data class WorldBasis(
        val rx: Float, val ry: Float, val rz: Float,
        val ux: Float, val uy: Float, val uz: Float,
        val fx: Float, val fy: Float, val fz: Float,
        val pitchDeg: Int,
        val offHorizon: Boolean,
    )

    private data class StixelScan(
        val leftMeters: Float,
        val centerMeters: Float,
        val rightMeters: Float,
        val tunnelMeters: Float,
        val tunnelAzimuthDeg: Float,
        val tunnelStixelCols: Int,
        val tunnelOverheadOnly: Boolean,
        val floorHeightAt15m: Float,
        val suggestedEscape: String?,
    )

    /**
     * Fuses IMU-aligned 3D metric depth, RANSAC ground-plane fitting, vertical Stixels,
     * and 3D alpha-beta multi-object tracking with latency lead compensation.
     */
    suspend fun analyzeFrame(uprightBitmap: Bitmap): NavFrameResult = withContext(dispatcher) {
        val dModel = detModel
        val zModel = depthModel
        if (dModel == null || zModel == null) {
            return@withContext emptyResult(offHorizon = false, pitchDeg = 0)
        }

        val basis = buildWorldBasis(latestGravity)
        if (basis.offHorizon) {
            semanticTracks.clear()
            resetBarrierTrack()
            lastFrameTsMs = 0L
            return@withContext emptyResult(offHorizon = true, pitchDeg = basis.pitchDeg)
        }

        val (tanHalfX, tanHalfY) = computeTanHalfFov(uprightBitmap.width, uprightBitmap.height)

        val t0 = SystemClock.elapsedRealtime()
        val dets = runDetection(uprightBitmap, dModel)
        val t1 = SystemClock.elapsedRealtime()
        val depthMap = runMetricDepth(uprightBitmap, zModel)
        val t2 = SystemClock.elapsedRealtime()

        val dtSec = if (lastFrameTsMs > 0L) (t2 - lastFrameTsMs) / 1000f else 0f
        if (dtSec > 1.25f) {
            semanticTracks.clear()
            resetBarrierTrack()
        }
        lastFrameTsMs = t2

        val hasDepth = depthMap.size >= DEPTH_PLANE
        val stixels = if (hasDepth) {
            runStixelLidar3D(depthMap, basis, tanHalfX, tanHalfY)
        } else {
            StixelScan(
                leftMeters = Float.POSITIVE_INFINITY,
                centerMeters = Float.POSITIVE_INFINITY,
                rightMeters = Float.POSITIVE_INFINITY,
                tunnelMeters = Float.POSITIVE_INFINITY,
                tunnelAzimuthDeg = 0f,
                tunnelStixelCols = 0,
                tunnelOverheadOnly = false,
                floorHeightAt15m = emaFloorB,
                suggestedEscape = null,
            )
        }

        val rawCenterMin = min(stixels.centerMeters, stixels.tunnelMeters)
        emaLeft = updateClearanceEma(emaLeft, stixels.leftMeters)
        emaCenter = updateClearanceEma(emaCenter, rawCenterMin)
        emaRight = updateClearanceEma(emaRight, stixels.rightMeters)

        val smoothLeft = if (emaLeft.isFinite()) emaLeft else Float.POSITIVE_INFINITY
        val smoothCenter = if (emaCenter.isFinite()) emaCenter else Float.POSITIVE_INFINITY
        val smoothRight = if (emaRight.isFinite()) emaRight else Float.POSITIVE_INFINITY

        // Project floor-validated YOLO detections into 3D world space
        val frameDets3D = mutableListOf<SpatialDet3D>()
        if (hasDepth) {
            for (det in dets) {
                val zCam = estimateObjectDepthMeters(depthMap, det.nx1, det.ny1, det.nx2, det.ny2)
                if (!zCam.isFinite() || zCam <= 0.22f) continue

                val uCenter = (det.nx1 + det.nx2) * 0.5f
                val vCenter = (det.ny1 + det.ny2) * 0.5f
                val xcCenter = (2f * uCenter - 1f) * tanHalfX * zCam
                val ycCenter = (2f * vCenter - 1f) * tanHalfY * zCam
                val xWorldCenter = xcCenter * basis.rx + ycCenter * basis.ry + zCam * basis.rz
                val zWorldFwd = xcCenter * basis.fx + ycCenter * basis.fy + zCam * basis.fz
                if (zWorldFwd <= 0.22f || zWorldFwd > 9.0f) continue

                // Reject flat floor-pattern detections whose top edge does not rise above fitted floor
                val ycTop = (2f * det.ny1 - 1f) * tanHalfY * zCam
                val yWorldTop = xcCenter * basis.ux + ycTop * basis.uy + zCam * basis.uz
                val groundYAtObj = emaFloorA * zWorldFwd + emaFloorB
                if (yWorldTop < groundYAtObj + 0.28f) continue

                val xcLeft = (2f * det.nx1 - 1f) * tanHalfX * zCam
                val xcRight = (2f * det.nx2 - 1f) * tanHalfX * zCam
                val xWorldLeft = xcLeft * basis.rx + ycCenter * basis.ry + zCam * basis.rz
                val xWorldRight = xcRight * basis.rx + ycCenter * basis.ry + zCam * basis.rz

                frameDets3D.add(
                    SpatialDet3D(
                        classId = det.classId,
                        score = det.score,
                        xCenter = xWorldCenter,
                        xMin = min(xWorldLeft, xWorldRight),
                        xMax = max(xWorldLeft, xWorldRight),
                        zFwd = zWorldFwd,
                        nx1 = det.nx1,
                        ny1 = det.ny1,
                        nx2 = det.nx2,
                        ny2 = det.ny2,
                    )
                )
            }
        }

        // Update 3D alpha-beta semantic tracks (handles class flickers, zone crossings & 1-frame dropouts)
        val validDt = dtSec.coerceIn(0.06f, 0.90f)
        updateSemanticTracks(frameDets3D, if (dtSec in 0.05f..1.25f) validDt else 0f)

        val latencyLeadSec = (((t2 - t0) / 1000f) + 0.08f).coerceIn(0.10f, 0.38f)
        val confirmedObstacles = mutableListOf<NavObstacle>()

        for (track in semanticTracks) {
            if (track.missedFrames > 1) continue
            val isVehicle = track.bestClassId in VEHICLE_CLASS_IDS
            val minX = track.x - track.halfWidthX
            val maxX = track.x + track.halfWidthX
            val overlapsBodyTunnel = maxX >= -BODY_HALF_WIDTH_M && minX <= BODY_HALF_WIDTH_M
            val zone = when {
                overlapsBodyTunnel -> NavZone.AHEAD
                track.x < 0f -> NavZone.LEFT
                else -> NavZone.RIGHT
            }

            val confirmed = track.hits >= 2 || (isVehicle && track.lastScore >= 0.70f && zone == NavZone.AHEAD)
            if (!confirmed) continue

            val closingSpeed = max(0f, track.vz)
            val leadDist = (track.z - closingSpeed * latencyLeadSec).coerceAtLeast(0.18f)
            val ttc = if (closingSpeed > 0.25f) leadDist / closingSpeed else Float.POSITIVE_INFINITY
            val fastApproach = closingSpeed >= FAST_APPROACH_MPS && zone == NavZone.AHEAD
            val urgency = classifyUrgency(leadDist, zone, isVehicle, ttc)

            val maxReportDist = when {
                isVehicle && zone == NavZone.AHEAD -> 6.5f
                isVehicle -> 3.5f
                zone == NavZone.AHEAD -> 3.4f
                else -> 1.15f
            }
            if (leadDist <= maxReportDist) {
                val azDeg = Math.toDegrees(atan2(track.x.toDouble(), track.z.toDouble())).toFloat()
                    .coerceIn(-HALF_LIDAR_FOV_DEG, HALF_LIDAR_FOV_DEG)
                confirmedObstacles.add(
                    NavObstacle(
                        trackId = track.id,
                        label = COCO_NAMES[track.bestClassId],
                        confidence = track.lastScore,
                        distanceMeters = leadDist,
                        closingSpeedMps = closingSpeed,
                        azimuthDeg = azDeg,
                        zone = zone,
                        urgency = urgency,
                        isVehicle = isVehicle,
                        isApproachingFast = fastApproach,
                    )
                )
            }
        }

        // Track unlabeled physical Stixel barriers inside the body tunnel with dedicated 1D alpha-beta filter
        val nearestCenterSemantic = confirmedObstacles
            .filter { it.zone == NavZone.AHEAD }
            .minByOrNull { it.distanceMeters }
        val tunnelDist = stixels.tunnelMeters
        val barrierCloserThanSemantic = nearestCenterSemantic == null ||
                (tunnelDist.isFinite() && tunnelDist < nearestCenterSemantic.distanceMeters - 0.45f)
        val hasSolidVerticalBarrier = tunnelDist.isFinite() &&
                tunnelDist in 0.22f..2.35f &&
                stixels.tunnelStixelCols >= 2

        if (barrierCloserThanSemantic && hasSolidVerticalBarrier) {
            if (barrierHits == 0 || !barrierZ.isFinite()) {
                barrierTrackId = nextTrackId++
                barrierZ = tunnelDist
                barrierVz = 0f
                barrierAzDeg = stixels.tunnelAzimuthDeg
                barrierHits = 1
                barrierMisses = 0
                barrierOverhead = stixels.tunnelOverheadOnly
            } else {
                val predZ = if (dtSec in 0.05f..1.25f) {
                    (barrierZ - barrierVz * validDt).coerceAtLeast(0.18f)
                } else {
                    barrierZ
                }
                val rz = tunnelDist - predZ
                barrierZ = (predZ + 0.68f * rz).coerceAtLeast(0.18f)
                if (dtSec in 0.05f..1.25f) {
                    barrierVz = (barrierVz - (0.25f / validDt) * rz).coerceIn(-2.0f, 4.5f)
                }
                barrierAzDeg = 0.6f * stixels.tunnelAzimuthDeg + 0.4f * barrierAzDeg
                barrierHits = min(barrierHits + 1, 20)
                barrierMisses = 0
                barrierOverhead = stixels.tunnelOverheadOnly
            }
        } else if (barrierHits > 0) {
            barrierMisses++
            barrierVz *= 0.70f
            if (barrierMisses >= 2) {
                resetBarrierTrack()
            }
        }

        val barrierConfirmed = barrierHits >= 2 ||
                (barrierHits == 1 && barrierZ.isFinite() && barrierZ <= 1.05f && stixels.tunnelStixelCols >= 3)
        if (barrierConfirmed && barrierMisses == 0 && barrierZ.isFinite()) {
            val bSpeed = max(0f, barrierVz)
            val leadDist = (barrierZ - bSpeed * latencyLeadSec).coerceAtLeast(0.18f)
            val bTtc = if (bSpeed > 0.25f) leadDist / bSpeed else Float.POSITIVE_INFINITY
            val urgency = classifyUrgency(leadDist, NavZone.AHEAD, isVehicle = false, ttc = bTtc)
            if (urgency != HazardUrgency.INFO) {
                confirmedObstacles.add(
                    NavObstacle(
                        trackId = barrierTrackId,
                        label = if (barrierOverhead) "overhead obstacle" else "obstacle",
                        confidence = 1.0f,
                        distanceMeters = leadDist,
                        closingSpeedMps = bSpeed,
                        azimuthDeg = barrierAzDeg.coerceIn(-HALF_LIDAR_FOV_DEG, HALF_LIDAR_FOV_DEG),
                        zone = NavZone.AHEAD,
                        urgency = urgency,
                        isVehicle = false,
                        isApproachingFast = bSpeed >= FAST_APPROACH_MPS,
                        isUnlabeledBarrier = true,
                        isOverhead = barrierOverhead,
                    )
                )
            }
        }

        // Priority: CRITICAL -> Fast Approaching -> WARNING -> AHEAD -> Closest
        val primary = confirmedObstacles.minWithOrNull(
            compareBy<NavObstacle> { urgencyRank(it.urgency) }
                .thenBy { if (it.isApproachingFast) 0 else 1 }
                .thenBy { if (it.zone == NavZone.AHEAD) 0 else 1 }
                .thenBy { it.distanceMeters }
        )

        val escapeCue = if (primary != null && primary.zone == NavZone.AHEAD && primary.distanceMeters <= 2.3f) {
            stixels.suggestedEscape
        } else {
            null
        }

        val primarySpeed = primary?.closingSpeedMps ?: max(0f, barrierVz)
        val primaryTtc = if (primary != null && primarySpeed > 0.25f) {
            primary.distanceMeters / primarySpeed
        } else {
            Float.POSITIVE_INFINITY
        }

        NavFrameResult(
            primaryHazard = primary,
            obstacleCount = confirmedObstacles.size,
            trackedCount = semanticTracks.count { it.hits >= 2 && it.missedFrames <= 1 },
            leftClearanceMeters = smoothLeft,
            centerClearanceMeters = smoothCenter,
            rightClearanceMeters = smoothRight,
            closingSpeedMps = primarySpeed,
            ttcSeconds = primaryTtc,
            suggestedEscape = escapeCue,
            pitchDeg = basis.pitchDeg,
            floorHeightMeters = stixels.floorHeightAt15m,
            phoneAimedOffHorizon = false,
            detMs = t1 - t0,
            depthMs = t2 - t1,
        )
    }

    private fun emptyResult(offHorizon: Boolean, pitchDeg: Int) = NavFrameResult(
        primaryHazard = null,
        obstacleCount = 0,
        trackedCount = 0,
        leftClearanceMeters = Float.POSITIVE_INFINITY,
        centerClearanceMeters = Float.POSITIVE_INFINITY,
        rightClearanceMeters = Float.POSITIVE_INFINITY,
        closingSpeedMps = 0f,
        ttcSeconds = Float.POSITIVE_INFINITY,
        suggestedEscape = null,
        pitchDeg = pitchDeg,
        floorHeightMeters = emaFloorB,
        phoneAimedOffHorizon = offHorizon,
        detMs = 0L,
        depthMs = 0L,
    )

    /** Associates 3D detections to active tracks via Euclidean 3D distance + 2D IoU and updates alpha-beta state. */
    private fun updateSemanticTracks(dets: List<SpatialDet3D>, dtSec: Float) {
        // 1. Predict all existing tracks forward by dtSec
        val predX = FloatArray(semanticTracks.size)
        val predZ = FloatArray(semanticTracks.size)
        for (i in semanticTracks.indices) {
            val tr = semanticTracks[i]
            if (dtSec > 0f) {
                predX[i] = tr.x + tr.vx * dtSec
                predZ[i] = (tr.z - tr.vz * dtSec).coerceAtLeast(0.18f)
            } else {
                predX[i] = tr.x
                predZ[i] = tr.z
            }
        }

        // 2. Build valid (track, det) association candidates and greedily assign lowest cost
        data class MatchCand(val trIdx: Int, val detIdx: Int, val cost: Float)
        val cands = mutableListOf<MatchCand>()
        for (ti in semanticTracks.indices) {
            val tr = semanticTracks[ti]
            val maxDist3D = max(0.65f, 0.30f * predZ[ti])
            for (di in dets.indices) {
                val d = dets[di]
                val dx = d.xCenter - predX[ti]
                val dz = d.zFwd - predZ[ti]
                val dist3D = sqrt(dx * dx + dz * dz)
                val iou = rectIoU(tr.nx1, tr.ny1, tr.nx2, tr.ny2, d.nx1, d.ny1, d.nx2, d.ny2)

                val compatible = dist3D <= maxDist3D || (iou >= 0.25f && abs(dz) <= 0.90f)
                if (!compatible) continue

                val classBonus = if (tr.bestClassId == d.classId) -0.15f else 0.12f
                val cost = dist3D - 0.45f * iou + classBonus
                cands.add(MatchCand(ti, di, cost))
            }
        }
        cands.sortBy { it.cost }

        val matchedTrack = BooleanArray(semanticTracks.size)
        val matchedDet = BooleanArray(dets.size)

        for (c in cands) {
            if (matchedTrack[c.trIdx] || matchedDet[c.detIdx]) continue
            matchedTrack[c.trIdx] = true
            matchedDet[c.detIdx] = true

            val tr = semanticTracks[c.trIdx]
            val d = dets[c.detIdx]
            val rx = d.xCenter - predX[c.trIdx]
            val rz = d.zFwd - predZ[c.trIdx]

            tr.x = predX[c.trIdx] + TRACK_ALPHA * rx
            tr.z = (predZ[c.trIdx] + TRACK_ALPHA * rz).coerceAtLeast(0.18f)
            if (dtSec > 0f) {
                tr.vx = (tr.vx + (TRACK_BETA / dtSec) * rx).coerceIn(-3.0f, 3.0f)
                tr.vz = (tr.vz - (TRACK_BETA / dtSec) * rz).coerceIn(-2.5f, 5.0f)
            }
            val newHalfW = ((d.xMax - d.xMin) * 0.5f).coerceIn(0.12f, 1.5f)
            tr.halfWidthX = 0.6f * newHalfW + 0.4f * tr.halfWidthX
            tr.nx1 = d.nx1
            tr.ny1 = d.ny1
            tr.nx2 = d.nx2
            tr.ny2 = d.ny2
            tr.lastScore = d.score
            tr.hits = min(tr.hits + 1, 50)
            tr.missedFrames = 0

            // Confidence-weighted class voting prevents label flicker across frames
            val iter = tr.classVotes.entries.iterator()
            while (iter.hasNext()) {
                val entry = iter.next()
                val decayed = entry.value * 0.72f
                if (decayed < 0.05f) iter.remove() else entry.setValue(decayed)
            }
            tr.classVotes[d.classId] = (tr.classVotes[d.classId] ?: 0f) + d.score
            tr.bestClassId = tr.classVotes.maxByOrNull { it.value }?.key ?: d.classId
        }

        // 3. Age unmatched tracks (keep for 1 missed frame to bridge single-frame YOLO drops)
        val trIter = semanticTracks.iterator()
        var idx = 0
        while (trIter.hasNext()) {
            val tr = trIter.next()
            if (!matchedTrack[idx]) {
                tr.x = predX[idx]
                tr.z = predZ[idx]
                tr.vx *= 0.75f
                tr.vz *= 0.75f
                tr.missedFrames++
                if (tr.missedFrames > 2) {
                    trIter.remove()
                }
            }
            idx++
        }

        // 4. Spawn new tracks for unmatched detections
        for (di in dets.indices) {
            if (matchedDet[di]) continue
            if (semanticTracks.size >= 14) break
            val d = dets[di]
            val votes = HashMap<Int, Float>().apply { put(d.classId, d.score) }
            semanticTracks.add(
                SpatialTrack(
                    id = nextTrackId++,
                    x = d.xCenter,
                    z = d.zFwd,
                    vx = 0f,
                    vz = 0f,
                    halfWidthX = ((d.xMax - d.xMin) * 0.5f).coerceIn(0.12f, 1.5f),
                    nx1 = d.nx1,
                    ny1 = d.ny1,
                    nx2 = d.nx2,
                    ny2 = d.ny2,
                    bestClassId = d.classId,
                    lastScore = d.score,
                    classVotes = votes,
                )
            )
        }
    }

    private fun buildWorldBasis(g: GravityVec): WorldBasis {
        val norm = sqrt(g.x * g.x + g.y * g.y + g.z * g.z).coerceAtLeast(1e-4f)
        val ux = g.x / norm
        val uy = -g.y / norm
        val uz = -g.z / norm

        val sinPitchDown = (-uz).coerceIn(-1f, 1f)
        val pitchDeg = (-Math.toDegrees(asin(sinPitchDown.toDouble()))).roundToInt()

        val fxRaw = -uz * ux
        val fyRaw = -uz * uy
        val fzRaw = 1f - uz * uz
        val fNorm = sqrt(fxRaw * fxRaw + fyRaw * fyRaw + fzRaw * fzRaw)

        if (fNorm < 0.42f || pitchDeg < -62 || pitchDeg > 48) {
            return WorldBasis(1f, 0f, 0f, ux, uy, uz, 0f, 0f, 1f, pitchDeg, offHorizon = true)
        }

        val fx = fxRaw / fNorm
        val fy = fyRaw / fNorm
        val fz = fzRaw / fNorm

        val rxRaw = fy * uz - fz * uy
        val ryRaw = fz * ux - fx * uz
        val rzRaw = fx * uy - fy * ux
        val rNorm = sqrt(rxRaw * rxRaw + ryRaw * ryRaw + rzRaw * rzRaw).coerceAtLeast(1e-4f)

        return WorldBasis(
            rx = rxRaw / rNorm,
            ry = ryRaw / rNorm,
            rz = rzRaw / rNorm,
            ux = ux,
            uy = uy,
            uz = uz,
            fx = fx,
            fy = fy,
            fz = fz,
            pitchDeg = pitchDeg,
            offHorizon = false,
        )
    }

    private fun computeTanHalfFov(imgW: Int, imgH: Int): Pair<Float, Float> {
        val cam = intrinsics
        val sensorAspect = cam.sensorLongMm / cam.sensorShortMm
        val imgLong = max(imgW, imgH).toFloat()
        val imgShort = min(imgW, imgH).toFloat().coerceAtLeast(1f)
        val imgAspect = imgLong / imgShort

        val activeLong: Float
        val activeShort: Float
        if (imgAspect >= sensorAspect) {
            activeLong = cam.sensorLongMm
            activeShort = cam.sensorLongMm / imgAspect
        } else {
            activeShort = cam.sensorShortMm
            activeLong = cam.sensorShortMm * imgAspect
        }

        val tanHalfLong = (activeLong * 0.5f) / cam.focalMm
        val tanHalfShort = (activeShort * 0.5f) / cam.focalMm
        return if (imgW >= imgH) {
            tanHalfLong to tanHalfShort
        } else {
            tanHalfShort to tanHalfLong
        }
    }

    private fun runStixelLidar3D(
        depthMap: FloatArray,
        basis: WorldBasis,
        tanHalfX: Float,
        tanHalfY: Float,
    ): StixelScan {
        var floorCount = 0

        for (c in 0 until GRID_COLS) {
            val px = 8 + c * 16
            val ndcX = (2f * (px + 0.5f) / DEPTH_SIZE) - 1f
            val colBase = c * GRID_ROWS
            for (r in 0 until GRID_ROWS) {
                val py = 16 + r * 10
                val idx = colBase + r
                val zCam = depthMap[py * DEPTH_SIZE + px]
                if (!zCam.isFinite() || zCam !in 0.20f..10.0f) {
                    gridValid[idx] = false
                    continue
                }
                val ndcY = (2f * (py + 0.5f) / DEPTH_SIZE) - 1f
                val xc = ndcX * tanHalfX * zCam
                val yc = ndcY * tanHalfY * zCam

                val xw = xc * basis.rx + yc * basis.ry + zCam * basis.rz
                val yw = xc * basis.ux + yc * basis.uy + zCam * basis.uz
                val zw = xc * basis.fx + yc * basis.fy + zCam * basis.fz

                if (zw in 0.20f..9.0f) {
                    gridValid[idx] = true
                    gridX[idx] = xw
                    gridY[idx] = yw
                    gridZ[idx] = zw

                    if (r >= 18 && zw in 0.55f..5.0f && yw in -2.00f..-0.35f) {
                        floorCandZ[floorCount] = zw
                        floorCandY[floorCount] = yw
                        floorCount++
                    }
                } else {
                    gridValid[idx] = false
                }
            }
        }

        fitGroundPlaneRansac(floorCount)

        binClearance.fill(Float.POSITIVE_INFINITY)
        var tunnelCols = 0
        var tunnelBodyCols = 0
        var tunnelOverheadCols = 0

        for (c in 0 until GRID_COLS) {
            val colBase = c * GRID_ROWS
            var bestColZ = Float.POSITIVE_INFINITY
            var bestColX = 0f
            var bestColIsOverhead = false

            var runLen = 0
            var runMinZ = Float.POSITIVE_INFINITY
            var runMaxZ = 0f
            var runMinY = Float.POSITIVE_INFINITY
            var runMaxY = Float.NEGATIVE_INFINITY
            var runSumX = 0f
            var prevRunZ = 0f

            fun finalizeRun() {
                if (runLen >= 3) {
                    runZScratch.sort(0, runLen)
                    val stixelZ = runZScratch[((runLen - 1) * 0.25f).roundToInt()]
                    val maxDepthSpread = max(0.38f, 0.24f * runMinZ)
                    val verticalSpan = runMaxY - runMinY
                    val groundAtStixel = emaFloorA * stixelZ + emaFloorB
                    val heightAboveFloor = runMaxY - groundAtStixel
                    val requiredTopHeight = max(STIXEL_TOP_ABOVE_FLOOR_M, 0.11f * stixelZ)

                    if ((runMaxZ - runMinZ) <= maxDepthSpread &&
                        verticalSpan >= STIXEL_MIN_HEIGHT_M &&
                        heightAboveFloor >= requiredTopHeight &&
                        stixelZ < bestColZ
                    ) {
                        bestColZ = stixelZ
                        bestColX = runSumX / runLen
                        bestColIsOverhead = runMinY > 0.10f
                    }
                }
                runLen = 0
                runMinZ = Float.POSITIVE_INFINITY
                runMaxZ = 0f
                runMinY = Float.POSITIVE_INFINITY
                runMaxY = Float.NEGATIVE_INFINITY
                runSumX = 0f
            }

            for (r in GRID_ROWS - 1 downTo 0) {
                val idx = colBase + r
                if (!gridValid[idx]) {
                    finalizeRun()
                    continue
                }
                val zw = gridZ[idx]
                val yw = gridY[idx]
                val groundY = emaFloorA * zw + emaFloorB
                val isAboveFloor = zw in 0.22f..4.5f &&
                        yw > (groundY + STIXEL_START_ABOVE_FLOOR_M) &&
                        yw < MAX_OBSTACLE_ABOVE_CAM_M

                if (!isAboveFloor) {
                    finalizeRun()
                    continue
                }

                if (runLen > 0) {
                    val stepJump = abs(zw - prevRunZ)
                    val maxStepJump = max(0.24f, 0.15f * min(zw, prevRunZ))
                    if (stepJump > maxStepJump) {
                        finalizeRun()
                    }
                }

                runZScratch[runLen++] = zw
                prevRunZ = zw
                if (zw < runMinZ) runMinZ = zw
                if (zw > runMaxZ) runMaxZ = zw
                if (yw < runMinY) runMinY = yw
                if (yw > runMaxY) runMaxY = yw
                runSumX += gridX[idx]
            }
            finalizeRun()

            if (bestColZ.isFinite()) {
                if (abs(bestColX) <= BODY_HALF_WIDTH_M && tunnelCols < tunnelStixelZ.size) {
                    tunnelStixelZ[tunnelCols] = bestColZ
                    tunnelStixelX[tunnelCols] = bestColX
                    tunnelOrder[tunnelCols] = tunnelCols
                    tunnelCols++
                    if (bestColIsOverhead) tunnelOverheadCols++ else tunnelBodyCols++
                }

                val azDeg = Math.toDegrees(atan2(bestColX.toDouble(), bestColZ.toDouble())).toFloat()
                if (azDeg in -HALF_LIDAR_FOV_DEG..HALF_LIDAR_FOV_DEG) {
                    val binIdx = (((azDeg + HALF_LIDAR_FOV_DEG) / (2f * HALF_LIDAR_FOV_DEG)) * NUM_BINS)
                        .toInt()
                        .coerceIn(0, NUM_BINS - 1)
                    if (bestColZ < binClearance[binIdx]) {
                        binClearance[binIdx] = bestColZ
                    }
                }
            }
        }

        // Insertion-sort tunnel columns by Z so we select the 2nd-closest stixel column and its true X azimuth
        var tunnelMeters = Float.POSITIVE_INFINITY
        var tunnelAzDeg = 0f
        if (tunnelCols >= 2) {
            for (i in 1 until tunnelCols) {
                val keyIdx = tunnelOrder[i]
                val keyZ = tunnelStixelZ[keyIdx]
                var j = i - 1
                while (j >= 0 && tunnelStixelZ[tunnelOrder[j]] > keyZ) {
                    tunnelOrder[j + 1] = tunnelOrder[j]
                    j--
                }
                tunnelOrder[j + 1] = keyIdx
            }
            val chosen = tunnelOrder[1]
            tunnelMeters = tunnelStixelZ[chosen]
            tunnelAzDeg = Math.toDegrees(atan2(tunnelStixelX[chosen].toDouble(), tunnelMeters.toDouble())).toFloat()
        }
        val tunnelOverheadOnly = tunnelOverheadCols >= 2 && tunnelBodyCols == 0

        val leftClear = minBinClearance(0, 4)
        val centerClear = min(minBinClearance(5, 10), tunnelMeters)
        val rightClear = minBinClearance(11, 15)

        val openThresh = if (centerClear.isFinite()) max(centerClear + 0.55f, 1.80f) else 1.80f
        var bestRunLen = 0
        var bestRunStart = -1
        var curStart = -1
        for (b in 0 until NUM_BINS) {
            val isOpen = !binClearance[b].isFinite() || binClearance[b] >= openThresh
            if (isOpen) {
                if (curStart == -1) curStart = b
                val len = b - curStart + 1
                if (len > bestRunLen) {
                    bestRunLen = len
                    bestRunStart = curStart
                }
            } else {
                curStart = -1
            }
        }

        val suggestedEscape = when {
            bestRunLen >= 3 -> {
                val gapCenterBin = bestRunStart + bestRunLen * 0.5f
                when {
                    gapCenterBin < 6.5f -> "left clear"
                    gapCenterBin > 9.5f -> "right clear"
                    else -> null
                }
            }
            centerClear <= 1.5f && leftClear <= 1.5f && rightClear <= 1.5f -> "path blocked"
            else -> null
        }

        return StixelScan(
            leftMeters = leftClear,
            centerMeters = centerClear,
            rightMeters = rightClear,
            tunnelMeters = tunnelMeters,
            tunnelAzimuthDeg = tunnelAzDeg,
            tunnelStixelCols = tunnelCols,
            tunnelOverheadOnly = tunnelOverheadOnly,
            floorHeightAt15m = emaFloorA * 1.5f + emaFloorB,
            suggestedEscape = suggestedEscape,
        )
    }

    private fun fitGroundPlaneRansac(count: Int) {
        if (count < 28) return

        var bestScore = Int.MIN_VALUE
        var bestA = 0f
        var bestB = 0f
        var bestInliers = 0

        val stepI = max(1, count / 18)
        val offsets = intArrayOf(count / 3, count / 2, (count * 2) / 3)

        var i = 0
        while (i < count) {
            val z1 = floorCandZ[i]
            val y1 = floorCandY[i]
            for (off in offsets) {
                val j = (i + off) % count
                val z2 = floorCandZ[j]
                val dz = z2 - z1
                if (abs(dz) < 0.45f) continue

                val a = (floorCandY[j] - y1) / dz
                if (abs(a) > 0.34f) continue
                val b = y1 - a * z1
                if (b !in -1.95f..-0.40f) continue

                var inliers = 0
                var belowCount = 0
                var minZ = Float.POSITIVE_INFINITY
                var maxZ = 0f

                for (k in 0 until count) {
                    val zk = floorCandZ[k]
                    val predY = a * zk + b
                    val diff = floorCandY[k] - predY
                    if (abs(diff) <= 0.14f) {
                        inliers++
                        if (zk < minZ) minZ = zk
                        if (zk > maxZ) maxZ = zk
                    } else if (diff < -0.18f) {
                        belowCount++
                    }
                }

                if (inliers >= 24 && (maxZ - minZ) >= 0.65f) {
                    val score = inliers - 2 * belowCount
                    if (score > bestScore) {
                        bestScore = score
                        bestA = a
                        bestB = b
                        bestInliers = inliers
                    }
                }
            }
            i += stepI
        }

        if (bestInliers >= 24 && bestScore >= 16) {
            if (!floorLocked) {
                emaFloorA = bestA
                emaFloorB = bestB
                floorLocked = true
            } else {
                val alpha = if (abs(bestB - emaFloorB) <= 0.38f) 0.35f else 0.08f
                emaFloorA = alpha * bestA + (1f - alpha) * emaFloorA
                emaFloorB = alpha * bestB + (1f - alpha) * emaFloorB
            }
        }
    }

    private fun minBinClearance(startBin: Int, endBin: Int): Float {
        var best = Float.POSITIVE_INFINITY
        for (b in startBin..endBin) {
            val d = binClearance[b]
            if (d < best) best = d
        }
        return best
    }

    private fun updateClearanceEma(prev: Float, current: Float): Float {
        if (!current.isFinite()) return Float.POSITIVE_INFINITY
        if (!prev.isFinite()) return current
        val alpha = if (current < prev) 0.85f else 0.45f
        return alpha * current + (1f - alpha) * prev
    }

    private fun runDetection(source: Bitmap, model: CompiledModel): List<RawDet> {
        val scale = min(DET_SIZE.toFloat() / source.width, DET_SIZE.toFloat() / source.height)
        val newW = (source.width * scale).roundToInt().coerceIn(1, DET_SIZE)
        val newH = (source.height * scale).roundToInt().coerceIn(1, DET_SIZE)
        val padX = (DET_SIZE - newW) / 2
        val padY = (DET_SIZE - newH) / 2

        val scaled = Bitmap.createScaledBitmap(source, newW, newH, true)
        try {
            scaled.getPixels(detPixels, 0, newW, 0, 0, newW, newH)
        } finally {
            if (scaled !== source) scaled.recycle()
        }

        detInputFloats.fill(LETTERBOX_GRAY)
        for (y in 0 until newH) {
            val srcRow = y * newW
            val dstRow = (y + padY) * DET_SIZE + padX
            for (x in 0 until newW) {
                val px = detPixels[srcRow + x]
                val dstIdx = dstRow + x
                detInputFloats[dstIdx] = ((px shr 16) and 0xFF) / 255f
                detInputFloats[DET_PLANE + dstIdx] = ((px shr 8) and 0xFF) / 255f
                detInputFloats[2 * DET_PLANE + dstIdx] = (px and 0xFF) / 255f
            }
        }

        detInputs[0].writeFloat(detInputFloats)
        model.run(detInputs, detOutputs)
        val out = detOutputs[0].readFloat()
        val numRows = out.size / 6
        val candidates = mutableListOf<RawDet>()

        for (i in 0 until numRows) {
            val base = i * 6
            val score = out[base + 4]
            val classId = out[base + 5].roundToInt()
            if (classId !in OBSTACLE_CLASS_IDS || classId !in COCO_NAMES.indices) continue

            val minConf = when {
                classId == 0 -> PERSON_CONF_THRESHOLD
                classId in VEHICLE_CLASS_IDS -> VEHICLE_CONF_THRESHOLD
                else -> DEFAULT_CONF_THRESHOLD
            }
            if (score < minConf) continue

            val nx1 = ((out[base] - padX) / newW.toFloat()).coerceIn(0f, 1f)
            val ny1 = ((out[base + 1] - padY) / newH.toFloat()).coerceIn(0f, 1f)
            val nx2 = ((out[base + 2] - padX) / newW.toFloat()).coerceIn(0f, 1f)
            val ny2 = ((out[base + 3] - padY) / newH.toFloat()).coerceIn(0f, 1f)
            val bw = nx2 - nx1
            val bh = ny2 - ny1
            if (bw < 0.04f || bh < 0.05f) continue

            if (bw > 0.88f && bh > 0.88f && score < 0.80f) continue
            if (ny1 > 0.72f) continue
            if (classId == 0) {
                if (ny1 > 0.64f) continue
                if (bw > bh * 2.0f && score < 0.78f) continue
            }

            candidates.add(RawDet(nx1, ny1, nx2, ny2, score, classId))
        }

        val sorted = candidates.sortedByDescending { it.score }
        val kept = mutableListOf<RawDet>()
        for (cand in sorted) {
            val duplicate = kept.any { rectIoU(cand.nx1, cand.ny1, cand.nx2, cand.ny2, it.nx1, it.ny1, it.nx2, it.ny2) > 0.65f }
            if (!duplicate) {
                kept.add(cand)
                if (kept.size >= 10) break
            }
        }
        return kept
    }

    private fun runMetricDepth(source: Bitmap, model: CompiledModel): FloatArray {
        val stretched = Bitmap.createScaledBitmap(source, DEPTH_SIZE, DEPTH_SIZE, true)
        try {
            stretched.getPixels(depthPixels, 0, DEPTH_SIZE, 0, 0, DEPTH_SIZE, DEPTH_SIZE)
        } finally {
            if (stretched !== source) stretched.recycle()
        }

        for (i in 0 until DEPTH_PLANE) {
            val px = depthPixels[i]
            depthInputFloats[i] = ((px shr 16) and 0xFF) / 255f
            depthInputFloats[DEPTH_PLANE + i] = ((px shr 8) and 0xFF) / 255f
            depthInputFloats[2 * DEPTH_PLANE + i] = (px and 0xFF) / 255f
        }

        depthInputs[0].writeFloat(depthInputFloats)
        model.run(depthInputs, depthOutputs)
        return depthOutputs[0].readFloat()
    }

    private fun estimateObjectDepthMeters(
        depthMap: FloatArray,
        nx1: Float,
        ny1: Float,
        nx2: Float,
        ny2: Float,
    ): Float {
        val bw = nx2 - nx1
        val bh = ny2 - ny1
        val ix1 = ((nx1 + bw * 0.25f) * (DEPTH_SIZE - 1)).roundToInt().coerceIn(0, DEPTH_SIZE - 1)
        val ix2 = ((nx2 - bw * 0.25f) * (DEPTH_SIZE - 1)).roundToInt().coerceIn(ix1, DEPTH_SIZE - 1)
        val iy1 = ((ny1 + bh * 0.25f) * (DEPTH_SIZE - 1)).roundToInt().coerceIn(0, DEPTH_SIZE - 1)
        val iy2 = ((ny2 - bh * 0.25f) * (DEPTH_SIZE - 1)).roundToInt().coerceIn(iy1, DEPTH_SIZE - 1)

        val steps = 7
        var count = 0
        for (gy in 0 until steps) {
            val py = if (iy2 == iy1) iy1 else iy1 + ((iy2 - iy1) * gy) / (steps - 1)
            val rowOff = py * DEPTH_SIZE
            for (gx in 0 until steps) {
                val px = if (ix2 == ix1) ix1 else ix1 + ((ix2 - ix1) * gx) / (steps - 1)
                val d = depthMap[rowOff + px]
                if (d.isFinite() && d in 0.15f..60f) {
                    sampleScratch[count++] = d
                }
            }
        }
        if (count == 0) return Float.POSITIVE_INFINITY
        sampleScratch.sort(0, count)
        val p30Idx = ((count - 1) * 0.30f).roundToInt().coerceIn(0, count - 1)
        return sampleScratch[p30Idx]
    }

    private fun classifyUrgency(
        dist: Float,
        zone: NavZone,
        isVehicle: Boolean,
        ttc: Float,
    ): HazardUrgency {
        return when {
            isVehicle && zone == NavZone.AHEAD && (dist <= 3.5f || ttc <= 2.2f) -> HazardUrgency.CRITICAL
            zone == NavZone.AHEAD && (dist <= 1.30f || (dist <= 2.25f && ttc <= 1.45f)) -> HazardUrgency.CRITICAL
            isVehicle && dist <= 5.0f -> HazardUrgency.WARNING
            zone == NavZone.AHEAD && (dist <= 2.50f || (dist <= 3.40f && ttc <= 2.3f)) -> HazardUrgency.WARNING
            zone != NavZone.AHEAD && dist <= 1.05f -> HazardUrgency.WARNING
            else -> HazardUrgency.INFO
        }
    }

    private fun urgencyRank(u: HazardUrgency): Int = when (u) {
        HazardUrgency.CRITICAL -> 0
        HazardUrgency.WARNING -> 1
        HazardUrgency.INFO -> 2
    }

    private fun rectIoU(
        ax1: Float, ay1: Float, ax2: Float, ay2: Float,
        bx1: Float, by1: Float, bx2: Float, by2: Float,
    ): Float {
        val il = max(ax1, bx1)
        val it = max(ay1, by1)
        val ir = min(ax2, bx2)
        val ib = min(ay2, by2)
        if (ir <= il || ib <= it) return 0f
        val inter = (ir - il) * (ib - it)
        val areaA = (ax2 - ax1) * (ay2 - ay1)
        val areaB = (bx2 - bx1) * (by2 - by1)
        return inter / max(1e-6f, areaA + areaB - inter)
    }

    fun close() {
        executor.execute {
            detInputs.forEach { it.close() }
            detOutputs.forEach { it.close() }
            depthInputs.forEach { it.close() }
            depthOutputs.forEach { it.close() }
            detInputs = emptyList()
            detOutputs = emptyList()
            depthInputs = emptyList()
            depthOutputs = emptyList()
            detModel?.close()
            depthModel?.close()
            detModel = null
            depthModel = null
            environment?.close()
            environment = null
        }
        executor.shutdown()
    }
}