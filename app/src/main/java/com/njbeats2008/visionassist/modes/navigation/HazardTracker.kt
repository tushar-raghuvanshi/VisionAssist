package com.njbeats2008.visionassist.modes.navigation

import android.os.SystemClock

class HazardTracker {
    private data class AlertRecord(
        val timestampMs: Long,
        val lastProximity: Proximity,
    )

    private val recentAlerts = LinkedHashMap<String, AlertRecord>()
    private val cooldownMs = 4500L

    fun evaluate(detections: List<RawDetection>): Pair<List<HazardDetection>, NavigationAlert?> {
        if (detections.isEmpty()) return emptyList<HazardDetection>() to null

        val classified = detections.map { raw ->
            val zone = classifyZone(raw.box.centerX())
            val proximity = classifyProximity(raw.box.height(), raw.box.bottom)
            HazardDetection(
                label = raw.label,
                confidence = raw.confidence,
                box = raw.box,
                zone = zone,
                proximity = proximity,
            )
        }.sortedWith(
            compareByDescending<HazardDetection> { it.proximity.priority }
                .thenByDescending { if (it.zone == HorizontalZone.CENTER) 1 else 0 }
                .thenByDescending { it.confidence }
        )

        val now = SystemClock.elapsedRealtime()
        synchronized(recentAlerts) {
            recentAlerts.entries.removeAll { now - it.value.timestampMs > cooldownMs * 2 }

            for (hazard in classified) {
                if (hazard.proximity == Proximity.FAR) continue

                val key = "${hazard.label}_${hazard.zone.name}"
                val prev = recentAlerts[key]
                val escalatedToImmediate =
                    hazard.proximity == Proximity.IMMEDIATE && prev?.lastProximity != Proximity.IMMEDIATE

                if (prev == null || (now - prev.timestampMs >= cooldownMs) || escalatedToImmediate) {
                    recentAlerts[key] = AlertRecord(now, hazard.proximity)
                    return classified to formatAlert(hazard)
                }
            }
        }

        return classified to null
    }

    fun formatVlmHints(hazards: List<HazardDetection>): String {
        if (hazards.isEmpty()) return ""
        return hazards.take(5).joinToString("\n") { h ->
            "- ${h.label} (${h.zone.spoken}, ${h.proximity.name.lowercase()})"
        }
    }

    fun reset() {
        synchronized(recentAlerts) { recentAlerts.clear() }
    }

    private fun classifyZone(centerX: Float): HorizontalZone = when {
        centerX < 0.35f -> HorizontalZone.LEFT
        centerX > 0.65f -> HorizontalZone.RIGHT
        else -> HorizontalZone.CENTER
    }

    private fun classifyProximity(heightRatio: Float, bottomEdge: Float): Proximity = when {
        heightRatio >= 0.52f || (bottomEdge >= 0.88f && heightRatio >= 0.32f) -> Proximity.IMMEDIATE
        heightRatio >= 0.24f || bottomEdge >= 0.72f -> Proximity.NEAR
        else -> Proximity.FAR
    }

    private fun formatAlert(hazard: HazardDetection): NavigationAlert {
        val name = hazard.label.replaceFirstChar { it.uppercase() }
        return if (hazard.proximity == Proximity.IMMEDIATE) {
            val suffix = if (hazard.zone == HorizontalZone.CENTER) ", stop" else ", close"
            NavigationAlert(
                spokenMessage = "$name ${hazard.zone.spoken}$suffix",
                isUrgent = true,
            )
        } else {
            NavigationAlert(
                spokenMessage = "$name ${hazard.zone.spoken}",
                isUrgent = false,
            )
        }
    }
}
