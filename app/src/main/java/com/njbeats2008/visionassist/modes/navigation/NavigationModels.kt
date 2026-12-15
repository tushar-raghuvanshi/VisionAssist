package com.njbeats2008.visionassist.modes.navigation

import android.graphics.RectF

enum class HorizontalZone(val spoken: String) {
    LEFT("on your left"),
    CENTER("directly ahead"),
    RIGHT("on your right"),
}

enum class Proximity(val priority: Int) {
    FAR(1),
    NEAR(2),
    IMMEDIATE(3),
}

data class HazardDetection(
    val label: String,
    val confidence: Float,
    val box: RectF, // Normalized [0f..1f] coordinates in original upright frame
    val zone: HorizontalZone,
    val proximity: Proximity,
)

data class NavigationAlert(
    val spokenMessage: String,
    val isUrgent: Boolean, // true -> TextToSpeech.QUEUE_FLUSH
)
