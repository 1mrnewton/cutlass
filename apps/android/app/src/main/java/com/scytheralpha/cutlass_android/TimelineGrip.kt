package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * The preview's height the timeline grip set, kept across projects while the
 * app runs (as iOS keeps it in a static); null is the usual size.
 */
private var keptPreviewHeight: Dp? = null

/** The least either the preview or the timeline is given by the grip. */
private val previewMin = 120.dp
private val timelineMin = 120.dp

/** What the grip needs: the height it set, and how tall each side is now. */
internal class PreviewSizer {
    /** The preview's height from the grip, or null for the usual size. */
    var height by mutableStateOf(keptPreviewHeight)

    /** The height being dragged from, while the grip is held. */
    var from by mutableStateOf<Dp?>(null)
    var previewShown = 0.dp
    var timelineShown = 0.dp

    /**
     * Give the preview `to`, kept so neither it nor the timeline gets
     * smaller than its least; the rest goes to the timeline.
     */
    fun resize(to: Dp) {
        val most = maxOf(previewMin, previewShown + timelineShown - timelineMin)
        height = minOf(maxOf(to, previewMin), most)
    }

    fun keep() {
        keptPreviewHeight = height
    }

    fun reset() {
        height = null
        keptPreviewHeight = null
    }
}

@Composable
internal fun rememberPreviewSizer(): PreviewSizer = remember { PreviewSizer() }

/** Measures the side it is put on, for the grip's limits. */
@Composable
internal fun Modifier.measuredFor(sizer: PreviewSizer, preview: Boolean): Modifier {
    val density = LocalDensity.current
    return onSizeChanged {
        val height = with(density) { it.height.toDp() }
        if (preview) sizer.previewShown = height else sizer.timelineShown = height
    }
}

/**
 * The grip over the timeline: drag it up for a taller timeline, down for a
 * larger preview; a double tap puts the usual size back.
 */
@Composable
internal fun TimelineGrip(sizer: PreviewSizer) {
    val density = LocalDensity.current
    Box(
        Modifier
            .fillMaxWidth()
            .heightIn(min = 14.dp)
            .background(Palette.strip)
            .pointerInput(sizer) {
                var moved = 0f
                detectVerticalDragGestures(
                    onDragStart = {
                        moved = 0f
                        sizer.from = sizer.height ?: sizer.previewShown
                    },
                    onDragEnd = {
                        sizer.from = null
                        sizer.keep()
                    },
                    onDragCancel = {
                        sizer.from = null
                        sizer.keep()
                    },
                ) { change, amount ->
                    change.consume()
                    moved += amount
                    val from = sizer.from ?: return@detectVerticalDragGestures
                    sizer.resize(from + with(density) { moved.toDp() })
                }
            }
            .pointerInput(sizer) {
                detectTapGestures(onDoubleTap = { sizer.reset() })
            }
            .semantics {
                contentDescription = "Timeline height"
                // iOS's hint, and its adjustable steps of 48 points.
                onClick(label = "Double tap for the usual size") {
                    sizer.reset()
                    true
                }
                customActions = listOf(
                    CustomAccessibilityAction("Taller timeline") {
                        sizer.resize(sizer.previewShown - 48.dp)
                        sizer.keep()
                        true
                    },
                    CustomAccessibilityAction("Larger preview") {
                        sizer.resize(sizer.previewShown + 48.dp)
                        sizer.keep()
                        true
                    },
                )
            },
        contentAlignment = Alignment.Center,
    ) {
        Box(
            Modifier
                .size(width = 36.dp, height = 4.dp)
                .clip(CircleShape)
                .background(Palette.white(if (sizer.from == null) 0.32 else 0.6)),
        )
    }
}
