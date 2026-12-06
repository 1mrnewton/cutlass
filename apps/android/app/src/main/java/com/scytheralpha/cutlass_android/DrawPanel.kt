package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.WeakHashMap
import uniffi.cutlass_ffi_bindings.CanvasPoint

/** The pen's color, `#RRGGBB`, and weight in canvas pixels, kept while the project is open. */
class Pen {
    var color by mutableStateOf("#FFFFFF")
    var width by mutableStateOf(shapeRanges.penStart)
}

private val pens = WeakHashMap<EditorModel, Pen>()

/** This project's pen. */
val EditorModel.pen: Pen get() = pens.getOrPut(this) { Pen() }

/** Put a finger's stroke, in canvas pixels, at the playhead, in the pen's color and weight. One undo step. */
fun EditorModel.drawStroke(points: List<Offset>) {
    val at = playheadUs
    val trace = points.map { CanvasPoint(it.x.toDouble(), it.y.toDouble()) }
    val color = pen.color
    val width = pen.width
    edit { it.drawStroke(trace, at, color, width) }
}

/**
 * Draw: each finger stroke on the preview becomes a smooth line at the
 * playhead, one undo step each, in the pen's color and weight chosen here.
 */
@Composable
fun DrawPanel(model: EditorModel, close: () -> Unit) {
    val pen = model.pen
    PanelFrame(title = "Draw", close = close) {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                for (color in shapeColors) {
                    StyleSwatchTile(color, color.equals(pen.color, ignoreCase = true)) { pen.color = color }
                }
            }
            Row(
                Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    "Width",
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.75f),
                    modifier = Modifier.width(72.dp),
                )
                Slider(
                    value = pen.width.toFloat(),
                    onValueChange = { pen.width = it.toDouble() },
                    valueRange = shapeRanges.penMin.toFloat()..shapeRanges.penMax.toFloat(),
                    colors = SliderDefaults.colors(
                        thumbColor = Palette.accent,
                        activeTrackColor = Palette.accent,
                        inactiveTrackColor = Color.White.copy(alpha = 0.2f),
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .semantics { contentDescription = "Pen width" },
                )
                Box(Modifier.width(36.dp), contentAlignment = Alignment.Center) {
                    val dot = minOf(pen.width, 28.0).dp
                    Box(Modifier.size(dot).background(shapeColor(pen.color), CircleShape))
                }
            }
            Text(
                "Draw on the picture with one finger. Each stroke is its own layer.",
                fontSize = 13.sp,
                color = Color.White.copy(alpha = 0.6f),
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

/** The stroke a finger draws on the preview, sent in canvas pixels when the finger lifts. */
@Composable
fun DrawOverlay(model: EditorModel) {
    var stroke by remember { mutableStateOf(emptyList<Offset>()) }
    val pen = model.pen
    BoxWithConstraints(
        Modifier
            .fillMaxSize()
            .semantics { contentDescription = "Drawing area" },
    ) {
        val canvas = model.canvasSize ?: (16.0 to 9.0)
        val rect = fitted(canvas, constraints.maxWidth.toFloat(), constraints.maxHeight.toFloat())
        val scale = (rect.width / canvas.first).toFloat()
        val fit = rememberUpdatedState(rect to scale)
        Box(
            Modifier
                .fillMaxSize()
                .pointerInput(model) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()
                        var points = listOf(down.position)
                        stroke = points
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) break
                            if (change.position != change.previousPosition) {
                                points = points + change.position
                                stroke = points
                            }
                            change.consume()
                        }
                        stroke = emptyList()
                        val (area, by) = fit.value
                        val trace = points.map { Offset((it.x - area.left) / by, (it.y - area.top) / by) }
                        if (trace.size > 1) model.drawStroke(trace)
                    }
                },
        ) {
            val trail = stroke
            val ink = shapeColor(pen.color)
            val weight = maxOf(pen.width * scale, 1.0).toFloat()
            Canvas(Modifier.fillMaxSize()) {
                if (trail.isEmpty()) return@Canvas
                val path = Path().apply {
                    moveTo(trail[0].x, trail[0].y)
                    for (point in trail.drop(1)) lineTo(point.x, point.y)
                }
                val line = Stroke(width = weight, cap = StrokeCap.Round, join = StrokeJoin.Round)
                // A soft dark edge, so a light line shows on a light picture.
                translate(0f, 1.dp.toPx() / 2) {
                    drawPath(path, Color.Black.copy(alpha = 0.4f), style = line)
                }
                drawPath(path, ink, style = line)
            }
        }
    }
}
