package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChange
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlinx.coroutines.withTimeoutOrNull
import uniffi.cutlass_ffi_bindings.ClipGrade
import uniffi.cutlass_ffi_bindings.GradePoint
import uniffi.cutlass_ffi_bindings.GradeWheel
import uniffi.cutlass_ffi_bindings.HslColor
import uniffi.cutlass_ffi_bindings.curveShape
import uniffi.cutlass_ffi_bindings.gradeAddPoint
import uniffi.cutlass_ffi_bindings.gradeCurvePoints
import uniffi.cutlass_ffi_bindings.gradeMovePoint
import uniffi.cutlass_ffi_bindings.gradeRemovePoint
import uniffi.cutlass_ffi_bindings.hslColorNames

/** The selected picture's HSL, curves and wheels at the playhead. */
fun EditorModel.grade(clip: String): ClipGrade? {
    val at = playheadUs
    return reading("grade:$clip", atPlayhead = true, fallback = null) { it.grade(clip, at) }
}

fun EditorModel.setHsl(clip: String, color: Int, value: HslColor) {
    pause()
    val at = playheadUs
    edit { it.setHsl(clip, at, color.toUByte(), value) }
}

fun EditorModel.setCurve(clip: String, channel: Int, points: List<GradePoint>) {
    pause()
    edit { it.setCurve(clip, channel.toUByte(), points) }
}

fun EditorModel.setWheel(clip: String, wheel: Int, value: GradeWheel) {
    pause()
    val at = playheadUs
    edit { it.setWheel(clip, at, wheel.toUByte(), value) }
}

@Composable
private fun rememberGrade(model: EditorModel, clip: String): ClipGrade? =
    model.grade(clip)

private fun hex(value: Long): Color = Color(0xFF000000 or value)

private val hslNames: List<String> by lazy { hslColorNames() }
private val hslSwatches = listOf(
    hex(0xE5484D), hex(0xF7863B), hex(0xF5D90A), hex(0x46A758),
    hex(0x05A2C2), hex(0x3E63DD), hex(0x8E4EC6), hex(0xD6409F),
)

/**
 * HSL: a dot for each colour, then its hue, saturation and lightness.
 * Each release is one undo step.
 */
@Composable
fun GradeHslPage(model: EditorModel, clip: String) {
    var color by remember(clip) { mutableIntStateOf(0) }
    // The three values while a finger is on a slider.
    var moving by remember(clip) { mutableStateOf<HslColor?>(null) }
    val stored = rememberGrade(model, clip)?.hsl?.getOrNull(color) ?: HslColor(0.0, 0.0, 0.0)
    val now = moving ?: stored
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(Modifier.fillMaxWidth()) {
            hslSwatches.forEachIndexed { index, swatch ->
                Box(
                    Modifier
                        .weight(1f)
                        .heightIn(min = 32.dp)
                        .clickable(role = Role.Button) {
                            color = index
                            moving = null
                        }
                        .semantics {
                            contentDescription = hslNames.getOrNull(index).orEmpty()
                            selected = color == index
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Box(
                        Modifier
                            .size(24.dp)
                            .background(swatch, CircleShape)
                            .border(if (color == index) 2.dp else 0.dp, Color.White, CircleShape),
                    )
                }
            }
        }
        val commit = { moving?.let { model.setHsl(clip, color, it) }; moving = null }
        GradeRow("Hue", now.hue, { moving = now.copy(hue = it) }, commit)
        GradeRow("Saturation", now.saturation, { moving = now.copy(saturation = it) }, commit)
        GradeRow("Lightness", now.lightness, { moving = now.copy(lightness = it) }, commit)
    }
}

/** A label, a slider from -1 to 1, and the value in hundredths. */
@Composable
private fun GradeRow(label: String, value: Double, change: (Double) -> Unit, finished: () -> Unit) {
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(label, fontSize = 13.sp, modifier = Modifier.width(74.dp))
        GradeSlider(value, change, finished, label, Modifier.weight(1f))
        Text(
            (value * 100).roundToInt().toString(),
            fontSize = 13.sp,
            style = TextStyle(fontFeatureSettings = "tnum"),
            textAlign = TextAlign.End,
            modifier = Modifier.width(36.dp),
        )
    }
}

@Composable
private fun GradeSlider(
    value: Double,
    change: (Double) -> Unit,
    finished: () -> Unit,
    label: String,
    modifier: Modifier,
) {
    Slider(
        value = value.toFloat(),
        onValueChange = { change(it.toDouble()) },
        onValueChangeFinished = finished,
        valueRange = -1f..1f,
        colors = SliderDefaults.colors(
            thumbColor = Palette.accent,
            activeTrackColor = Palette.accent,
            inactiveTrackColor = Palette.white(0.3),
        ),
        modifier = modifier.semantics { contentDescription = label },
    )
}

private val curveChannels = listOf("RGB", "Red", "Green", "Blue")
private val curveTints = listOf(Color.White, hex(0xF05555), hex(0x55D06E), hex(0x5A8CF0))

/** The points and the one in hand while a finger is down. */
private data class CurveDrag(val points: List<GradePoint>, val index: Int)

/**
 * Curves: RGB, red, green and blue. A touch on the curve's box picks up
 * the point under it or adds one there, and dragging moves it between its
 * neighbours; a long press on a point takes it off. Each release is one
 * undo step; Reset makes the curve straight.
 */
@Composable
fun GradeCurvesPage(model: EditorModel, clip: String) {
    var channel by remember(clip) { mutableIntStateOf(0) }
    var drag by remember(clip) { mutableStateOf<CurveDrag?>(null) }
    val curve = rememberGrade(model, clip)?.curves?.getOrNull(channel)
    val stored = remember(curve) { gradeCurvePoints(curve?.points.orEmpty()) }
    val points = drag?.points ?: stored
    val shape = drag?.let { curveShape(it.points) } ?: curve?.shape ?: remember { curveShape(emptyList()) }
    val tint = curveTints[channel]
    val latestPoints by rememberUpdatedState(points)
    val latestChannel by rememberUpdatedState(channel)

    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            curveChannels.forEachIndexed { index, name ->
                val on = channel == index
                Text(
                    name,
                    fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
                    color = if (on) curveTints[index] else Color.White.copy(alpha = 0.5f),
                    modifier = Modifier
                        .clickable(role = Role.Tab) { channel = index }
                        .semantics { selected = on },
                )
            }
            Spacer(Modifier.weight(1f))
            val canReset = curve?.points.orEmpty().isNotEmpty()
            Text(
                "Reset",
                fontSize = 13.sp,
                color = if (canReset) Palette.accent else Color.White.copy(alpha = 0.3f),
                modifier = Modifier.clickable(role = Role.Button, enabled = canReset) { model.setCurve(clip, channel, emptyList()) },
            )
        }
        Canvas(
            Modifier
                .fillMaxWidth()
                .height(150.dp)
                .semantics { contentDescription = "${curveChannels[channel]} curve" }
                .pointerInput(clip) {
                    val slop = viewConfiguration.touchSlop
                    awaitEachGesture {
                        val down = awaitFirstDown()
                        val wide = size.width.toFloat()
                        val tall = size.height.toFloat()
                        fun unit(at: Offset) =
                            (at.x / wide).toDouble().coerceIn(0.0, 1.0) to (1 - at.y / tall).toDouble().coerceIn(0.0, 1.0)
                        val start = latestPoints
                        val near = nearestPoint(start, down.position, wide, tall, 22.dp.toPx())
                        var held: CurveDrag? = if (near != null) {
                            CurveDrag(start, near)
                        } else {
                            val (x, y) = unit(down.position)
                            gradeAddPoint(start, x, y)?.let { CurveDrag(it.points, it.index.toInt()) }
                        }
                        drag = held
                        var moved = false
                        // A finger that rests half a second on a point takes it off.
                        val lifted = withTimeoutOrNull(500) {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: return@withTimeoutOrNull true
                                if (!change.pressed) return@withTimeoutOrNull true
                                if ((change.position - down.position).getDistance() > slop) moved = true
                                if (moved) {
                                    val current = held
                                    if (current != null) {
                                        val (x, y) = unit(change.position)
                                        held = current.copy(points = gradeMovePoint(current.points, current.index.toUInt(), x, y))
                                        drag = held
                                    }
                                    change.consume()
                                }
                            }
                            @Suppress("UNREACHABLE_CODE")
                            false
                        }
                        if (lifted == null && !moved) {
                            val current = held
                            drag = null
                            if (current != null) {
                                val fewer = gradeRemovePoint(current.points, current.index.toUInt())
                                if (fewer.size < current.points.size) model.setCurve(clip, latestChannel, fewer)
                            }
                            // Let the finger go without doing more.
                            while (awaitPointerEvent().changes.any { it.pressed }) Unit
                            return@awaitEachGesture
                        }
                        if (lifted == null) {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!change.pressed) break
                                val current = held
                                if (current != null) {
                                    val (x, y) = unit(change.position)
                                    held = current.copy(points = gradeMovePoint(current.points, current.index.toUInt(), x, y))
                                    drag = held
                                }
                                change.consume()
                            }
                        }
                        held?.let { model.setCurve(clip, latestChannel, it.points) }
                        drag = null
                    }
                },
        ) {
            val wide = size.width
            val tall = size.height
            drawRoundRect(Palette.white(0.15), cornerRadius = CornerRadius(6.dp.toPx()))
            val grid = Color.White.copy(alpha = 0.08f)
            for (step in 1 until 4) {
                val x = wide * step / 4
                val y = tall * step / 4
                drawLine(grid, Offset(x, 0f), Offset(x, tall), 1.dp.toPx())
                drawLine(grid, Offset(0f, y), Offset(wide, y), 1.dp.toPx())
            }
            if (shape.isNotEmpty()) {
                val line = Path()
                shape.forEachIndexed { step, height ->
                    val x = wide * step / maxOf(shape.size - 1, 1)
                    val y = ((1 - height) * tall).toFloat()
                    if (step == 0) line.moveTo(x, y) else line.lineTo(x, y)
                }
                drawPath(line, tint, style = Stroke(width = 2.dp.toPx()))
            }
            val radius = 7.dp.toPx()
            points.forEachIndexed { index, point ->
                val center = Offset((point.x * wide).toFloat(), ((1 - point.y) * tall).toFloat())
                drawCircle(if (drag?.index == index) tint else Palette.white(0.15), radius, center)
                drawCircle(tint, radius - 1.dp.toPx(), center, style = Stroke(width = 2.dp.toPx()))
            }
        }
    }
}

private fun nearestPoint(points: List<GradePoint>, touch: Offset, wide: Float, tall: Float, reach: Float): Int? {
    var best: Int? = null
    var bestDistance = Float.MAX_VALUE
    points.forEachIndexed { index, point ->
        val dx = (point.x * wide).toFloat() - touch.x
        val dy = ((1 - point.y) * tall).toFloat() - touch.y
        val distance = sqrt(dx * dx + dy * dy)
        if (distance < reach && distance < bestDistance) {
            best = index
            bestDistance = distance
        }
    }
    return best
}

private val wheelNames = listOf("Lift", "Gamma", "Gain")
private val wheelHues = listOf(
    Color.Red, Color.Yellow, Color.Green, Color.Cyan, Color.Blue, Color(0xFFAF52DE), Color.Red,
)

/**
 * Wheels: lift, gamma and gain, each a puck dragged in its circle and a
 * ring slider for its brightness. Each release is one undo step; a double
 * tap puts the puck back in the middle.
 */
@Composable
fun GradeWheelsPage(model: EditorModel, clip: String) {
    val moving = remember(clip) { mutableStateMapOf<Int, GradeWheel>() }
    val wheels = rememberGrade(model, clip)?.wheels.orEmpty()
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        for (index in 0 until 3) {
            val stored = wheels.getOrNull(index) ?: GradeWheel(0.0, 0.0, 0.0)
            GradeWheelView(model, clip, index, stored, moving, Modifier.weight(1f))
        }
    }
}

@Composable
private fun GradeWheelView(
    model: EditorModel,
    clip: String,
    index: Int,
    stored: GradeWheel,
    moving: MutableMap<Int, GradeWheel>,
    modifier: Modifier,
) {
    val value = moving[index] ?: stored
    val latestStored by rememberUpdatedState(stored)
    Column(
        modifier.semantics { contentDescription = wheelNames[index] },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(wheelNames[index], fontSize = 12.sp)
        Canvas(
            Modifier
                .fillMaxWidth()
                .aspectRatio(1f)
                .pointerInput(clip, index) {
                    var lastTap = 0L
                    val slop = viewConfiguration.touchSlop
                    awaitEachGesture {
                        val down = awaitFirstDown()
                        val radius = minOf(size.width, size.height) / 2f
                        val middle = Offset(size.width / 2f, size.height / 2f)
                        fun place(at: Offset) {
                            var x = ((at.x - middle.x) / radius).toDouble()
                            var y = ((middle.y - at.y) / radius).toDouble()
                            val length = sqrt(x * x + y * y)
                            if (length > 1) {
                                x /= length
                                y /= length
                            }
                            moving[index] = GradeWheel(x, y, (moving[index] ?: latestStored).luma)
                        }
                        val second = down.uptimeMillis - lastTap < viewConfiguration.doubleTapTimeoutMillis
                        if (!second) place(down.position)
                        var moved = false
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) break
                            if ((change.position - down.position).getDistance() > slop) moved = true
                            if (change.positionChange() != Offset.Zero) {
                                place(change.position)
                                change.consume()
                            }
                        }
                        if (second && !moved) {
                            lastTap = 0L
                            moving.remove(index)
                            model.setWheel(clip, index, GradeWheel(0.0, 0.0, latestStored.luma))
                        } else {
                            lastTap = if (moved) 0L else down.uptimeMillis
                            moving.remove(index)?.let { model.setWheel(clip, index, it) }
                        }
                    }
                },
        ) {
            val radius = minOf(size.width, size.height) / 2f
            drawCircle(Brush.sweepGradient(wheelHues), radius, alpha = 0.55f)
            drawCircle(
                Brush.radialGradient(listOf(Palette.white(0.5), Palette.white(0.5).copy(alpha = 0f)), center, radius),
                radius,
            )
            val puck = Offset(center.x + (value.x * radius).toFloat(), center.y - (value.y * radius).toFloat())
            drawCircle(Color.Black.copy(alpha = 0.3f), 7.dp.toPx(), puck)
            drawCircle(Color.White, 6.dp.toPx(), puck)
        }
        GradeSlider(
            value = value.luma,
            change = { moving[index] = GradeWheel(value.x, value.y, it) },
            finished = { moving.remove(index)?.let { model.setWheel(clip, index, it) } },
            label = "${wheelNames[index]} brightness",
            modifier = Modifier.fillMaxWidth(),
        )
    }
}
