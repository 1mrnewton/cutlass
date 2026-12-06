package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.ShapeStyle
import uniffi.cutlass_ffi_bindings.ShapeStyleChange
import uniffi.cutlass_ffi_bindings.ShapeStyleRanges
import uniffi.cutlass_ffi_bindings.shapeStyleRanges
import uniffi.cutlass_ffi_bindings.textColors

/** The pen and shape colors, `#RRGGBB`, as Rust lists them. */
internal val shapeColors: List<String> by lazy { textColors() }

/** How far each shape style and the pen may go, and where each starts. */
internal val shapeRanges: ShapeStyleRanges by lazy { shapeStyleRanges() }

/** How `clip` looks, or null when it is not a shape or pen drawing. */
fun EditorModel.shapeStyle(clip: String): ShapeStyle? = runCatching { editor?.shapeStyle(clip) }.getOrNull()

/**
 * Change how shape `clip` looks. Changes while `live` join one undo step and
 * are saved when the last one, not live, arrives.
 */
fun EditorModel.styleShape(clip: String, change: ShapeStyleChange, live: Boolean) =
    edit(save = !live) { it.styleShape(clip, change, live) }

private enum class ShapePart(val label: String) {
    FILL("Fill"),
    OUTLINE("Outline"),
    CORNERS("Corners"),
    SHADOW("Shadow"),
}

/**
 * How a selected shape or pen drawing looks: its fill, outline, corners and
 * shadow. Rust reads and changes each; colors, ranges and the values a part
 * starts at come from Rust too. It closes once the clip is no shape.
 */
@Composable
fun ShapeStylePanel(model: EditorModel, clip: String, close: () -> Unit) {
    var part by remember(clip) { mutableStateOf(ShapePart.FILL) }
    val style = remember(clip, model.edits) { model.shapeStyle(clip) }
    LaunchedEffect(style) {
        if (style == null) {
            close()
        } else if (style.line && (part == ShapePart.FILL || part == ShapePart.CORNERS)) {
            // A line has no inside to fill and no corners to round.
            part = ShapePart.OUTLINE
        }
    }
    val parts = if (style?.line == true) listOf(ShapePart.OUTLINE, ShapePart.SHADOW) else ShapePart.entries
    val send = { change: ShapeStyleChange, live: Boolean -> model.styleShape(clip, change, live) }

    PanelFrame(title = "Style", close = close) {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                for (item in parts) {
                    val on = part == item
                    Text(
                        item.label,
                        fontSize = 13.sp,
                        fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
                        color = if (on) Color.White else Color.White.copy(alpha = 0.55f),
                        modifier = Modifier
                            .clickable { part = item }
                            .semantics { selected = on },
                    )
                }
            }
            if (style != null) {
                if (part == ShapePart.CORNERS) {
                    Spacer(Modifier.height(44.dp))
                } else {
                    ShapeSwatches(style, part, send)
                }
                Column(
                    Modifier.fillMaxWidth().height(84.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) { ShapeSliders(style, part, send) }
            }
        }
    }
}

/** The part's color now; empty while the part is off. */
private fun chosenColor(style: ShapeStyle, part: ShapePart): String = when (part) {
    ShapePart.FILL -> style.fill
    ShapePart.OUTLINE -> if (style.strokeWidth > 0) style.stroke else ""
    ShapePart.SHADOW -> if (style.shadowOpacity > 0) style.shadow else ""
    ShapePart.CORNERS -> ""
}

@Composable
private fun ShapeSwatches(style: ShapeStyle, part: ShapePart, send: (ShapeStyleChange, Boolean) -> Unit) {
    val chosen = chosenColor(style, part)
    Row(
        Modifier
            .fillMaxWidth()
            .height(44.dp)
            .horizontalScroll(rememberScrollState())
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        // A line keeps its outline: it would vanish without it.
        if (!(style.line && part == ShapePart.OUTLINE)) {
            StyleNoneTile(chosen.isEmpty()) { setShapeColor("", style, part, send) }
        }
        for (color in shapeColors) {
            StyleSwatchTile(color, color.equals(chosen, ignoreCase = true)) {
                setShapeColor(color, style, part, send)
            }
        }
    }
}

/** Color the part, switching it on where it starts; an empty color switches it off. */
private fun setShapeColor(color: String, style: ShapeStyle, part: ShapePart, send: (ShapeStyleChange, Boolean) -> Unit) {
    val ranges = shapeRanges
    when (part) {
        ShapePart.FILL -> send(
            ShapeStyleChange.Fill(color, if (style.fillOpacity > 0) style.fillOpacity else 1.0),
            false,
        )
        ShapePart.OUTLINE -> {
            val width = if (color.isEmpty()) 0.0 else if (style.strokeWidth > 0) style.strokeWidth else ranges.strokeStart
            send(
                ShapeStyleChange.Stroke(
                    color,
                    width,
                    if (style.strokeOpacity > 0) style.strokeOpacity else 1.0,
                    style.strokeStyle,
                ),
                false,
            )
        }
        ShapePart.SHADOW -> {
            val on = style.shadowOpacity > 0
            send(
                ShapeStyleChange.Shadow(
                    color,
                    if (on) style.shadowDistance else ranges.shadowDistanceStart,
                    if (on) style.shadowAngle else ranges.shadowAngleStart,
                    if (color.isEmpty()) 0.0 else if (on) style.shadowOpacity else ranges.shadowOpacityStart,
                ),
                false,
            )
        }
        ShapePart.CORNERS -> Unit
    }
}

@Composable
private fun ShapeSliders(style: ShapeStyle, part: ShapePart, send: (ShapeStyleChange, Boolean) -> Unit) {
    val ranges = shapeRanges
    when (part) {
        ShapePart.FILL -> if (style.fill.isNotEmpty()) {
            StyleRangeSlider("Opacity", style.fillOpacity, 0.0..1.0, ::percentShown) { opacity, live ->
                send(ShapeStyleChange.Fill(style.fill, opacity), live)
            }
        }
        ShapePart.OUTLINE -> if (style.strokeWidth > 0) {
            StyleRangeSlider(
                "Width",
                style.strokeWidth,
                (if (style.line) ranges.penMin else 0.5)..ranges.strokeMax,
                ::wholeShown,
            ) { width, live ->
                send(ShapeStyleChange.Stroke(style.stroke, width, style.strokeOpacity, style.strokeStyle), live)
            }
            LineStyles(style, send)
        }
        ShapePart.CORNERS -> if (style.cornersMax > 0) {
            StyleRangeSlider("Radius", style.corners, 0.0..style.cornersMax, ::wholeShown) { radius, live ->
                send(ShapeStyleChange.Corners(radius), live)
            }
        }
        ShapePart.SHADOW -> if (style.shadowOpacity > 0) {
            StyleRangeSlider("Distance", style.shadowDistance, 0.0..ranges.shadowDistanceMax, ::wholeShown) {
                distance, live ->
                send(ShapeStyleChange.Shadow(style.shadow, distance, style.shadowAngle, style.shadowOpacity), live)
            }
            StyleRangeSlider("Opacity", style.shadowOpacity, 0.05..1.0, ::percentShown) { opacity, live ->
                send(ShapeStyleChange.Shadow(style.shadow, style.shadowDistance, style.shadowAngle, opacity), live)
            }
        }
    }
}

/** Solid, dashed or dotted. */
@Composable
private fun LineStyles(style: ShapeStyle, send: (ShapeStyleChange, Boolean) -> Unit) {
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(
            "Line",
            fontSize = 13.sp,
            color = Color.White.copy(alpha = 0.75f),
            modifier = Modifier.width(72.dp),
        )
        for ((kind, label) in listOf(0 to "Solid", 1 to "Dashed", 2 to "Dotted")) {
            val on = style.strokeStyle == kind
            Text(
                label,
                fontSize = 12.sp,
                color = if (on) Color.Black else Color.White,
                modifier = Modifier
                    .clip(CircleShape)
                    .background(if (on) Color.White else Palette.white(0.2))
                    .clickable {
                        send(ShapeStyleChange.Stroke(style.stroke, style.strokeWidth, style.strokeOpacity, kind), false)
                    }
                    .padding(horizontal = 10.dp, vertical = 5.dp)
                    .semantics { selected = on },
            )
        }
    }
}

private fun percentShown(fraction: Double): String = (fraction * 100).roundToInt().toString()

private fun wholeShown(value: Double): String = value.roundToInt().toString()

/**
 * A labelled slider that reports each move as live and the release as
 * final, so a drag is one undo step. Between drags it follows the shape, so
 * an undo moves it back.
 */
@Composable
internal fun StyleRangeSlider(
    label: String,
    current: Double,
    range: ClosedFloatingPointRange<Double>,
    shown: (Double) -> String,
    change: (Double, Boolean) -> Unit,
) {
    fun clamped(value: Double) = value.coerceIn(range.start, range.endInclusive)
    var value by remember { mutableDoubleStateOf(clamped(current)) }
    var dragging by remember { mutableStateOf(false) }
    LaunchedEffect(current, range) {
        if (!dragging) value = clamped(current)
    }
    Row(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            label,
            fontSize = 13.sp,
            color = Color.White.copy(alpha = 0.75f),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.width(72.dp),
        )
        Slider(
            value = value.toFloat(),
            onValueChange = {
                dragging = true
                value = it.toDouble()
                change(value, true)
            },
            onValueChangeFinished = {
                dragging = false
                change(value, false)
            },
            valueRange = range.start.toFloat()..range.endInclusive.toFloat(),
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Color.White.copy(alpha = 0.2f),
            ),
            modifier = Modifier
                .weight(1f)
                .height(36.dp)
                .semantics {
                    contentDescription = label
                    stateDescription = shown(value)
                },
        )
        Text(
            shown(value),
            fontSize = 12.sp,
            color = Color.White.copy(alpha = 0.6f),
            textAlign = TextAlign.End,
            maxLines = 1,
            style = TextStyle(fontFeatureSettings = "tnum"),
            modifier = Modifier.width(36.dp),
        )
    }
}

/** A tile that takes a color off. */
@Composable
internal fun StyleNoneTile(chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .size(36.dp)
            .styleChosenRing(chosen)
            .clip(RoundedCornerShape(8.dp))
            .background(Palette.raised)
            .selectable(selected = chosen, onClick = tap)
            .semantics { contentDescription = "None" },
        contentAlignment = Alignment.Center,
    ) { HugeIcon("unavailable", size = 22.dp, tint = Palette.muted) }
}

/** A tile of one color, ringed when chosen. */
@Composable
internal fun StyleSwatchTile(color: String, chosen: Boolean, tap: () -> Unit) {
    val shape = RoundedCornerShape(8.dp)
    Box(
        Modifier
            .size(36.dp)
            .styleChosenRing(chosen)
            .clip(shape)
            .background(shapeColor(color))
            .border(1.dp, Color.White.copy(alpha = 0.15f), shape)
            .selectable(selected = chosen, onClick = tap)
            .semantics { contentDescription = color },
    )
}

/** The accent ring 3 outside a chosen tile. */
private fun Modifier.styleChosenRing(chosen: Boolean): Modifier = drawWithContent {
    drawContent()
    if (chosen) {
        val out = 3.dp.toPx()
        drawRoundRect(
            color = Palette.accent,
            topLeft = Offset(-out, -out),
            size = Size(size.width + 2 * out, size.height + 2 * out),
            cornerRadius = CornerRadius(8.dp.toPx()),
            style = Stroke(width = 2.dp.toPx()),
        )
    }
}

/** `#RRGGBB`. Anything else is black. */
internal fun shapeColor(hex: String): Color {
    val digits = hex.removePrefix("#")
    val value = if (digits.length == 6) digits.toIntOrNull(16) ?: 0 else 0
    return Color(red = (value shr 16) and 0xFF, green = (value shr 8) and 0xFF, blue = value and 0xFF)
}
