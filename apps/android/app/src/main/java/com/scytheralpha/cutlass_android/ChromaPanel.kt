package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.ClipChroma

/** The clip's chroma key at the playhead, when it has one. */
fun EditorModel.chroma(clip: String): ClipChroma? {
    val at = playheadUs
    return reading("chroma:$clip", atPlayhead = true, fallback = null) { it.chroma(clip, at) }
}

fun EditorModel.setChroma(clip: String, chroma: ClipChroma) {
    val at = playheadUs
    edit { it.setChroma(clip, at, chroma) }
}

/** The colours a screen is usually lit in, then a few more. */
private val chromaColors = listOf("#00ff00", "#00b140", "#0047bb", "#0000ff", "#ffffff", "#000000")

private val chromaNames = listOf("Strength", "Shadow", "Feather", "Clean up")

private val chromaTile = 36.dp

/**
 * Chroma key: a colour to key out of the picture, then its strength,
 * shadow, feather and clean up. Rust builds the edit, keying a keyed
 * strength or shadow at the playhead; None takes the key off.
 */
@Composable
fun ChromaPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val chroma = model.chroma(clip)
    val parts = remember { mutableStateListOf(0.5, 0.0, 0.0, 0.0) }
    var picking by remember { mutableStateOf(false) }
    LaunchedEffect(chroma) {
        if (chroma != null) {
            parts[0] = chroma.strength
            parts[1] = chroma.shadow
            parts[2] = chroma.feather
            parts[3] = chroma.cleanUp
        }
    }
    val put = { color: String ->
        model.setChroma(clip, ClipChroma(color, parts[0], parts[1], parts[2], parts[3]))
    }

    PanelFrame(title = "Chroma key", close = done) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                Modifier
                    .horizontalScroll(rememberScrollState())
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                ChromaNoneTile(chosen = chroma == null) { put("") }
                for (color in chromaColors) {
                    ChromaSwatch(color, chosen = chroma?.color.equals(color, ignoreCase = true)) { put(color) }
                }
                OtherColorTile { picking = true }
            }
            for (index in 0 until 4) {
                val on = chroma != null
                Row(
                    Modifier
                        .fillMaxWidth()
                        .alpha(if (on) 1f else 0.4f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    val shown = (parts[index] * 100).roundToInt()
                    Text(chromaNames[index], fontSize = 13.sp, modifier = Modifier.width(68.dp))
                    Slider(
                        value = parts[index].toFloat(),
                        onValueChange = { parts[index] = it.toDouble() },
                        onValueChangeFinished = { model.chroma(clip)?.let { now -> put(now.color) } },
                        enabled = on,
                        colors = SliderDefaults.colors(
                            thumbColor = Palette.accent,
                            activeTrackColor = Palette.accent,
                            inactiveTrackColor = Palette.white(0.3),
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .semantics {
                                contentDescription = chromaNames[index]
                                stateDescription = "$shown percent"
                            },
                    )
                    Text(
                        "$shown",
                        style = TextStyle(fontSize = 13.sp, fontFeatureSettings = "tnum"),
                        textAlign = TextAlign.End,
                        modifier = Modifier.width(32.dp),
                    )
                }
            }
        }
    }
    if (picking) {
        ColorPickerDialog(
            start = chroma?.color?.takeIf { it.isNotEmpty() } ?: "#00ff00",
            dismiss = { picking = false },
            pick = { hex ->
                picking = false
                put(hex)
            },
        )
    }
}

@Composable
private fun ChromaNoneTile(chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .size(chromaTile)
            .chosenRing(chosen)
            .background(Palette.raised, RoundedCornerShape(8.dp))
            .clickable(onClick = tap)
            .semantics {
                contentDescription = "None"
                selected = chosen
            },
        contentAlignment = Alignment.Center,
    ) { HugeIcon("unavailable", size = 18.dp, tint = Palette.muted) }
}

@Composable
private fun ChromaSwatch(color: String, chosen: Boolean, tap: () -> Unit) {
    val shape = RoundedCornerShape(8.dp)
    Box(
        Modifier
            .size(chromaTile)
            .chosenRing(chosen)
            .background(hexColor(color), shape)
            .border(1.dp, Color.White.copy(alpha = 0.15f), shape)
            .clickable(onClick = tap)
            .semantics {
                contentDescription = colorName(color)
                selected = chosen
            },
    )
}

/** A colour wheel's ring, which opens a picker for any other colour. */
@Composable
private fun OtherColorTile(tap: () -> Unit) {
    val hues = Brush.sweepGradient(
        listOf(Color.Red, Color.Yellow, Color.Green, Color.Cyan, Color.Blue, Color.Magenta, Color.Red),
    )
    Box(
        Modifier
            .size(chromaTile)
            .clickable(onClick = tap)
            .semantics { contentDescription = "Other colour" },
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.size(28.dp).border(4.dp, hues, CircleShape))
    }
}

/** Pick any colour by hue, saturation and brightness. */
@Composable
private fun ColorPickerDialog(start: String, dismiss: () -> Unit, pick: (String) -> Unit) {
    val hsv = remember {
        FloatArray(3).also { android.graphics.Color.colorToHSV(hexColor(start).toArgb(), it) }
    }
    var hue by remember { mutableStateOf(hsv[0]) }
    var saturation by remember { mutableStateOf(hsv[1]) }
    var brightness by remember { mutableStateOf(hsv[2]) }
    val color = Color.hsv(hue, saturation, brightness)
    AlertDialog(
        onDismissRequest = dismiss,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.text,
        title = { Text("Other colour") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .height(44.dp)
                        .background(color, RoundedCornerShape(8.dp))
                        .border(1.dp, Color.White.copy(alpha = 0.15f), RoundedCornerShape(8.dp)),
                )
                PickerSlider("Hue", hue / 360f) { hue = it * 360f }
                PickerSlider("Saturation", saturation) { saturation = it }
                PickerSlider("Brightness", brightness) { brightness = it }
            }
        },
        confirmButton = {
            TextButton(onClick = { pick(hexOf(color)) }) { Text("Use", color = Palette.accent) }
        },
        dismissButton = {
            TextButton(onClick = dismiss) { Text("Cancel", color = Palette.text) }
        },
    )
}

@Composable
private fun PickerSlider(label: String, value: Float, set: (Float) -> Unit) {
    Column {
        Text(label, fontSize = 13.sp, color = Palette.muted)
        Slider(
            value = value,
            onValueChange = set,
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Palette.white(0.3),
            ),
            modifier = Modifier.semantics { contentDescription = label },
        )
    }
}

/** An accent ring 3 dp outside the tile when it is chosen. */
private fun Modifier.chosenRing(chosen: Boolean): Modifier = drawWithContent {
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

/** `#rrggbb`. Anything else is black. */
private fun hexColor(hex: String): Color {
    val digits = hex.removePrefix("#")
    val valid = digits.length == 6 && digits.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }
    return Color(0xFF000000L or (if (valid) digits.toLong(16) else 0L))
}

/** `#rrggbb` of a colour. */
private fun hexOf(color: Color): String {
    fun byte(part: Float) = (part.coerceIn(0f, 1f) * 255).roundToInt()
    return String.format(Locale.ROOT, "#%02x%02x%02x", byte(color.red), byte(color.green), byte(color.blue))
}
