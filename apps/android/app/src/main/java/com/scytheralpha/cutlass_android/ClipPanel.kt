package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.blendModes
import uniffi.cutlass_ffi_bindings.volumeAt
import uniffi.cutlass_ffi_bindings.volumePosition

/**
 * A tool panel over the tool bar: a title, the control, and a check that
 * closes it. A value is sent once the finger lifts, so one drag is one
 * undo step. Where the screen has less room than the control needs, a small
 * phone or one held sideways, it scrolls under the title.
 */
@Composable
internal fun PanelFrame(title: String, close: () -> Unit, content: @Composable ColumnScope.() -> Unit) {
    CompositionLocalProvider(LocalContentColor provides Color.White) {
        Column(
            Modifier
                .fillMaxWidth()
                .background(Palette.tools)
                .padding(start = 16.dp, end = 16.dp, top = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                Box(
                    Modifier
                        .align(Alignment.CenterEnd)
                        .size(width = 40.dp, height = 32.dp)
                        .clickable(onClick = close)
                        .semantics { contentDescription = "Done" },
                    contentAlignment = Alignment.Center,
                ) { HugeIcon("done", size = 20.dp) }
            }
            Column(
                Modifier
                    .weight(1f, fill = false)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 16.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(14.dp),
                content = content,
            )
        }
    }
}

/** Clip gain from silence to 1000%, unity in the middle of the slider. */
@Composable
fun VolumePanel(model: EditorModel, clip: Clip, done: () -> Unit) {
    var position by remember { mutableDoubleStateOf(volumePosition(clip.volume)) }
    LaunchedEffect(clip.volume) { position = volumePosition(clip.volume) }
    val percent = "${(volumeAt(position) * 100).roundToLong()}%"

    PanelFrame(title = "Volume", close = done) {
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text("0", style = clipPanelDigits(12), color = Color.White.copy(alpha = 0.5f))
            Slider(
                value = position.toFloat(),
                onValueChange = { position = it.toDouble() },
                onValueChangeFinished = { model.setVolume(clip.id, volumeAt(position)) },
                valueRange = 0f..1f,
                colors = SliderDefaults.colors(
                    thumbColor = Palette.accent,
                    activeTrackColor = Palette.accent,
                    inactiveTrackColor = Palette.white(0.3),
                ),
                modifier = Modifier
                    .weight(1f)
                    .semantics {
                        contentDescription = "Volume"
                        stateDescription = percent
                    },
            )
            Text("1000", style = clipPanelDigits(12), color = Color.White.copy(alpha = 0.5f))
        }
        Text(percent, style = clipPanelDigits(13), color = Color.White.copy(alpha = 0.75f))
    }
}

/** A size in points with figures of one width, as `monospacedDigit()` gives. */
private fun clipPanelDigits(size: Int, weight: FontWeight? = null) =
    TextStyle(fontSize = size.sp, fontWeight = weight, fontFeatureSettings = "tnum")

@Composable
private fun accentSlider() = SliderDefaults.colors(
    thumbColor = Palette.accent,
    activeTrackColor = Palette.accent,
    inactiveTrackColor = Palette.white(0.3),
)

/**
 * Fade the clip in and out. Each slider is sent when the finger lifts;
 * each fade reaches half the clip, and no more than ten seconds.
 */
@Composable
fun FadePanel(model: EditorModel, clip: Clip, done: () -> Unit) {
    val longest = minOf(clip.durationUs / 2_000_000.0, 10.0)
    val stored = model.fade(clip.id)
    var fadeIn by remember { mutableDoubleStateOf(stored.inUs / 1_000_000.0) }
    var fadeOut by remember { mutableDoubleStateOf(stored.outUs / 1_000_000.0) }
    LaunchedEffect(stored) {
        fadeIn = stored.inUs / 1_000_000.0
        fadeOut = stored.outUs / 1_000_000.0
    }
    val commit = {
        model.setFade(clip.id, Math.round(fadeIn * 1_000_000), Math.round(fadeOut * 1_000_000))
    }

    PanelFrame(title = "Fade", close = done) {
        for ((label, value, set) in listOf(
            Triple("Fade in", fadeIn) { v: Double -> fadeIn = v },
            Triple("Fade out", fadeOut) { v: Double -> fadeOut = v },
        )) {
            Row(
                Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    label,
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.7f),
                    modifier = Modifier.width(64.dp),
                )
                Slider(
                    value = value.toFloat(),
                    onValueChange = { set(it.toDouble()) },
                    onValueChangeFinished = commit,
                    valueRange = 0f..maxOf(longest, 0.1).toFloat(),
                    colors = accentSlider(),
                    modifier = Modifier
                        .weight(1f)
                        .semantics {
                            contentDescription = label
                            stateDescription = String.format(Locale.ROOT, "%.1f seconds", value)
                        },
                )
                Text(
                    String.format(Locale.ROOT, "%.1fs", value),
                    style = clipPanelDigits(13),
                    textAlign = TextAlign.End,
                    modifier = Modifier.width(40.dp),
                )
            }
        }
    }
}

/** The blend modes' names, in Rust's order; they never change. */
private val blendModeNames: List<String> by lazy { blendModes() }

/**
 * How solid the selected picture is, sent when the finger lifts. A clip
 * that blends shows the Blend switch and its modes above.
 */
@Composable
fun OpacityPanel(model: EditorModel, clip: Clip, done: () -> Unit) {
    val stored = model.opacity(clip.id)
    val blend = model.blend(clip.id)
    var opacity by remember { mutableDoubleStateOf(stored) }
    LaunchedEffect(stored) { opacity = stored }
    val percent = "${(opacity * 100).roundToInt()}%"

    PanelFrame(title = "Opacity", close = done) {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (blend != null) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("Blend", fontSize = 13.sp, modifier = Modifier.weight(1f))
                    Switch(
                        checked = blend.on,
                        onCheckedChange = { model.setBlendOn(clip.id, it) },
                        colors = switchColors(),
                        modifier = Modifier.semantics { contentDescription = "Blend" },
                    )
                }
                Row(
                    Modifier
                        .horizontalScroll(rememberScrollState())
                        .padding(horizontal = 2.dp)
                        .alpha(if (blend.on) 1f else 0.4f),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    blendModeNames.forEachIndexed { index, name ->
                        val chosen = blend.mode.toInt() == index
                        Text(
                            name,
                            fontSize = 13.sp,
                            fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
                            color = Color.White,
                            modifier = Modifier
                                .background(
                                    if (chosen) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18),
                                    CircleShape,
                                )
                                .border(1.dp, if (chosen) Palette.accent else Color.Transparent, CircleShape)
                                .clickable(enabled = blend.on) { if (!chosen) model.setBlend(clip.id, index) }
                                .semantics { selected = chosen }
                                .padding(horizontal = 12.dp, vertical = 7.dp),
                        )
                    }
                }
            }
            val on = blend?.on != false
            Row(
                Modifier
                    .fillMaxWidth()
                    .alpha(if (on) 1f else 0.4f),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Slider(
                    value = opacity.toFloat(),
                    onValueChange = { opacity = it.toDouble() },
                    onValueChangeFinished = { model.setOpacity(clip.id, opacity) },
                    valueRange = 0f..1f,
                    enabled = on,
                    colors = accentSlider(),
                    modifier = Modifier
                        .weight(1f)
                        .semantics {
                            contentDescription = "Opacity"
                            stateDescription = percent
                        },
                )
                Text(
                    percent,
                    style = clipPanelDigits(13),
                    textAlign = TextAlign.End,
                    modifier = Modifier.width(44.dp),
                )
            }
        }
    }
}
