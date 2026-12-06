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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.CopyLevels
import uniffi.cutlass_ffi_bindings.CopyTool
import uniffi.cutlass_ffi_bindings.reframeRatios
import uniffi.cutlass_ffi_bindings.relightPresets

/** One choice of a row, picked or not, as Stabilize draws them. */
@Composable
private fun AIChoice(name: String, chosen: Boolean, modifier: Modifier, pick: () -> Unit) {
    val shape = RoundedCornerShape(8.dp)
    Box(
        modifier
            .heightIn(min = 36.dp)
            .background(if (chosen) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), shape)
            .border(1.dp, if (chosen) Palette.accent else Color.Transparent, shape)
            .clickable { if (!chosen) pick() }
            .semantics {
                role = Role.Button
                selected = chosen
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            name,
            fontSize = 13.sp,
            fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
            maxLines = 1,
            overflow = TextOverflow.Visible,
            softWrap = false,
            modifier = Modifier.padding(horizontal = 8.dp),
        )
    }
}

/** A row of choices sharing the width, one picked. */
@Composable
private fun <T> AIChoices(choices: List<Pair<T, String>>, chosen: T?, pick: (T) -> Unit) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for ((value, name) in choices) {
            AIChoice(name, chosen == value, Modifier.weight(1f)) { pick(value) }
        }
    }
}

/** A job under way on this clip, in a panel: its step, share and Stop. */
@Composable
private fun AIProgressRow(model: EditorModel, work: AIWork) {
    Column(
        Modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val share = work.fraction
        Text(
            work.stage + (share?.let { " ${(it * 100).roundToInt()}%" } ?: "…"),
            style = TextStyle(fontSize = 13.sp, fontFeatureSettings = "tnum"),
        )
        if (share != null) {
            LinearProgressIndicator(
                progress = { share.toFloat() },
                color = Palette.accent,
                trackColor = Palette.white(0.3),
                strokeCap = StrokeCap.Round,
                gapSize = 0.dp,
                drawStopIndicator = {},
                modifier = Modifier.fillMaxWidth(),
            )
        } else {
            LinearProgressIndicator(
                color = Palette.accent,
                trackColor = Palette.white(0.3),
                strokeCap = StrokeCap.Round,
                gapSize = 0.dp,
                modifier = Modifier.fillMaxWidth(),
            )
        }
        Text(
            "Stop",
            fontSize = 13.sp,
            fontWeight = FontWeight.SemiBold,
            color = Color(0xFFFF453A),
            modifier = Modifier
                .clickable { model.stopAI() }
                .semantics { role = Role.Button }
                .padding(horizontal = 12.dp, vertical = 4.dp),
        )
    }
}

/** Said in a panel when the selected clip cannot take the tool. */
@Composable
private fun OnlyVideo(what: String) {
    Text(
        "Only a video clip can be $what",
        fontSize = 13.sp,
        color = Color.White.copy(alpha = 0.6f),
        modifier = Modifier.fillMaxWidth(),
        textAlign = TextAlign.Center,
    )
}

@Composable
private fun RowName(name: String) {
    Text(name, fontSize = 12.sp, color = Color.White.copy(alpha = 0.7f))
}

/** The job this panel shows: one on its clip, or a download. */
private fun EditorModel.aiFor(clip: String): AIWork? = ai?.takeIf { it.clip == clip || it.tool == AI_DOWNLOAD }

private val enhanceRows = listOf(
    Triple(CopyTool.ENHANCE, "Enhance quality", listOf(0L to "Off", 1L to "HD", 2L to "UHD")),
    Triple(CopyTool.DENOISE, "Reduce image noise", listOf(0L to "Off", 1L to "Weak", 2L to "Strong")),
    Triple(CopyTool.DEFLICKER, "Remove flicker", listOf(0L to "Off", 1L to "On")),
    Triple(CopyTool.INTERPOLATE, "Optical flow", listOf(0L to "Off", 30L to "30 fps", 50L to "50 fps", 60L to "60 fps")),
)

private fun CopyLevels.of(tool: CopyTool): Long = when (tool) {
    CopyTool.ENHANCE -> enhance
    CopyTool.DENOISE -> denoise
    CopyTool.DEFLICKER -> deflicker
    CopyTool.INTERPOLATE -> interpolate
}

/**
 * Enhance: Enhance quality, Reduce image noise, Remove flicker and Optical
 * flow on the selected video. A level whose copy the project lacks makes
 * it first, which shows here with a Stop.
 */
@Composable
fun EnhancePanel(model: EditorModel, clip: String, done: () -> Unit) {
    val levels = model.copyLevels(clip)
    val work = model.aiFor(clip)
    PanelFrame(title = "Enhance", close = done) {
        when {
            levels == null -> OnlyVideo("enhanced")
            work != null -> AIProgressRow(model, work)
            else -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                for ((tool, name, choices) in enhanceRows) {
                    RowName(name)
                    AIChoices(choices, levels.of(tool)) { model.setCopyLevel(clip, tool, it) }
                }
            }
        }
    }
}

private val presets by lazy { relightPresets() }

/**
 * Relight: a light from the clip's guessed depth, and its strength. The
 * first light on a clip guesses its depth, which shows here with a Stop.
 */
@Composable
fun RelightPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val light = model.relightOf(clip)
    val video = model.copyLevels(clip) != null
    val work = model.aiFor(clip)
    var strength by remember { mutableFloatStateOf(0.8f) }
    LaunchedEffect(light?.strength) { light?.let { strength = it.strength.toFloat() } }
    PanelFrame(title = "Relight", close = done) {
        when {
            !video -> OnlyVideo("relit")
            work != null -> AIProgressRow(model, work)
            else -> Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(
                    Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    AIChoice("None", light == null, Modifier.widthIn(min = 64.dp)) {
                        model.relight(clip, "", strength.toDouble())
                    }
                    for (preset in presets) {
                        AIChoice(preset.name, light?.preset == preset.id, Modifier.widthIn(min = 64.dp)) {
                            model.relight(clip, preset.id, strength.toDouble())
                        }
                    }
                }
                if (light != null) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Strength", fontSize = 12.sp)
                        Slider(
                            value = strength,
                            onValueChange = { strength = it },
                            onValueChangeFinished = { model.relight(clip, light.preset, strength.toDouble()) },
                            colors = SliderDefaults.colors(thumbColor = Color.White, activeTrackColor = Palette.accent),
                            modifier = Modifier.padding(start = 12.dp),
                        )
                    }
                }
            }
        }
    }
}

private val ratios by lazy { listOf("" to "Off") + reframeRatios().filter { it != "original" }.map { it to it } }

/**
 * Auto reframe: a shape the clip is cut to around its subject. The first
 * shape on a clip finds its subject, which shows here with a Stop.
 */
@Composable
fun ReframePanel(model: EditorModel, clip: String, done: () -> Unit) {
    val reframe = model.reframeOf(clip)
    val video = model.copyLevels(clip) != null
    val work = model.aiFor(clip)
    PanelFrame(title = "Auto reframe", close = done) {
        when {
            !video -> OnlyVideo("reframed")
            work != null -> AIProgressRow(model, work)
            else -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    for ((ratio, name) in ratios) {
                        AIChoice(name, (reframe?.ratio ?: "") == ratio, Modifier.widthIn(min = 56.dp)) {
                            model.reframe(clip, ratio)
                        }
                    }
                }
                if (reframe != null) {
                    RowName("Camera")
                    AIChoices(listOf(1L to "Flexible", 2L to "Default", 3L to "Stable"), reframe.stability) {
                        model.reframe(clip, reframe.ratio, stability = it, speed = reframe.speed)
                    }
                }
            }
        }
    }
}
