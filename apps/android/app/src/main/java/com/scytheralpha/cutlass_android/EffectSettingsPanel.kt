package com.scytheralpha.cutlass_android

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.cutlass_ffi_bindings.EffectControl

/** The effect clip's own controls at the playhead; null when it is not an effect. */
fun EditorModel.effectControls(clip: String): List<EffectControl>? =
    runCatching { editor?.effectControls(clip, playheadUs) }.getOrNull()

fun EditorModel.setEffectControl(clip: String, control: String, value: Double) {
    pause()
    val at = playheadUs
    edit { it.setEffectControl(clip, at, control, value) }
}

/** How many effects Save as preset keeps together. */
fun EditorModel.effectPresetSize(clip: String): Int =
    runCatching { editor?.effectPresetSize(clip, playheadUs)?.toInt() }.getOrNull() ?: 0

/** Keep the effect as a preset; `saved` hears when it was kept. */
fun EditorModel.saveEffectPreset(clip: String, name: String, saved: () -> Unit) {
    val editor = editor ?: return
    runCatching { editor.saveEffectPreset(clip, playheadUs, name) }
        .onSuccess { kept ->
            say("Saved $kept to Yours in Effects")
            saved()
        }
        .onFailure(::show)
}

/**
 * An effect clip's Settings: a slider for each of its own controls, set at
 * the playhead as one undo step each, and Save as preset, which keeps it
 * with the effects it runs with on its clip under Yours for every project.
 */
@Composable
fun EffectSettingsPanel(model: EditorModel, clip: String, done: () -> Unit) {
    // The slider values while a finger is on them, by control id.
    val moving = remember(clip) { mutableStateMapOf<String, Double>() }
    var name by remember(clip) { mutableStateOf("") }
    val controls = remember(clip, model.edits, model.playheadUs) { model.effectControls(clip) }

    // The name keyboard pushes the panel up instead of covering it.
    Box(Modifier.background(Palette.tools).imePadding()) { SettingsBody(model, clip, controls, moving, name, { name = it }, done) }
}

@Composable
private fun SettingsBody(
    model: EditorModel,
    clip: String,
    controls: List<EffectControl>?,
    moving: MutableMap<String, Double>,
    name: String,
    rename: (String) -> Unit,
    done: () -> Unit,
) {
    PanelFrame(title = "Settings", close = done) {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (controls != null) {
                if (controls.isEmpty()) {
                    Text(
                        "This effect has no settings",
                        fontSize = 13.sp,
                        color = Color.White.copy(alpha = 0.6f),
                        modifier = Modifier.align(Alignment.CenterHorizontally),
                    )
                }
                Column(
                    Modifier
                        .fillMaxWidth()
                        .heightIn(max = 150.dp)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    for (control in controls) {
                        SettingRow(model, clip, control, moving)
                    }
                }
                SavePreset(model, clip, name, rename)
            } else {
                Box(Modifier.fillMaxWidth().height(64.dp), contentAlignment = Alignment.Center) {
                    Text(
                        "Select an effect clip to set it",
                        fontSize = 13.sp,
                        color = Color.White.copy(alpha = 0.6f),
                    )
                }
            }
        }
    }
}

/** A control's name, its slider, and its value; a long press on the name offers Reset. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun SettingRow(
    model: EditorModel,
    clip: String,
    control: EffectControl,
    moving: MutableMap<String, Double>,
) {
    var menu by remember { mutableStateOf(false) }
    val held = moving[control.id]
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box {
            Text(
                control.name,
                fontSize = 13.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .width(84.dp)
                    .combinedClickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {},
                        onLongClick = { menu = true },
                    ),
            )
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }, containerColor = Palette.bar) {
                DropdownMenuItem(
                    text = { Text("Reset", color = Color.White) },
                    onClick = {
                        menu = false
                        model.setEffectControl(clip, control.id, control.default)
                    },
                )
            }
        }
        val top = maxOf(control.max, control.min + 0.0001)
        Slider(
            value = (held ?: control.value).toFloat(),
            onValueChange = { moving[control.id] = it.toDouble() },
            onValueChangeFinished = {
                moving.remove(control.id)?.let { model.setEffectControl(clip, control.id, it) }
            },
            valueRange = control.min.toFloat()..top.toFloat(),
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Palette.white(0.3),
            ),
            modifier = Modifier
                .weight(1f)
                .semantics {
                    contentDescription = control.name
                    stateDescription = control.label
                    // iOS's menu is on the whole row, so VoiceOver offers Reset on the slider.
                    customActions = listOf(
                        CustomAccessibilityAction("Reset") {
                            model.setEffectControl(clip, control.id, control.default)
                            true
                        },
                    )
                },
        )
        Text(
            if (held == null) control.label else "…",
            fontSize = 13.sp,
            style = TextStyle(fontFeatureSettings = "tnum"),
            textAlign = TextAlign.End,
            maxLines = 1,
            modifier = Modifier
                .width(52.dp)
                .combinedClickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                    onLongClick = { menu = true },
                ),
        )
    }
}

/** A name field and Save as preset; a note when it keeps several effects. */
@Composable
private fun SavePreset(model: EditorModel, clip: String, name: String, rename: (String) -> Unit) {
    val size = remember(clip, model.edits, model.playheadUs) { model.effectPresetSize(clip) }
    val focus = LocalFocusManager.current
    val enabled = name.isNotBlank() && size > 0
    val save = {
        focus.clearFocus()
        model.saveEffectPreset(clip, name) { rename("") }
    }
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            LookField(
                value = name,
                change = rename,
                hint = "Preset name",
                action = ImeAction.Done,
                submit = { focus.clearFocus() },
                modifier = Modifier
                    .weight(1f)
                    .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                    .padding(horizontal = 10.dp, vertical = 7.dp),
            )
            Text(
                "Save as preset",
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                color = if (enabled) Palette.accent else Color.White.copy(alpha = 0.3f),
                modifier = Modifier
                    .clickable(role = Role.Button, enabled = enabled) { save() }
                    .padding(vertical = 6.dp),
            )
        }
        if (size > 1) {
            Text(
                "Keeps the $size effects on this clip as one",
                fontSize = 11.sp,
                color = Color.White.copy(alpha = 0.55f),
            )
        }
    }
}
