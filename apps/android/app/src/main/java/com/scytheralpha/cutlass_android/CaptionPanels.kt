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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.cutlass_ffi_bindings.CaptionCase
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.CaptionLine
import uniffi.cutlass_ffi_bindings.CaptionPresetCard
import uniffi.cutlass_ffi_bindings.captionPresetCategories
import uniffi.cutlass_ffi_bindings.captionPresets

fun EditorModel.captionLines(clip: String): List<CaptionLine> =
    runCatching { editor?.captionLines(clip) }.getOrNull() ?: emptyList()

fun EditorModel.isMainCaption(clip: String): Boolean =
    runCatching { editor?.isMainCaption(clip) }.getOrNull() ?: false

/** Whether a caption's change reaches every main caption. */
fun EditorModel.allCaptions(): Boolean = runCatching { editor?.allCaptions() }.getOrNull() ?: true

fun EditorModel.setAllCaptions(on: Boolean) {
    editor?.let { editor -> runCatching { editor.setAllCaptions(on) }.onFailure { show(it) } }
}

fun EditorModel.setCaptionLine(clip: String, text: String) = edit { it.setCaptionLine(clip, text) }

/** Add a caption after `clip` and select it. */
fun EditorModel.addCaption(after: String) =
    editThen({ it.addCaptionAfter(after) }) { selectedClip = it }

/** Take caption `clip` off; the caption before or after it is selected, so the list stays open. */
fun EditorModel.removeCaption(clip: String) {
    val lines = captionLines(clip)
    val at = lines.indexOfFirst { it.clipId == clip }
    if (lines.size <= 1 || at < 0) {
        say("A caption lane keeps at least one caption; delete the clip instead")
        return
    }
    val next = lines[if (at > 0) at - 1 else at + 1].clipId
    edit { it.remove(clip) }
    selectedClip = next
}

fun EditorModel.setCaptionCase(clip: String, letters: CaptionCase) = edit { it.setCaptionCase(clip, letters) }

/** Replace `find` with `with` in every caption of the lane; `replaced` hears when anything was. */
fun EditorModel.replaceInCaptions(clip: String, find: String, with: String, replaced: () -> Unit = {}) =
    editThen({ it.replaceInCaptions(clip, find, with) }) { count ->
        if (count == 0u) return@editThen
        say(if (count == 1u) "Replaced 1" else "Replaced $count")
        replaced()
    }

/**
 * One edit whose result `then` hears on the main thread once it is done.
 * Here the edit runs at once; where `edit` is queued and takes `then`,
 * this body becomes `edit(then = then, change = change)`.
 */
private fun <T> EditorModel.editThen(change: (Editor) -> T, then: (T) -> Unit) {
    var result: Result<T>? = null
    edit { result = Result.success(change(it)) }
    result?.getOrNull()?.let(then)
}

fun EditorModel.captionPreset(clip: String): String? =
    runCatching { editor?.captionPresetOf(clip) }.getOrNull()

fun EditorModel.setCaptionPreset(clip: String, id: String?) {
    if (id != null) edit { it.setCaptionPreset(clip, id) } else edit { it.clearCaptionPreset(clip) }
}

/**
 * "Apply to all main captions": a look or place change on a caption
 * reaches every caption on its subtitle lane.
 */
@Composable
private fun AllCaptionsToggle(model: EditorModel, clip: String) {
    val main = remember(clip, model.edits) { model.isMainCaption(clip) }
    if (!main) return
    var on by remember { mutableStateOf(model.allCaptions()) }
    Row(
        Modifier
            .fillMaxWidth()
            .selectable(selected = on) {
                on = !on
                model.setAllCaptions(on)
            },
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("Apply to all main captions", fontSize = 13.sp, color = Color.White, modifier = Modifier.weight(1f))
        Switch(
            checked = on,
            onCheckedChange = {
                on = it
                model.setAllCaptions(it)
            },
            colors = SwitchDefaults.colors(
                checkedTrackColor = Palette.accent,
                checkedThumbColor = Color.White,
                uncheckedTrackColor = Palette.white(0.2),
                uncheckedBorderColor = Color.Transparent,
                uncheckedThumbColor = Color.White,
            ),
        )
    }
}

/**
 * Every caption on the lane as a list: each line typed over in place,
 * keeping its word times, a tap on its time to go there, Add after and
 * Delete, a search, find and replace, and letter case.
 */
@Composable
fun CaptionListPanel(model: EditorModel, clip: String, close: () -> Unit) {
    var query by remember { mutableStateOf("") }
    var replacing by remember { mutableStateOf(false) }
    var with by remember { mutableStateOf("") }
    // What is being typed over each line, before it is kept.
    val typed = remember { mutableStateMapOf<String, String>() }
    val lines = remember(clip, model.edits) { model.captionLines(clip) }
    val words = query.trim()
    val shown = lines.filter { words.isEmpty() || it.text.contains(words, ignoreCase = true) }
    val focus = LocalFocusManager.current

    fun commit(line: CaptionLine) {
        val text = typed.remove(line.clipId) ?: return
        if (text.isBlank()) {
            model.say("A caption needs a word; delete it instead")
            return
        }
        if (text != line.text) model.setCaptionLine(line.clipId, text)
    }

    PanelFrame(title = "Captions", close = {
        focus.clearFocus()
        close()
    }) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                CaptionField(query, "Search captions", Modifier.weight(1f)) { query = it }
                SmallButton("Replace", if (replacing) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.2)) {
                    replacing = !replacing
                }
            }
            if (replacing) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    CaptionField(with, "Replace with", Modifier.weight(1f)) { with = it }
                    SmallButton("Replace all", Palette.accent.copy(alpha = 0.3f), enabled = words.isNotEmpty()) {
                        model.replaceInCaptions(clip, query, with) {
                            // Show every line again, the replaced ones among them.
                            query = ""
                            replacing = false
                        }
                    }
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for ((letters, label, spoken) in listOf(
                    Triple(CaptionCase.UPPER, "AA", "Upper case"),
                    Triple(CaptionCase.LOWER, "aa", "Lower case"),
                    Triple(CaptionCase.TITLE, "Aa", "Title case"),
                )) {
                    Box(
                        Modifier
                            .weight(1f)
                            .heightIn(min = 30.dp)
                            .clip(RoundedCornerShape(6.dp))
                            .background(Palette.white(0.18))
                            .clickable { model.setCaptionCase(clip, letters) }
                            .semantics { contentDescription = spoken },
                        contentAlignment = Alignment.Center,
                    ) { Text(label, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = Color.White) }
                }
            }
            AllCaptionsToggle(model, clip)
            val list = rememberLazyListState()
            LaunchedEffect(Unit) {
                val at = shown.indexOfFirst { it.clipId == clip }
                // Near the middle of the list's height, as a centered scroll would put it.
                if (at >= 0) list.scrollToItem((at - 2).coerceAtLeast(0))
            }
            LazyColumn(
                Modifier
                    .fillMaxWidth()
                    .height(220.dp),
                state = list,
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                items(shown, key = { it.clipId }) { line ->
                    CaptionRow(
                        model = model,
                        line = line,
                        current = line.clipId == clip,
                        text = typed[line.clipId] ?: line.text,
                        type = { value ->
                            // A return typed in the field ends the edit.
                            if (value.contains('\n')) {
                                typed[line.clipId] = value.replace("\n", "")
                                commit(line)
                                focus.clearFocus()
                            } else {
                                typed[line.clipId] = value
                            }
                        },
                        commit = { commit(line) },
                    )
                }
            }
            if (shown.isEmpty()) {
                Text(
                    if (lines.isEmpty()) "Select a caption" else "No caption says that",
                    fontSize = 13.sp,
                    color = Palette.muted,
                )
            }
        }
    }
}

@Composable
private fun CaptionRow(
    model: EditorModel,
    line: CaptionLine,
    current: Boolean,
    text: String,
    type: (String) -> Unit,
    commit: () -> Unit,
) {
    var menu by remember { mutableStateOf(false) }
    var focused by remember { mutableStateOf(false) }
    val focus = LocalFocusManager.current
    Row(
        Modifier
            .fillMaxWidth()
            .background(
                if (current) Palette.accent.copy(alpha = 0.15f) else Palette.white(0.15),
                RoundedCornerShape(8.dp),
            )
            .padding(horizontal = 8.dp, vertical = 4.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            captionTime(line.startUs),
            fontSize = 12.sp,
            color = if (current) Palette.accent else Palette.muted,
            style = TextStyle(fontFeatureSettings = "tnum"),
            modifier = Modifier
                .width(44.dp)
                .clickable {
                    model.selectedClip = line.clipId
                    model.seek(line.startUs)
                }
                .semantics { contentDescription = "Go to this caption" },
        )
        BasicTextField(
            value = text,
            onValueChange = type,
            modifier = Modifier
                .weight(1f)
                .onFocusChanged {
                    // Leaving the line keeps what was typed, as Done does.
                    if (focused && !it.isFocused) commit()
                    focused = it.isFocused
                }
                .semantics { contentDescription = "Caption" },
            textStyle = TextStyle(color = Color.White, fontSize = 13.sp),
            keyboardOptions = KeyboardOptions(
                capitalization = KeyboardCapitalization.Sentences,
                imeAction = ImeAction.Done,
            ),
            keyboardActions = KeyboardActions(onDone = {
                commit()
                focus.clearFocus()
            }),
            maxLines = 3,
            cursorBrush = SolidColor(Palette.accent),
        )
        Box {
            Box(
                Modifier
                    .size(32.dp)
                    .clickable { menu = true }
                    .semantics { contentDescription = "Caption actions" },
                contentAlignment = Alignment.Center,
            ) { HugeIcon("more", size = 18.dp, tint = Color.White) }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }, containerColor = Palette.bar) {
                DropdownMenuItem(
                    text = { Text("Add after", color = Palette.text) },
                    onClick = {
                        menu = false
                        model.addCaption(after = line.clipId)
                    },
                )
                DropdownMenuItem(
                    text = { Text("Delete", color = Color(0xFFFF453A)) },
                    onClick = {
                        menu = false
                        model.removeCaption(line.clipId)
                    },
                )
            }
        }
    }
}

/** A one-line field on a rounded ground, with grey words while it is empty. */
@Composable
private fun CaptionField(value: String, placeholder: String, modifier: Modifier, change: (String) -> Unit) {
    BasicTextField(
        value = value,
        onValueChange = change,
        modifier = modifier.semantics { contentDescription = placeholder },
        textStyle = TextStyle(color = Color.White, fontSize = 15.sp),
        keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.None, autoCorrectEnabled = false),
        singleLine = true,
        cursorBrush = SolidColor(Palette.accent),
        decorationBox = { field ->
            Box(
                Modifier
                    .height(34.dp)
                    .background(Palette.white(0.18), RoundedCornerShape(6.dp))
                    .padding(horizontal = 8.dp),
                contentAlignment = Alignment.CenterStart,
            ) {
                if (value.isEmpty()) Text(placeholder, color = Color.White.copy(alpha = 0.4f), fontSize = 15.sp, maxLines = 1)
                field()
            }
        },
    )
}

@Composable
private fun SmallButton(label: String, ground: Color, enabled: Boolean = true, tap: () -> Unit) {
    Box(
        Modifier
            .height(32.dp)
            .alpha(if (enabled) 1f else 0.4f)
            .clip(RoundedCornerShape(6.dp))
            .background(ground)
            .clickable(enabled = enabled, onClick = tap)
            .padding(horizontal = 10.dp),
        contentAlignment = Alignment.Center,
    ) { Text(label, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = Color.White) }
}

/** `4.2s`, or `1:04.2` past a minute, as a project card shows a length. */
private fun captionTime(micros: Long): String {
    val millis = micros / 1_000
    val minutes = millis / 60_000
    val whole = millis % 60_000 / 1_000
    val tenth = millis % 1_000 / 100
    return if (minutes > 0) "%d:%02d.%d".format(minutes, whole, tenth) else "$whole.${tenth}s"
}

/** The caption presets and their groups, from Rust. */
private val presetCards: List<CaptionPresetCard> by lazy { captionPresets() }
private val presetGroups: List<String> by lazy { captionPresetCategories() }

/**
 * Caption presets by group: a tap styles the caption, or every main
 * caption while "Apply to all main captions" is on; None takes it off.
 */
@Composable
fun CaptionPresetsPanel(model: EditorModel, clip: String, close: () -> Unit) {
    var group by remember { mutableStateOf(presetGroups.firstOrNull() ?: "") }
    val chosen = remember(clip, model.edits) { model.captionPreset(clip) }
    PanelFrame(title = "Caption presets", close = close) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                Modifier.horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                for (name in presetGroups) {
                    val on = group == name
                    Box(
                        Modifier
                            .height(28.dp)
                            .clip(CircleShape)
                            .background(if (on) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18))
                            .selectable(selected = on) { group = name }
                            .padding(horizontal = 10.dp),
                        contentAlignment = Alignment.Center,
                    ) { Text(name, fontSize = 13.sp, fontWeight = FontWeight.Medium, color = Color.White) }
                }
            }
            Row(
                Modifier
                    .horizontalScroll(rememberScrollState())
                    .padding(2.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                NonePresetTile(chosen == null) { model.setCaptionPreset(clip, null) }
                for (preset in presetCards.filter { group in it.categories }) {
                    PresetCardTile(preset, chosen == preset.id) { model.setCaptionPreset(clip, preset.id) }
                }
            }
            AllCaptionsToggle(model, clip)
        }
    }
}

/** A 64 tile that takes the preset off, ringed when there is none. */
@Composable
private fun NonePresetTile(chosen: Boolean, tap: () -> Unit) {
    val shape = RoundedCornerShape(8.dp)
    Box(
        Modifier
            .size(64.dp)
            .clip(shape)
            .background(Palette.raised)
            .border(2.dp, if (chosen) Palette.accent else Color.Transparent, shape)
            .selectable(selected = chosen, onClick = tap)
            .semantics { contentDescription = "None" },
        contentAlignment = Alignment.Center,
    ) { HugeIcon("unavailable", size = 22.dp, tint = Palette.muted) }
}

@Composable
private fun PresetCardTile(preset: CaptionPresetCard, chosen: Boolean, tap: () -> Unit) {
    val shape = RoundedCornerShape(6.dp)
    val outline = if (preset.outline.isEmpty()) Color.Transparent else hexColor(preset.outline)
    Column(
        Modifier
            .selectable(selected = chosen, onClick = tap)
            .semantics { contentDescription = preset.name },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Box(
            Modifier
                .size(width = 64.dp, height = 44.dp)
                .clip(shape)
                .background(Palette.white(0.22))
                .border(2.dp, if (chosen) Palette.accent else Color.Transparent, shape),
            contentAlignment = Alignment.Center,
        ) {
            // The outline as two hard shadows, down-right and up-left.
            val step = with(LocalDensity.current) { 1.dp.toPx() }
            for (offset in listOf(Offset(step, step), Offset(-step, -step))) {
                Text(
                    "Aa",
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Black,
                    color = hexColor(preset.color),
                    style = TextStyle(shadow = Shadow(outline, offset, 0f)),
                )
            }
        }
        Text(
            preset.name,
            fontSize = 11.sp,
            maxLines = 1,
            color = Color.White,
            textAlign = TextAlign.Center,
            modifier = Modifier.width(64.dp),
        )
    }
}

/** `#RRGGBB`. Anything else is white. */
private fun hexColor(hex: String): Color {
    val digits = hex.removePrefix("#")
    val value = if (digits.length == 6) digits.toIntOrNull(16) ?: 0xFFFFFF else 0xFFFFFF
    return Color(red = (value shr 16) and 0xFF, green = (value shr 8) and 0xFF, blue = value and 0xFF)
}
