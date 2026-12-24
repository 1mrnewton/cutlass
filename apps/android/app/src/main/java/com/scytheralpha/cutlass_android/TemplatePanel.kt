package com.scytheralpha.cutlass_android

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import kotlin.math.roundToInt
import kotlinx.coroutines.launch
import uniffi.cutlass_ffi_bindings.TemplateMarkKind
import uniffi.cutlass_ffi_bindings.TemplatePlace
import uniffi.cutlass_ffi_bindings.TemplateView

// Model

/** The clip as a template; null for any other clip. */
fun EditorModel.templateView(clip: String): TemplateView? =
    reading("templateView:$clip", fallback = null) { it.templateView(clip) }

/** The picture of what fills `slot` now, drawn by Rust on the queue, or null until it lands. */
fun EditorModel.templatePoster(clip: String, slot: String): ImageBitmap? =
    reading("templatePoster:$clip:$slot", fallback = null) { it.templatePoster(clip, slot, 160u)?.bitmap() }

fun EditorModel.fillTemplateSlot(clip: String, slot: String, scratch: File) =
    edit { it.movedIn(scratch) { path -> it.fillTemplateSlot(clip, slot, path) } }

fun EditorModel.setTemplateText(clip: String, text: String, words: String) =
    edit { it.setTemplateText(clip, text, words) }

fun EditorModel.setTemplateMusic(clip: String, scratch: File) =
    edit { it.movedIn(scratch) { path -> it.setTemplateMusic(clip, path) } }

fun EditorModel.setTemplateMusicVolume(clip: String, volume: Double) =
    edit { it.setTemplateMusicVolume(clip, volume) }

fun EditorModel.setSlotSound(clip: String, slot: String, on: Boolean) =
    edit { it.setSlotSound(clip, slot, on) }

fun EditorModel.addTemplatePlace(clip: String, after: String) =
    edit { it.addTemplatePlace(clip, after) }

fun EditorModel.removeTemplatePlace(clip: String, slot: String) =
    edit { it.removeTemplatePlace(clip, slot) }

fun EditorModel.templateMark(clip: String): TemplateMarkKind =
    reading("templateMark:$clip", fallback = TemplateMarkKind.NONE) { it.templateMark(clip) }

fun EditorModel.setTemplateMark(clip: String, mark: TemplateMarkKind) =
    edit { it.setTemplateMark(clip, mark) }

// Template panel

/**
 * A template clip: its places to fill, each with its picture, then its
 * words and its music. A tap on a place picks a photo or video for it;
 * Rust builds every fill as one undo step, as on the desktop.
 */
@Composable
fun TemplatePanel(model: EditorModel, clip: String, close: () -> Unit) = key(clip) {
    val view = model.templateView(clip)
    val context = LocalContext.current
    val focus = LocalFocusManager.current
    var filling by remember { mutableStateOf<String?>(null) }
    // The words typed and not yet sent, by text. They are sent when their
    // field is left, by the keyboard's Done, a tap elsewhere or the next
    // field, and when the panel goes, by its check, Back or another clip.
    val words = remember { mutableStateMapOf<String, String>() }
    val send = { text: String -> words.remove(text)?.let { model.setTemplateText(clip, text, it) } }
    DisposableEffect(Unit) { onDispose { words.keys.toList().forEach { send(it) } } }
    // The project's volume comes in after the panel's first frame, and changes with Undo.
    var volume by remember { mutableDoubleStateOf(view?.musicVolume ?: 1.0) }
    LaunchedEffect(view?.musicVolume) { view?.let { volume = it.musicVolume } }

    // A picked file goes on being copied when the panel closes, and counts
    // as an import, so leaving the project asks first.
    val placePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        val slot = filling ?: return@rememberLauncherForActivityResult
        model.takePicked(context, uri) { model.fillTemplateSlot(clip, slot, it) }
    }
    val musicPicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        model.takePicked(context, uri) { model.setTemplateMusic(clip, it) }
    }

    PanelFrame(title = view?.badge ?: "Template", close = close) {
        if (view == null) {
            Text("Select a template clip", fontSize = 13.sp, color = Palette.muted)
            return@PanelFrame
        }
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                Modifier
                    .horizontalScroll(rememberScrollState())
                    .padding(2.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                view.places.forEachIndexed { index, place ->
                    PlaceTile(model, clip, place, index, view.flexible) {
                        filling = place.slotId
                        placePicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo),
                        )
                    }
                }
            }
            for (text in view.texts) {
                // Sent words show until the project is read again with them.
                var shown by remember(text.textId, text.words) { mutableStateOf(text.words) }
                val typed = words[text.textId] ?: shown
                OutlinedTextField(
                    value = typed,
                    onValueChange = {
                        words[text.textId] = it
                        shown = it
                    },
                    singleLine = true,
                    placeholder = { Text("Words") },
                    textStyle = LocalTextStyle.current.copy(textDirection = typedDirection()),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = {
                        send(text.textId)
                        focus.clearFocus()
                    }),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = Color.White,
                        unfocusedTextColor = Color.White,
                        focusedBorderColor = Palette.accent,
                        cursorColor = Palette.accent,
                    ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .onFocusChanged { if (!it.isFocused) send(text.textId) }
                        .semantics { contentDescription = "Template words" },
                )
            }
            if (view.hasMusic) {
                Row(
                    Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Box(
                        Modifier
                            .height(30.dp)
                            .background(Palette.white(0.2), RoundedCornerShape(6.dp))
                            .clickable(role = Role.Button) { musicPicker.launch("audio/*") }
                            .padding(horizontal = 10.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text("Replace music", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                    }
                    Slider(
                        value = volume.toFloat(),
                        onValueChange = { volume = it.toDouble() },
                        onValueChangeFinished = { model.setTemplateMusicVolume(clip, volume) },
                        valueRange = 0f..2f,
                        colors = SliderDefaults.colors(
                            thumbColor = Palette.accent,
                            activeTrackColor = Palette.accent,
                            inactiveTrackColor = Palette.white(0.3),
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .semantics { contentDescription = "Music volume" },
                    )
                    Text(
                        "${(volume * 100).roundToInt()}",
                        fontSize = 13.sp,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        textAlign = TextAlign.End,
                        modifier = Modifier.width(36.dp),
                    )
                }
            }
        }
    }
}

/**
 * One place: its picture with its length, ringed once filled, and under
 * it the sound switch for a video. A long press offers adding a place
 * after it and taking it out, on a template that allows that.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun PlaceTile(
    model: EditorModel,
    clip: String,
    place: TemplatePlace,
    index: Int,
    flexible: Boolean,
    pick: () -> Unit,
) {
    var menu by remember { mutableStateOf(false) }
    // Drawn again after each edit, so when what fills the place changes.
    val poster = model.templatePoster(clip, place.slotId)
    val shape = RoundedCornerShape(6.dp)
    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Box {
            Box(
                Modifier
                    .size(64.dp)
                    .clip(shape)
                    .background(Palette.white(0.18))
                    .border(2.dp, if (place.filled) Palette.accent else Color.Transparent, shape)
                    .combinedClickable(
                        onClick = pick,
                        onLongClick = { if (flexible) menu = true },
                    )
                    .semantics {
                        contentDescription =
                            "Place ${index + 1}, ${if (place.filled) "replaced" else "to be replaced"}"
                    },
            ) {
                poster?.let {
                    Image(it, null, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
                }
                Text(
                    length(place.lengthUs),
                    fontSize = 11.sp,
                    color = Color.White,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(3.dp)
                        .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(3.dp))
                        .padding(3.dp),
                )
            }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(
                    text = { Text("Add a place after") },
                    onClick = {
                        menu = false
                        model.addTemplatePlace(clip, place.slotId)
                    },
                )
                DropdownMenuItem(
                    text = { Text("Take this place out", color = Color(0xFFFF453A)) },
                    onClick = {
                        menu = false
                        model.removeTemplatePlace(clip, place.slotId)
                    },
                )
            }
        }
        val sound = place.sound
        if (sound != null) {
            Box(
                Modifier
                    .size(width = 32.dp, height = 24.dp)
                    .clickable { model.setSlotSound(clip, place.slotId, !sound) }
                    .semantics { contentDescription = if (sound) "Turn sound off" else "Turn sound on" },
                contentAlignment = Alignment.Center,
            ) { HugeIcon(if (sound) "volume" else "volumeOff", size = 16.dp) }
        } else {
            Spacer(Modifier.height(24.dp))
        }
    }
}

// Template mark panel

private val marks = listOf(
    TemplateMarkKind.NONE to "None",
    TemplateMarkKind.SLOT to "Replaceable",
    TemplateMarkKind.TEXT to "Editable text",
    TemplateMarkKind.MUSIC to "Music",
)

/**
 * Template mark: whether a clip is a place to fill, words to change or
 * the music to swap when its project is saved as a template.
 */
@Composable
fun TemplateMarkPanel(model: EditorModel, clip: String, close: () -> Unit) = key(clip) {
    val mark = model.templateMark(clip)
    PanelFrame(title = "Template mark", close = close) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for ((kind, label) in marks) {
                val chosen = mark == kind
                val shape = RoundedCornerShape(8.dp)
                Box(
                    Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 40.dp)
                        .background(if (chosen) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), shape)
                        .border(1.5.dp, if (chosen) Palette.accent else Color.Transparent, shape)
                        .clickable { model.setTemplateMark(clip, kind) }
                        .semantics { selected = chosen },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        label,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        softWrap = false,
                        textAlign = TextAlign.Center,
                        modifier = Modifier.padding(horizontal = 2.dp),
                    )
                }
            }
        }
    }
}
