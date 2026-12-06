package com.scytheralpha.cutlass_android

import android.content.Context
import android.net.Uri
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
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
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
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.TemplateMarkKind
import uniffi.cutlass_ffi_bindings.TemplatePlace
import uniffi.cutlass_ffi_bindings.TemplateView

// Model

/** The clip as a template; null for any other clip. */
fun EditorModel.templateView(clip: String): TemplateView? =
    runCatching { editor?.templateView(clip) }.getOrNull()

/** The picture of what fills `slot` now, drawn by Rust, or null. Slow: call it off the main thread. */
fun EditorModel.templatePoster(clip: String, slot: String): ImageBitmap? =
    runCatching { editor?.templatePoster(clip, slot, 160u)?.bitmap() }.getOrNull()

fun EditorModel.fillTemplateSlot(clip: String, slot: String, path: String) =
    edit { it.fillTemplateSlot(clip, slot, path) }

fun EditorModel.setTemplateText(clip: String, text: String, words: String) =
    edit { it.setTemplateText(clip, text, words) }

fun EditorModel.setTemplateMusic(clip: String, path: String) =
    edit { it.setTemplateMusic(clip, path) }

fun EditorModel.setTemplateMusicVolume(clip: String, volume: Double) =
    edit { it.setTemplateMusicVolume(clip, volume) }

fun EditorModel.setSlotSound(clip: String, slot: String, on: Boolean) =
    edit { it.setSlotSound(clip, slot, on) }

fun EditorModel.addTemplatePlace(clip: String, after: String) =
    edit { it.addTemplatePlace(clip, after) }

fun EditorModel.removeTemplatePlace(clip: String, slot: String) =
    edit { it.removeTemplatePlace(clip, slot) }

fun EditorModel.templateMark(clip: String): TemplateMarkKind =
    runCatching { editor?.templateMark(clip) }.getOrNull() ?: TemplateMarkKind.NONE

fun EditorModel.setTemplateMark(clip: String, mark: TemplateMarkKind) =
    edit { it.setTemplateMark(clip, mark) }

/**
 * Copy the picked item out of the system picker into a folder of its own,
 * kept in `copies`, and hand its path to `use`. The panel drops the copies
 * when it closes: an edit may be queued, so Rust may read the file after
 * `use` returns.
 */
private fun usePicked(
    context: Context,
    model: EditorModel,
    scope: CoroutineScope,
    uri: Uri?,
    copies: MutableList<File>,
    use: (String) -> Unit,
) {
    uri ?: return
    scope.launch {
        val copy = withContext(Dispatchers.IO) { runCatching { copyOut(context, uri) } }
        copy.onSuccess { file ->
            file.parentFile?.let(copies::add)
            use(file.path)
        }.onFailure { model.show(it) }
    }
}

// Template panel

/**
 * A template clip: its places to fill, each with its picture, then its
 * words and its music. A tap on a place picks a photo or video for it;
 * Rust builds every fill as one undo step, as on the desktop.
 */
@Composable
fun TemplatePanel(model: EditorModel, clip: String, close: () -> Unit) = key(clip) {
    val view = remember(model.edits) { model.templateView(clip) }
    val context = LocalContext.current
    val focus = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    var filling by remember { mutableStateOf<String?>(null) }
    val words = remember { mutableStateMapOf<String, String>() }
    var volume by remember { mutableDoubleStateOf(view?.musicVolume ?: 1.0) }

    val copies = remember { mutableListOf<File>() }
    DisposableEffect(Unit) { onDispose { copies.forEach { it.deleteRecursively() } } }
    val placePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        val slot = filling ?: return@rememberLauncherForActivityResult
        usePicked(context, model, scope, uri, copies) { model.fillTemplateSlot(clip, slot, it) }
    }
    val musicPicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        usePicked(context, model, scope, uri, copies) { model.setTemplateMusic(clip, it) }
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
                val typed = words[text.textId] ?: text.words
                OutlinedTextField(
                    value = typed,
                    onValueChange = { words[text.textId] = it },
                    singleLine = true,
                    placeholder = { Text("Words") },
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = {
                        words[text.textId]?.let { model.setTemplateText(clip, text.textId, it) }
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
    // Drawn again when what fills the place changes.
    val poster by produceState<ImageBitmap?>(null, clip, place.slotId, place.file, place.posterUs) {
        value = withContext(Dispatchers.Default) { model.templatePoster(clip, place.slotId) }
    }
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
    val mark = remember(model.edits) { model.templateMark(clip) }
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
