package com.scytheralpha.cutlass_android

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
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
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
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.TextCatalog
import uniffi.cutlass_ffi_bindings.TextPresetLook
import uniffi.cutlass_ffi_bindings.textCatalog
import uniffi.cutlass_ffi_bindings.textCatalogCategories
import uniffi.cutlass_ffi_bindings.textPresetLooks

/** The tile of `catalog` the title wears: "none" for no effect, empty for a look no tile is, null when it is not a title. */
fun EditorModel.wornTextCatalog(clip: String, catalog: TextCatalog): String? =
    reading("wornTextCatalog:$catalog:$clip", fallback = null) { it.wornTextCatalog(clip, catalog) }

fun EditorModel.setTextCatalog(clip: String, catalog: TextCatalog, id: String) =
    edit { it.setTextCatalog(clip, catalog, id) }

fun EditorModel.setTextPreset(clip: String, index: Int) = edit { it.setTextPreset(clip, index.toUInt()) }

/** Hand `then` the looks saved with "Save as preset", oldest first; every project shares them. */
fun EditorModel.savedLooks(then: (List<TextPresetLook>) -> Unit) {
    ask({ it.savedLooks() }) { then(it.getOrNull() ?: emptyList()) }
}

/** Keep the title's look; `then` hears the saved looks after it. */
fun EditorModel.saveLook(clip: String, then: (List<TextPresetLook>) -> Unit) {
    ask({ it.saveLook(clip) }) { saved -> saved.onSuccess { say("Saved $it") }.onFailure(::show) }
    savedLooks(then)
}

/** Forget saved look `index`; `then` hears the looks left. */
fun EditorModel.forgetLook(index: Int, then: (List<TextPresetLook>) -> Unit) {
    tell { it.forgetLook(index.toUInt()) }
    savedLooks(then)
}

fun EditorModel.setSavedLook(clip: String, index: Int) = edit { it.setSavedLook(clip, index.toUInt()) }

/** The Effects and Bubble tiles drawn so far; they are the same in every project. */
private val textTiles = mutableStateMapOf<String, ImageBitmap>()
private val drawingTextTiles = mutableSetOf<String>()
private val tileScope = MainScope()

/**
 * A tile of the text panel's Effects or Bubble page, drawn once off the
 * main thread by Rust: a short text in its look. Null until it is drawn.
 */
fun EditorModel.textTile(catalog: TextCatalog, id: String): ImageBitmap? {
    val key = "$catalog:$id"
    textTiles[key]?.let { return it }
    // Drawn on a thread of its own, as on iOS: a tile is slow and never edits.
    val editor = offMain ?: return null
    if (drawingTextTiles.add(key)) {
        tileScope.launch {
            val image = withContext(Dispatchers.Default) {
                runCatching { editor.textCatalogTile(catalog, id).bitmap() }.getOrNull()
            }
            if (image != null) textTiles[key] = image else drawingTextTiles.remove(key)
        }
    }
    return null
}

/**
 * The text panel's Effects or Bubble page: a search, the page's
 * categories, and a tile for each look drawn by Rust, the one the title
 * wears outlined. A tap gives the title that look as one undo step.
 */
@Composable
fun TextCatalogPage(model: EditorModel, clip: String, catalog: TextCatalog) {
    var query by remember(catalog) { mutableStateOf("") }
    var category by remember(catalog) { mutableStateOf("") }
    val worn = model.wornTextCatalog(clip, catalog)
    val items = remember(catalog, query, category) { textCatalog(catalog, query, category) }
    val categories = remember(catalog) { textCatalogCategories(catalog) }
    val keyboard = LocalSoftwareKeyboardController.current
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val placeholder = if (catalog == TextCatalog.EFFECTS) "Search effects" else "Search bubbles"
        BasicTextField(
            value = query,
            onValueChange = { query = it },
            modifier = Modifier
                .fillMaxWidth()
                .semantics { contentDescription = placeholder },
            textStyle = TextStyle(color = Color.White, fontSize = 13.sp, textDirection = typedDirection()),
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
            keyboardActions = KeyboardActions(onSearch = { keyboard?.hide() }),
            singleLine = true,
            cursorBrush = SolidColor(Palette.accent),
            decorationBox = { field ->
                Row(
                    Modifier
                        .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                        .padding(horizontal = 10.dp, vertical = 7.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    HugeIcon("search", size = 16.dp, tint = Color.White.copy(alpha = 0.5f))
                    Box(Modifier.weight(1f)) {
                        if (query.isEmpty()) {
                            Text(placeholder, color = Color.White.copy(alpha = 0.4f), fontSize = 13.sp, maxLines = 1)
                        }
                        field()
                    }
                }
            },
        )
        Row(
            Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            CatalogChip("All", category == "") { category = "" }
            for (name in categories) CatalogChip(name, category == name) { category = name }
        }
        Row(
            Modifier
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (catalog == TextCatalog.EFFECTS && query.isEmpty() && category.isEmpty()) {
                CatalogTile(model, catalog, "none", "None", worn == "none") {
                    model.setTextCatalog(clip, catalog, "none")
                }
            }
            for (item in items) {
                CatalogTile(model, catalog, item.id, item.name, worn == item.id) {
                    model.setTextCatalog(clip, catalog, item.id)
                }
            }
            if (items.isEmpty()) {
                Box(Modifier.height(84.dp), contentAlignment = Alignment.Center) {
                    Text("Nothing matches", fontSize = 13.sp, color = Color.White.copy(alpha = 0.55f))
                }
            }
        }
    }
}

@Composable
private fun CatalogChip(label: String, on: Boolean, tap: () -> Unit) {
    Text(
        label,
        fontSize = 13.sp,
        fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
        color = if (on) Color.White else Color.White.copy(alpha = 0.55f),
        modifier = Modifier.selectable(selected = on, onClick = tap),
    )
}

/** One look: its picture from Rust, or a no-sign for None, and its name under it. */
@Composable
private fun CatalogTile(
    model: EditorModel,
    catalog: TextCatalog,
    id: String,
    name: String,
    chosen: Boolean,
    pick: () -> Unit,
) {
    val shape = RoundedCornerShape(8.dp)
    Column(
        Modifier
            .selectable(selected = chosen) { if (!chosen) pick() }
            .semantics { contentDescription = name },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Box(
            Modifier
                .size(64.dp)
                .clip(shape)
                .background(Palette.raised)
                .border(2.dp, if (chosen) Palette.accent else Color.Transparent, shape),
            contentAlignment = Alignment.Center,
        ) {
            if (id == "none") {
                HugeIcon("unavailable", size = 20.dp, tint = Color.White.copy(alpha = 0.6f))
            } else {
                val picture = model.textTile(catalog, id)
                if (picture != null) {
                    Image(
                        picture,
                        contentDescription = null,
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(4.dp),
                    )
                } else {
                    CircularProgressIndicator(color = Color.White, strokeWidth = 2.dp, modifier = Modifier.size(14.dp))
                }
            }
        }
        Text(
            name,
            fontSize = 11.sp,
            maxLines = 1,
            color = if (chosen) Palette.accent else Color.White,
            modifier = Modifier.width(64.dp),
            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
        )
    }
}

/** The preset looks, in Rust's order; the first is None. */
private val presetLooks: List<TextPresetLook> by lazy { textPresetLooks() }

/**
 * The preset looks: each tile shows "Aa" in its letters' color, outline,
 * box and shadow, and a tap gives the title the whole look as one undo
 * step. Under them, Yours: the looks saved with Save, which every project
 * shares; a long press takes one off.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun TextPresetRow(model: EditorModel, clip: String) {
    var mine by remember { mutableStateOf(emptyList<TextPresetLook>()) }
    LaunchedEffect(model) { model.savedLooks { mine = it } }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            Modifier
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            presetLooks.forEachIndexed { index, preset ->
                Box(
                    Modifier
                        .clickable { model.setTextPreset(clip, index) }
                        .semantics { contentDescription = preset.name },
                ) { PresetTile(preset, none = index == 0) }
            }
        }
        Text("Yours", fontSize = 12.sp, color = Color.White.copy(alpha = 0.55f))
        Row(
            Modifier
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Column(
                Modifier
                    .size(48.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(Palette.raised)
                    .clickable { model.saveLook(clip) { mine = it } }
                    .semantics { contentDescription = "Save as preset" },
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(2.dp, Alignment.CenterVertically),
            ) {
                HugeIcon("plus", size = 16.dp, tint = Color.White.copy(alpha = 0.8f))
                Text("Save", fontSize = 11.sp, color = Color.White.copy(alpha = 0.8f))
            }
            mine.forEachIndexed { index, look ->
                var menu by remember(index) { mutableStateOf(false) }
                Box {
                    Box(
                        Modifier
                            .combinedClickable(
                                onClick = { model.setSavedLook(clip, index) },
                                onLongClick = { menu = true },
                            )
                            .semantics { contentDescription = look.name },
                    ) { PresetTile(look, none = false) }
                    DropdownMenu(
                        expanded = menu,
                        onDismissRequest = { menu = false },
                        containerColor = Palette.bar,
                    ) {
                        DropdownMenuItem(
                            text = { Text("Delete", color = Color(0xFFFF453A)) },
                            onClick = {
                                menu = false
                                model.forgetLook(index) { mine = it }
                            },
                        )
                    }
                }
            }
        }
    }
}

/** "Aa" in a look's letters, outline, box and shadow, or a no-sign for None. */
@Composable
private fun PresetTile(preset: TextPresetLook, none: Boolean) {
    Box(
        Modifier
            .size(48.dp)
            .background(Palette.raised, RoundedCornerShape(8.dp)),
        contentAlignment = Alignment.Center,
    ) {
        if (none) {
            HugeIcon("unavailable", size = 20.dp, tint = Color.White.copy(alpha = 0.6f))
            return@Box
        }
        if (preset.plate.isNotEmpty()) {
            Box(
                Modifier
                    .size(width = 40.dp, height = 28.dp)
                    .background(hexColor(preset.plate), RoundedCornerShape(4.dp)),
            )
        }
        val letters = @Composable { color: Color, modifier: Modifier ->
            Text("Aa", fontSize = 20.sp, fontWeight = FontWeight.Black, color = color, modifier = modifier)
        }
        if (preset.shadow.isNotEmpty()) {
            letters(hexColor(preset.shadow), Modifier.offset(1.5.dp, 1.5.dp))
        }
        if (preset.outline.isNotEmpty()) {
            for (step in 0 until 8) {
                val angle = step * Math.PI / 4
                letters(
                    hexColor(preset.outline),
                    Modifier.offset((Math.cos(angle) * 1.5).dp, (Math.sin(angle) * 1.5).dp),
                )
            }
        }
        letters(hexColor(preset.color), Modifier)
    }
}

/** `#RRGGBB`. Anything else is white. */
private fun hexColor(hex: String): Color {
    val digits = hex.removePrefix("#")
    val value = if (digits.length == 6) digits.toIntOrNull(16) ?: 0xFFFFFF else 0xFFFFFF
    return Color(red = (value shr 16) and 0xFF, green = (value shr 8) and 0xFF, blue = value and 0xFF)
}
