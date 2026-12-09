package com.scytheralpha.cutlass_android

import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import java.util.UUID
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.OwnStickerChoice
import uniffi.cutlass_ffi_bindings.ShapeChoice
import uniffi.cutlass_ffi_bindings.shapeChoices
import uniffi.cutlass_ffi_bindings.stickerChoicesIn
import uniffi.cutlass_ffi_bindings.stickerSets
import uniffi.cutlass_ffi_bindings.stickerPoster as drawStickerPoster

// Stickers and shapes on the model

/** The shipped shapes; they never change. */
val shapeList: List<ShapeChoice> by lazy { shapeChoices() }

/**
 * Run `change` as one edit, then select the clip it made. Rust's answer is
 * only used in `then`, so this holds when edits are queued off the main
 * thread: there the body becomes `edit(then = { added -> ... }, change = change)`.
 */
private fun EditorModel.addThenSelect(change: (uniffi.cutlass_ffi_bindings.EditorInterface) -> String) {
    edit(then = { added -> selectedClip = added }, change = change)
}

/** Put a sticker at the playhead and select it. */
fun EditorModel.addSticker(id: String) {
    val at = playheadUs
    addThenSelect { it.addSticker(id, at) }
}

/** Put a shape at the playhead and select it. */
fun EditorModel.addShape(id: String) {
    val at = playheadUs
    addThenSelect { it.addShape(id, at) }
}

/** Hand `then` your own stickers, kept for every project. */
fun EditorModel.ownStickers(then: (List<OwnStickerChoice>) -> Unit) {
    ask({ it.ownStickers() }) { then(it.getOrNull() ?: emptyList()) }
}

/** Put one of your own stickers at the playhead and select it. */
fun EditorModel.addOwnSticker(fileName: String) {
    val at = playheadUs
    addThenSelect { it.addOwnSticker(fileName, at) }
}

/** Forget one of your own stickers; `then` hears the ones left. */
fun EditorModel.removeOwnSticker(fileName: String, then: (List<OwnStickerChoice>) -> Unit) {
    tell { it.removeOwnSticker(fileName) }
    ownStickers(then)
}

/**
 * Keep the picked files as your own stickers; one that does not read says
 * why. Each is copied out of the picker under its own name, handed to Rust,
 * which keeps its own copy, and the copy is removed. `then` hears your
 * stickers once they are kept.
 */
fun EditorModel.importOwnStickers(
    context: Context,
    scope: CoroutineScope,
    uris: List<Uri>,
    then: (List<OwnStickerChoice>) -> Unit,
) {
    if (uris.isEmpty()) return
    scope.launch {
        val files = uris.mapNotNull { uri ->
            withContext(Dispatchers.IO) { runCatching { copyPicked(context, uri) } }.onFailure { show(it) }.getOrNull()
        }
        ask({ editor ->
            files.map { file -> runCatching { editor.importOwnSticker(file.path) } }
        }) { kept ->
            // Rust keeps its own copy: the picked ones go.
            for (file in files) file.parentFile?.deleteRecursively()
            var added = 0
            for (result in kept.getOrNull().orEmpty()) {
                result.onSuccess { added += 1 }.onFailure { show(it) }
            }
            if (added > 0) say(if (added == 1) "Added 1 sticker to Yours" else "Added $added stickers to Yours")
            ownStickers(then)
        }
    }
}

private fun copyPicked(context: Context, uri: Uri): File {
    val name = context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
        ?.replace('/', '_')
        ?: "sticker"
    val folder = File(context.cacheDir, UUID.randomUUID().toString()).apply { mkdirs() }
    val file = File(folder, name)
    val input = context.contentResolver.openInputStream(uri)
        ?: throw IllegalStateException("The file could not be read")
    input.use { source -> file.outputStream().use { source.copyTo(it) } }
    return file
}

/** Shelf tiles, each drawn once off the main thread and kept for the app's life. */
private object StickerPosters {
    val images = mutableStateMapOf<String, ImageBitmap>()
    val drawing = mutableSetOf<String>()
}

/** A sticker's shelf tile, or null until it has been drawn. */
private fun EditorModel.stickerPoster(scope: CoroutineScope, id: String): ImageBitmap? {
    val key = "sticker:$id"
    StickerPosters.images[key]?.let { return it }
    if (StickerPosters.drawing.add(key)) {
        scope.launch {
            val image = withContext(Dispatchers.Default) {
                runCatching { drawStickerPoster(id, 128u)?.bitmap() }.getOrNull()
            }
            if (image != null) StickerPosters.images[key] = image
        }
    }
    return null
}

/**
 * The tile of one of your own stickers: a picture's first frame as the
 * system reads it, a Lottie one's pose drawn by Rust.
 */
private fun EditorModel.ownStickerPoster(scope: CoroutineScope, sticker: OwnStickerChoice): ImageBitmap? {
    val key = "own-sticker:" + sticker.path
    StickerPosters.images[key]?.let { return it }
    // Drawn on a thread of its own, as on iOS: a tile is slow and never edits.
    val editor = offMain ?: return null
    if (StickerPosters.drawing.add(key)) {
        scope.launch {
            val image = withContext(Dispatchers.Default) {
                runCatching {
                    if (sticker.lottie) {
                        editor.ownStickerPoster(sticker.fileName, 128u)?.bitmap()
                    } else {
                        thumbnail(sticker.path, 128)
                    }
                }.getOrNull()
            }
            if (image != null) StickerPosters.images[key] = image
        }
    }
    return null
}

/** The picture at `path`, its first frame, shrunk until its long side is near `side`. */
private fun thumbnail(path: String, side: Int): ImageBitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(path, bounds)
    var sample = 1
    while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= side) sample *= 2
    val options = BitmapFactory.Options().apply { inSampleSize = sample }
    return BitmapFactory.decodeFile(path, options)?.asImageBitmap()
}

// The panel

private enum class Shelf(val label: String) { YOURS("Yours"), STICKERS("Stickers"), SHAPES("Shapes") }

/**
 * Stickers and shapes: a tab for each, a grid of tiles. A tap puts the
 * sticker or shape at the playhead on a sticker row and selects it; the
 * panel stays so another can follow. Under the sticker tiles are the
 * sticker sets to download, whose stickers follow the drawn ones.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun StickersPanel(model: EditorModel, close: () -> Unit) {
    var group by remember { mutableStateOf(Shelf.STICKERS) }
    var query by remember { mutableStateOf("") }
    var set by remember { mutableStateOf("") }
    var mine by remember { mutableStateOf(emptyList<OwnStickerChoice>()) }
    val scope = rememberCoroutineScope()
    val context = LocalContext.current
    val importer = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        model.importOwnStickers(context, scope, uris) { mine = it }
    }
    LaunchedEffect(model) {
        model.ownStickers { mine = it }
        StickerSetShelf.appear()
    }
    // The shelf's sets and stickers are read again when a set comes or goes.
    val generation = StickerSetShelf.generation
    val setNames = remember(generation) { stickerSets() }

    CompositionLocalProvider(LocalContentColor provides Color.White) {
        Column(
            Modifier
                .fillMaxWidth()
                .background(Palette.tools)
                .padding(start = 16.dp, end = 16.dp, top = 10.dp, bottom = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                for (item in Shelf.entries) {
                    ShelfTab(item.label, on = group == item, size = 15) { group = item }
                }
                Spacer(Modifier.weight(1f))
                Box(
                    Modifier
                        .size(width = 40.dp, height = 32.dp)
                        .clickable(onClick = close)
                        .semantics { contentDescription = "Done" },
                    contentAlignment = Alignment.Center,
                ) { HugeIcon("done", size = 20.dp) }
            }
            if (group != Shelf.SHAPES) {
                StickerSearch(query) { query = it }
            }
            if (group == Shelf.STICKERS) {
                Row(
                    Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    ShelfTab("All", on = set == "", size = 13) { set = "" }
                    for (name in setNames) ShelfTab(name, on = set == name, size = 13) { set = name }
                }
            }
            val stickers = remember(query, set, generation) { stickerChoicesIn(query, set) }
            val shownMine = remember(query, mine) {
                val wanted = query.trim().lowercase()
                if (wanted.isEmpty()) mine else mine.filter { it.name.lowercase().contains(wanted) }
            }
            LazyVerticalGrid(
                columns = GridCells.Fixed(5),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
                modifier = Modifier.fillMaxWidth().height(200.dp),
            ) {
                when (group) {
                    Shelf.SHAPES -> items(shapeList, key = { it.id }) { shape ->
                        Box(
                            Modifier
                                .aspectRatio(1f)
                                .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                                .clip(RoundedCornerShape(8.dp))
                                .clickable { model.addShape(shape.id) }
                                .padding(12.dp)
                                .semantics { contentDescription = shape.name },
                        ) { ShapeTile(shape.name) }
                    }
                    Shelf.STICKERS -> {
                        items(stickers, key = { it.id }) { sticker ->
                            StickerTile(
                                model.stickerPoster(scope, sticker.id),
                                animated = sticker.animated,
                                label = sticker.name,
                            ) { model.addSticker(sticker.id) }
                        }
                        if (query.isBlank()) {
                            item(key = "sticker-sets", span = { GridItemSpan(maxLineSpan) }) {
                                StickerSetsSection(model)
                            }
                        }
                    }
                    Shelf.YOURS -> {
                        item(key = "import") {
                            Column(
                                Modifier
                                    .aspectRatio(1f)
                                    .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                                    .clip(RoundedCornerShape(8.dp))
                                    .clickable {
                                        importer.launch(
                                            arrayOf("image/png", "image/gif", "image/webp", "application/json"),
                                        )
                                    }
                                    .semantics { contentDescription = "Import a sticker" },
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(2.dp, Alignment.CenterVertically),
                            ) {
                                HugeIcon("plus", size = 18.dp)
                                Text("Import", fontSize = 11.sp, color = Color.White)
                            }
                        }
                        items(shownMine, key = { it.fileName }) { sticker ->
                            var menu by remember { mutableStateOf(false) }
                            Box {
                                StickerTile(
                                    model.ownStickerPoster(scope, sticker),
                                    animated = false,
                                    label = sticker.name,
                                    hold = { menu = true },
                                ) { model.addOwnSticker(sticker.fileName) }
                                DropdownMenu(
                                    expanded = menu,
                                    onDismissRequest = { menu = false },
                                    containerColor = Palette.panel,
                                ) {
                                    DropdownMenuItem(
                                        text = { Text("Delete", color = Color(0xFFFF453A)) },
                                        onClick = {
                                            menu = false
                                            model.removeOwnSticker(sticker.fileName) { mine = it }
                                        },
                                    )
                                }
                            }
                        }
                        if (mine.isEmpty()) {
                            item(key = "note", span = { GridItemSpan(maxLineSpan) }) {
                                Text(
                                    "Import a PNG, GIF, WebP or Lottie file to keep it here for every project.",
                                    fontSize = 13.sp,
                                    color = Color.White.copy(alpha = 0.55f),
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

/** A tab or set name: white and heavier when on. */
@Composable
private fun ShelfTab(label: String, on: Boolean, size: Int, tap: () -> Unit) {
    Text(
        label,
        fontSize = size.sp,
        fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
        color = if (on) Color.White else Color.White.copy(alpha = if (size >= 15) 0.5f else 0.55f),
        maxLines = 1,
        modifier = Modifier
            .clickable(onClick = tap)
            .semantics { selected = on },
    )
}

@Composable
private fun StickerSearch(query: String, change: (String) -> Unit) {
    val keyboard = LocalSoftwareKeyboardController.current
    BasicTextField(
        value = query,
        onValueChange = change,
        singleLine = true,
        textStyle = TextStyle(color = Color.White, fontSize = 13.sp),
        cursorBrush = SolidColor(Palette.accent),
        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
        keyboardActions = KeyboardActions(onSearch = { keyboard?.hide() }),
        modifier = Modifier
            .fillMaxWidth()
            .semantics { contentDescription = "Search stickers" },
        decorationBox = { field ->
            Row(
                Modifier
                    .fillMaxWidth()
                    .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                    .padding(horizontal = 10.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                HugeIcon("search", size = 16.dp, tint = Color.White.copy(alpha = 0.5f))
                Box(Modifier.weight(1f)) {
                    if (query.isEmpty()) {
                        Text("Search stickers", color = Color.White.copy(alpha = 0.4f), fontSize = 13.sp, maxLines = 1)
                    }
                    field()
                }
            }
        },
    )
}

/** A sticker's tile: its poster, with a play mark when it moves. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun StickerTile(
    poster: ImageBitmap?,
    animated: Boolean,
    label: String,
    hold: (() -> Unit)? = null,
    tap: () -> Unit,
) {
    Box(
        Modifier
            .aspectRatio(1f)
            .clip(RoundedCornerShape(8.dp))
            .combinedClickable(onLongClick = hold, onClick = tap)
            .semantics { contentDescription = label },
    ) {
        if (poster != null) {
            Image(poster, contentDescription = null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
        } else {
            Box(Modifier.fillMaxSize().background(Palette.white(0.18)))
        }
        if (animated) {
            Box(
                Modifier
                    .align(Alignment.BottomEnd)
                    .padding(3.dp)
                    .size(14.dp)
                    .background(Color.Black.copy(alpha = 0.5f), CircleShape),
                contentAlignment = Alignment.Center,
            ) { HugeIcon("play", size = 8.dp) }
        }
    }
}

/** A shape's tile, drawn by its name. */
@Composable
private fun ShapeTile(name: String) {
    Canvas(Modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height
        val open = name == "Line" || name == "Arrow"
        val path = Path().apply {
            when (name) {
                "Circle" -> addOval(androidx.compose.ui.geometry.Rect(0f, 0f, w, h))
                "Triangle" -> {
                    moveTo(w / 2, 0f)
                    lineTo(w, h)
                    lineTo(0f, h)
                    close()
                }
                "Parallelogram" -> {
                    moveTo(w * 0.25f, h * 0.2f)
                    lineTo(w, h * 0.2f)
                    lineTo(w * 0.75f, h * 0.8f)
                    lineTo(0f, h * 0.8f)
                    close()
                }
                "Trapezoid" -> {
                    moveTo(w * 0.25f, h * 0.2f)
                    lineTo(w * 0.75f, h * 0.2f)
                    lineTo(w, h * 0.8f)
                    lineTo(0f, h * 0.8f)
                    close()
                }
                "Line" -> {
                    moveTo(0f, h / 2)
                    lineTo(w, h / 2)
                }
                "Arrow" -> {
                    moveTo(0f, h / 2)
                    lineTo(w, h / 2)
                    moveTo(w * 0.65f, h * 0.25f)
                    lineTo(w, h / 2)
                    lineTo(w * 0.65f, h * 0.75f)
                }
                else -> addRect(androidx.compose.ui.geometry.Rect(Offset(0f, h * 0.12f), Offset(w, h * 0.88f)))
            }
        }
        if (!open) drawPath(path, Color.White)
        drawPath(
            path,
            Color.White,
            style = Stroke(width = 3.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round),
        )
    }
}
