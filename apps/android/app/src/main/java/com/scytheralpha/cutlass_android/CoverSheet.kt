package com.scytheralpha.cutlass_android

import android.content.Context
import android.net.Uri
import android.webkit.MimeTypeMap
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.ProjectCover
import uniffi.cutlass_ffi_bindings.clock

fun EditorModel.cover(): ProjectCover? = reading("cover", fallback = null) { it.cover() }

fun EditorModel.setCoverFrame(time: Long) {
    pause()
    edit { it.setCoverFrame(time) }
    say("Cover saved")
}

fun EditorModel.setCoverImage(path: String) {
    edit { it.setCoverImage(path) }
    say("Cover saved")
}

fun EditorModel.clearCover() = edit { it.clearCover() }

private enum class CoverPage(val title: String) { FRAME("Frame"), PICTURE("Picture") }

/**
 * Cover: the frame of the cut the project shows, picked by sliding the
 * playhead, or a picture from the library cut to the canvas. Rust draws
 * the cover file as the desktop does, and export gives it to the movie.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CoverSheet(model: EditorModel, close: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var page by remember { mutableStateOf(CoverPage.FRAME) }
    val cover = model.cover()
    val chooser = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) usePicked(context, model, scope, uri)
    }
    // The Frame page shows the still at the playhead, which the preview no
    // longer reads back while the sheet is closed.
    DisposableEffect(Unit) {
        model.holdStill()
        onDispose { model.releaseStill() }
    }
    val hide: () -> Unit = {
        scope.launch { sheetState.hide() }.invokeOnCompletion {
            if (!sheetState.isVisible) close()
        }
    }
    ModalBottomSheet(
        onDismissRequest = close,
        sheetState = sheetState,
        containerColor = Palette.white(0.08),
        contentColor = Palette.text,
        dragHandle = null,
    ) {
        Column(
            Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Box(Modifier.fillMaxWidth().height(40.dp)) {
                CoverSheetTextButton("Close", Modifier.align(Alignment.CenterStart), action = hide)
                Text(
                    "Cover",
                    color = Palette.text,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 17.sp,
                    modifier = Modifier.align(Alignment.Center),
                )
                if (cover != null) {
                    CoverSheetTextButton(
                        "Remove",
                        Modifier.align(Alignment.CenterEnd),
                        color = Color(1f, 0.27f, 0.23f),
                    ) { model.clearCover() }
                }
            }
            // Where the sheet has less room than the page needs, as on a
            // phone held sideways, the page scrolls, its button last.
            Column(
                Modifier
                    .weight(1f, fill = false)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                CoverPagePicker(page) { page = it }
                when (page) {
                    CoverPage.FRAME -> CoverFramePage(model)
                    CoverPage.PICTURE -> CoverPicturePage(model, cover) {
                        chooser.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    }
                }
            }
        }
    }
}

/** How tall the picture may be: less with the phone sideways, so the bar that slides it shows with it. */
@Composable
private fun coverPictureHeight(): Dp {
    val tall = LocalConfiguration.current.screenHeightDp
    return if (tall < 480) (tall * 0.35f).dp else 300.dp
}

/** The preview at the playhead, a bar to slide it, and Save. */
@Composable
private fun CoverFramePage(model: EditorModel) {
    Column(
        Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Box(
            Modifier
                .heightIn(max = coverPictureHeight())
                .aspectRatio(model.canvasAspect)
                .clip(RoundedCornerShape(8.dp))
                .background(Color.Black),
        ) {
            model.picture?.let {
                Image(it, contentDescription = null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
            }
        }
        Slider(
            value = model.playheadUs.toFloat(),
            onValueChange = { model.seek(it.toLong()) },
            valueRange = 0f..(model.durationUs - 1).coerceAtLeast(1).toFloat(),
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Palette.white(0.3),
            ),
            modifier = Modifier.semantics { contentDescription = "Cover frame" },
        )
        Text(
            clock(model.playheadUs),
            color = Color.White.copy(alpha = 0.6f),
            fontSize = 13.sp,
            style = TextStyle(fontFeatureSettings = "tnum"),
        )
        CoverSheetWideButton("Save this frame") { model.setCoverFrame(model.playheadUs) }
    }
}

/** The cover now, and a button to pick a picture for it. */
@Composable
private fun CoverPicturePage(model: EditorModel, cover: ProjectCover?, choose: () -> Unit) {
    Column(
        Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Box(
            Modifier
                .heightIn(max = coverPictureHeight())
                .aspectRatio(model.canvasAspect)
                .clip(RoundedCornerShape(8.dp))
                .background(Palette.white(0.14)),
            contentAlignment = Alignment.Center,
        ) {
            val image = model.coverImage
            if (cover is ProjectCover.Picture && image != null) {
                Image(image, contentDescription = null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
            } else {
                Text(
                    "A picture from your library, cut to the canvas",
                    color = Color.White.copy(alpha = 0.55f),
                    fontSize = 13.sp,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(16.dp),
                )
            }
        }
        CoverSheetWideButton("Choose a picture", choose)
    }
}

/** Frame and Picture side by side, the chosen one raised, like a segmented picker. */
@Composable
private fun CoverPagePicker(chosen: CoverPage, choose: (CoverPage) -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .height(32.dp)
            .background(Palette.raised, RoundedCornerShape(8.dp))
            .padding(2.dp)
            .selectableGroup(),
    ) {
        for (page in CoverPage.entries) {
            val on = page == chosen
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .clip(RoundedCornerShape(7.dp))
                    .background(if (on) Palette.white(0.36) else Palette.raised)
                    .selectable(selected = on, role = Role.Tab, onClick = { choose(page) }),
                contentAlignment = Alignment.Center,
            ) {
                Text(page.title, color = Palette.text, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            }
        }
    }
}

@Composable
private fun CoverSheetWideButton(title: String, action: () -> Unit) {
    Box(
        Modifier
            .fillMaxWidth()
            .heightIn(min = 40.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(Palette.button)
            .clickable(onClick = action)
            .semantics { role = Role.Button },
        contentAlignment = Alignment.Center,
    ) {
        Text(title, color = Palette.buttonInk, fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
    }
}

@Composable
private fun CoverSheetTextButton(
    title: String,
    modifier: Modifier,
    color: Color = Palette.accent,
    action: () -> Unit,
) {
    Box(
        modifier
            .clip(RoundedCornerShape(6.dp))
            .clickable(onClick = action)
            .padding(horizontal = 6.dp, vertical = 6.dp)
            .semantics { role = Role.Button },
    ) {
        Text(title, color = color, fontSize = 16.sp)
    }
}

/** Copy the picked picture out of the picker and make it the cover. */
private fun usePicked(
    context: Context,
    model: EditorModel,
    scope: kotlinx.coroutines.CoroutineScope,
    uri: Uri,
) {
    scope.launch {
        val copy = withContext(Dispatchers.IO) {
            runCatching {
                // Cleared at the next pick, not after the edit: a queued edit
                // may read the copy after setCoverImage returns.
                val folder = File(context.cacheDir, "cover-pick").apply {
                    deleteRecursively()
                    mkdirs()
                }
                // Rust reads the picture by its extension.
                val type = context.contentResolver.getType(uri)
                val extension = type?.let { MimeTypeMap.getSingleton().getExtensionFromMimeType(it) } ?: "jpg"
                val file = File(folder, "cover.$extension")
                val input = context.contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("The picture could not be read")
                input.use { source -> file.outputStream().use { source.copyTo(it) } }
                file
            }
        }
        copy.onSuccess { file -> model.setCoverImage(file.path) }.onFailure { model.show(it) }
    }
}
