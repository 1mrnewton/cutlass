package com.scytheralpha.cutlass_android

import android.content.Context
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.platform.LocalContext
import java.io.File

/**
 * The pickers the clip tools open: what replaces the selected clip (a
 * photo or video, or a sound file for a sound clip), and the video whose
 * sound the Audio bar takes. Returns the call that opens one.
 */
@Composable
internal fun rememberClipPickers(model: EditorModel): (Pick) -> Unit {
    val context = LocalContext.current
    // The clip Replace was tapped for: another can be selected before the picked file is copied.
    var asked by rememberSaveable { mutableStateOf<String?>(null) }
    val replaceAsked = { uri: Uri? ->
        asked?.let { clip -> model.takePicked(context, uri) { model.replaceMedia(clip, it) } }
        asked = null
    }
    val replace = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { replaceAsked(it) }
    val replaceSound = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { replaceAsked(it) }
    val extract = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        model.takePicked(context, uri) { model.extractSound(it) }
    }
    return { what ->
        if (what == Pick.REPLACE || what == Pick.REPLACE_SOUND) asked = model.selectedClip
        when (what) {
            Pick.REPLACE -> replace.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo),
            )
            Pick.REPLACE_SOUND -> replaceSound.launch("audio/*")
            Pick.EXTRACT_SOUND -> extract.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly),
            )
            else -> Unit
        }
    }
}

/**
 * The pickers a panel opens: a photo or video for a template's place, a
 * sound for its music, and files for your own stickers.
 */
internal class PanelPickers(
    val templatePlace: (clip: String, slot: String) -> Unit,
    val templateMusic: (clip: String) -> Unit,
    val ownStickers: () -> Unit,
)

/** The editor screen's [PanelPickers]; none where a panel is drawn on its own, which then keeps its own. */
internal val LocalPanelPickers = staticCompositionLocalOf<PanelPickers?> { null }

/**
 * [PanelPickers], kept where it is called. The editor screen calls it, not
 * the panels: Android may end the app behind a system picker and start it
 * again with the picked file, and the editor then comes back with no panel
 * open and nothing selected. A picker kept by a panel was not there to
 * hear the file, which was dropped without a word. What was asked for is
 * kept across that too.
 */
@Composable
internal fun rememberPanelPickers(model: EditorModel): PanelPickers {
    val context = LocalContext.current
    var placeClip by rememberSaveable { mutableStateOf<String?>(null) }
    var placeSlot by rememberSaveable { mutableStateOf<String?>(null) }
    var musicClip by rememberSaveable { mutableStateOf<String?>(null) }
    val place = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        val clip = placeClip
        val slot = placeSlot
        placeClip = null
        placeSlot = null
        if (clip != null && slot != null) model.takePicked(context, uri) { model.fillTemplateSlot(clip, slot, it) }
    }
    val music = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        val clip = musicClip
        musicClip = null
        if (clip != null) model.takePicked(context, uri) { model.setTemplateMusic(clip, it) }
    }
    val stickers = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        model.importOwnStickers(context, uris)
    }
    return remember(place, music, stickers) {
        PanelPickers(
            templatePlace = { clip, slot ->
                placeClip = clip
                placeSlot = slot
                place.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo))
            },
            templateMusic = { clip ->
                musicClip = clip
                music.launch("audio/*")
            },
            ownStickers = {
                stickers.launch(arrayOf("image/png", "image/gif", "image/webp", "application/json"))
            },
        )
    }
}

/**
 * Copy the one picked item out, hand the copy to `use`, then drop what is
 * left of it. It counts as an import until `use`'s edit has answered, and
 * goes on when the panel that picked closes.
 */
internal fun EditorModel.takePicked(context: Context, uri: Uri?, use: (File) -> Unit) {
    if (uri == null) return
    importing {
        copyPicked(context, uri).onSuccess { file ->
            use(file)
            // The edit moves the copy into the project: drop its folder after.
            afterEdits { file.parentFile?.deleteRecursively() }
        }.onFailure { show(it) }
        sent()
    }
}
