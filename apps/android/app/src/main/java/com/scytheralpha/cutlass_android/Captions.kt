package com.scytheralpha.cutlass_android

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.SpeechStage

/** Bring in an SRT or LRC file as captions; Rust reads it by its name and words. */
fun EditorModel.importCaptions(context: Context, uri: Uri) {
    captionScope.launch {
        val read = withContext(Dispatchers.IO) {
            runCatching {
                val name = context.contentResolver
                    .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                    ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
                    ?: "captions.srt"
                val text = context.contentResolver.openInputStream(uri)?.use { it.readBytes().toString(Charsets.UTF_8) }
                    ?: throw IllegalStateException("The file could not be read")
                name to text
            }
        }
        read.onSuccess { (name, text) -> edit { it.importSubtitles(name, text) } }.onFailure { show(it) }
    }
}

private val captionScope = MainScope()

/**
 * Hear the speech in a clip, or bring in an SRT or LRC file: the question
 * the Captions tool asks first.
 */
@Composable
fun CaptionsChooser(model: EditorModel, open: Boolean, close: () -> Unit) {
    val context = LocalContext.current
    val files = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) model.importCaptions(context, uri)
    }
    var choosingModel by remember { mutableStateOf(false) }
    if (!open) return
    if (choosingModel) return SpeechModelDialog { choosingModel = false }
    AlertDialog(
        onDismissRequest = close,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text("Captions") },
        text = { Text("Hear the speech in a clip, or bring in an SRT or LRC file.") },
        confirmButton = {
            Column(horizontalAlignment = Alignment.End) {
                TextButton(onClick = {
                    close()
                    model.captions()
                }) { Text("Auto captions", color = Palette.accent) }
                TextButton(onClick = { choosingModel = true }) {
                    Text("Speech model: ${chosenSpeechModel().short}", color = Palette.accent)
                }
                TextButton(onClick = {
                    close()
                    // Subtitle files come under many types; Rust checks the name and words.
                    files.launch(arrayOf("application/x-subrip", "text/*", "application/octet-stream"))
                }) { Text("Import captions", color = Palette.accent) }
                TextButton(onClick = close) { Text("Cancel", color = Palette.text) }
            }
        },
    )
}

/** Rust's question before the speech model's download, with its size. */
@Composable
fun SpeechModelQuestion(model: EditorModel) {
    AlertDialog(
        onDismissRequest = model::declineSpeechModel,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text("Download the speech model?") },
        text = { Text(model.speechQuestion) },
        confirmButton = {
            TextButton(onClick = model::acceptSpeechModel) { Text("Download", color = Palette.accent) }
        },
        dismissButton = {
            TextButton(onClick = model::declineSpeechModel) { Text("Not now", color = Palette.text) }
        },
    )
}

/** The step in words. */
private val SpeechStage.words: String
    get() = when (this) {
        SpeechStage.DOWNLOADING -> "Downloading the speech model"
        SpeechStage.PREPARING -> "Preparing the speech model"
        SpeechStage.LOADING -> "Loading the speech model"
        SpeechStage.READYING_ON_DEVICE -> "Getting the speech model ready on this device, the first time only"
        SpeechStage.LISTENING -> "Listening for speech"
    }

/**
 * What hearing speech is doing, with the download's share and a Stop
 * while it downloads, in a white capsule at the top. The screen stays on
 * meanwhile.
 */
@Composable
fun SpeechBanner(model: EditorModel, modifier: Modifier = Modifier) {
    val work = model.speech
    Spoken(work?.stage?.words, modifier) {
        AnimatedVisibility(
            visible = work != null,
            enter = slideInVertically { -it } + fadeIn(),
            exit = slideOutVertically { -it } + fadeOut(),
        ) {
            val shown = work ?: return@AnimatedVisibility
            val view = LocalView.current
            DisposableEffect(view) {
                view.keepScreenOn = true
                onDispose { view.keepScreenOn = false }
            }
            val downloading = shown.stage == SpeechStage.DOWNLOADING
            Row(
                Modifier
                    .padding(top = 8.dp)
                    // Read as one, as iOS combines it; Stop stays its own button.
                    .semantics(mergeDescendants = true) {}
                    .background(Color.White, CircleShape)
                    .padding(horizontal = 14.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CircularProgressIndicator(color = Color.Black, strokeWidth = 2.dp, modifier = Modifier.size(16.dp))
                // Measured after Stop, so long or large words never take its room.
                Column(Modifier.weight(1f, fill = false), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        shown.stage.words,
                        color = Color.Black,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.shareOnly(shown.fraction?.toDouble().takeIf { downloading }),
                    )
                    val share = shown.fraction
                    if (downloading && share != null) {
                        Box(
                            Modifier
                                .padding(vertical = 3.dp)
                                .width(140.dp)
                                .height(4.dp)
                                .background(Color.Black.copy(alpha = 0.12f), CircleShape),
                        ) {
                            Box(
                                Modifier
                                    .fillMaxWidth(share.coerceIn(0f, 1f))
                                    .fillMaxHeight()
                                    .background(Color.Black, CircleShape),
                            )
                        }
                    }
                }
                if (downloading) {
                    Text(
                        "Stop",
                        color = Color.Black,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clickable(onClick = model::stopSpeech)
                            .semantics { role = Role.Button },
                    )
                }
            }
        }
    }
}
