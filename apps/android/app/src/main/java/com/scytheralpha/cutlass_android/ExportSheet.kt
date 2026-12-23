package com.scytheralpha.cutlass_android

import android.Manifest
import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.MediaScannerConnection
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.RequiresApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SheetValue
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.AiModelKind
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.ExportOptions
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.ExportQuality
import uniffi.cutlass_ffi_bindings.exportRates
import uniffi.cutlass_ffi_bindings.aiModelQuestion
import uniffi.cutlass_ffi_bindings.aiModelReady
import uniffi.cutlass_ffi_bindings.downloadAiModel
import uniffi.cutlass_ffi_bindings.exportSides

/**
 * Export the whole cut as an MP4 and save it to the shared Movies folder.
 *
 * Rust draws, encodes and writes the file; this sheet picks the size,
 * shows the frames done, stops it on request, and hands the finished file
 * to Movies or the share sheet. The file is written in the cache folder
 * and removed when the sheet closes.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ExportSheet(model: EditorModel, name: String, onDismiss: () -> Unit) =
    ExportSheet(model, name, RustExportSounds, onDismiss)

/** The sheet over `sounds`: Rust's in the app, a stand-in in the device tests. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun ExportSheet(model: EditorModel, name: String, sounds: ExportSounds, onDismiss: () -> Unit) {
    // The activity's context, for the share chooser and the permission prompt.
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val sides = remember { exportSides() }
    val rates = remember { exportRates() }
    val folder = remember { File(context.cacheDir, "exports") }
    val exportRun = remember { ExportSheetRun() }
    var side by remember { mutableStateOf(1080u) }
    // Frames a second; 0 keeps the project's own.
    var rate by remember { mutableStateOf(0u) }
    var quality by remember { mutableStateOf(ExportQuality.RECOMMENDED) }
    var phase by remember { mutableStateOf<ExportSheetPhase>(ExportSheetPhase.Choosing) }
    // The voice model's download question, while it is asked.
    var question by remember { mutableStateOf<String?>(null) }
    val busy = phase is ExportSheetPhase.Cleaning || phase is ExportSheetPhase.Writing ||
        phase is ExportSheetPhase.Saving
    val busyNow = rememberUpdatedState(busy)
    val sheetState = rememberModalBottomSheetState(
        skipPartiallyExpanded = true,
        confirmValueChange = remember<(SheetValue) -> Boolean> {
            { it != SheetValue.Hidden || !busyNow.value }
        },
    )
    val permission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        exportRun.permission?.complete(granted)
        exportRun.permission = null
    }

    // The export's progress notification. The export runs either way.
    val notify = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}

    // The screen stays on from the tap on Export to the movie's end: the
    // sounds can take minutes to clean before the first frame is written.
    val view = LocalView.current
    DisposableEffect(view, busy) {
        if (busy) view.keepScreenOn = true
        onDispose { if (busy) view.keepScreenOn = false }
    }

    DisposableEffect(Unit) {
        onDispose {
            exportRun.closed = true
            val listener = exportRun.listener
            exportRun.cleaner?.stop()
            // Gone while the sounds were still cleaned: no movie is being
            // written, so the editor goes back now.
            if (listener == null && exportRun.editor != null) {
                exportRun.editor = null
                ExportService.end(context)
                model.endExport()
            }
            if (listener != null) listener.stop() else removeExportFolder(folder)
        }
    }

    val close: () -> Unit = {
        scope.launch { sheetState.hide() }.invokeOnCompletion {
            if (!sheetState.isVisible) onDismiss()
        }
    }

    /** Ask for storage access on Android 9, where Movies is a plain folder. */
    suspend fun askStorage(): Boolean {
        val waiter = CompletableDeferred<Boolean>()
        exportRun.permission = waiter
        permission.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        return waiter.await()
    }

    /** Write the movie off the main thread, then save it to Movies. */
    fun write(editor: Editor) {
        val file = exportFileNamed(folder, name)
        val options = ExportOptions(shortSide = side, frameRate = rate, quality = quality)
        phase = ExportSheetPhase.Writing(0.0)
        val listener = ExportSheetListener { share ->
            ExportService.progress(context, share)
            scope.launch {
                if (phase is ExportSheetPhase.Writing) phase = ExportSheetPhase.Writing(share)
            }
        }
        exportRun.listener = listener
        scope.launch {
            // The service, and the processor it keeps awake, are held until
            // the movie is in Movies: that copy is as long as the file is.
            try {
                // The export holds the editor until it returns, even when the
                // sheet goes away; only then is the editor handed back.
                val written = try {
                    withContext(Dispatchers.Default) {
                        runCatching { editor.exportWith(file.path, options, listener) }
                    }
                } finally {
                    exportRun.editor = null
                    model.endExport()
                    exportRun.listener = null
                    if (exportRun.closed) removeExportFolder(folder)
                }
                val error = written.exceptionOrNull()
                phase = if (error == null) {
                    phase = ExportSheetPhase.Saving
                    val saved = saveExportToMovies(context, file) { askStorage() }
                    ExportSheetPhase.Finished(file, saved)
                } else if (listener.stopped) {
                    ExportSheetPhase.Choosing
                } else {
                    ExportSheetPhase.Failed(error.message ?: error.toString())
                }
            } finally {
                ExportService.end(context)
            }
        }
    }

    /** Hand the editor back without a movie, and show `next`. */
    fun giveBack(next: ExportSheetPhase) {
        exportRun.editor = null
        exportRun.cleaner = null
        ExportService.end(context)
        model.endExport()
        phase = next
    }

    /** Stop in the notification: the frames, the cleaning, or the question, whichever the export is at. */
    fun stopRun() {
        val listener = exportRun.listener
        val cleaner = exportRun.cleaner
        when {
            listener != null -> listener.stop()
            cleaner != null -> cleaner.stop()
            question != null -> {
                question = null
                giveBack(ExportSheetPhase.Choosing)
            }
        }
    }

    /**
     * Download the voice model when asked to, make the cleaned sounds the
     * project lacks, then write the movie. A clip with Reduce noise or
     * Enhance voice on must not go out playing its file uncleaned, and
     * Rust refuses to write such a movie.
     */
    fun clean(download: Boolean) {
        question = null
        val editor = exportRun.editor ?: return
        phase = ExportSheetPhase.Cleaning(if (download) "Downloading the model" else "Cleaning sound", if (download) 0.0 else null)
        val cleaner = ExportSheetCleaner { step, share ->
            scope.launch {
                val now = phase as? ExportSheetPhase.Cleaning ?: return@launch
                // The download names no steps of its own.
                phase = ExportSheetPhase.Cleaning(
                    if (download) now.step else step ?: now.step,
                    if (step == null) share ?: now.share else null,
                )
            }
        }
        exportRun.cleaner = cleaner
        val root = Places.root
        scope.launch {
            val made = withContext(Dispatchers.Default) {
                runCatching {
                    if (download) sounds.download(root, cleaner) else sounds.clean(editor, cleaner)
                }
            }
            exportRun.cleaner = null
            val error = made.exceptionOrNull()
            when {
                error == null && download -> clean(download = false)
                error == null -> write(editor)
                cleaner.stopped -> giveBack(ExportSheetPhase.Choosing)
                else -> giveBack(ExportSheetPhase.Failed(error.rustError.message ?: error.toString()))
            }
        }
    }

    /** Take the editor for the export and see whether cleaned sounds are missing: make them first, or go straight to the frames. */
    fun start() {
        // The sweep after an edit gives way: this one makes what is left.
        if (model.ai?.tool == AI_SWEEP) model.stopAI()
        val editor = model.beginExport()
        if (editor == null) {
            close()
            return
        }
        exportRun.editor = editor
        removeExportFolder(folder)
        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notify.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        // The service starts here, at the tap, while the app is in front,
        // and holds the app up through the cleaning too. Started when the
        // cleaning ended, it was refused whenever the screen had slept or
        // the app had left the front by then, and that ended the app.
        ExportService.begin(context, name) { stopRun() }
        phase = ExportSheetPhase.Cleaning("Checking the sound", null)
        scope.launch {
            val due = withContext(Dispatchers.Default) { runCatching { sounds.due(editor) }.getOrDefault(0u) }
            when {
                due == 0u -> write(editor)
                sounds.ready(Places.root) -> clean(download = false)
                else -> question = sounds.question()
            }
        }
    }

    // Without the model the sounds cannot be made, and the movie does not
    // go out uncleaned: back to the choices.
    question?.let { asked ->
        val decline = {
            question = null
            giveBack(ExportSheetPhase.Choosing)
        }
        AlertDialog(
            onDismissRequest = decline,
            containerColor = Palette.panel,
            titleContentColor = Palette.text,
            textContentColor = Palette.muted,
            title = { Text("Download the model?") },
            text = { Text(asked) },
            confirmButton = {
                TextButton(onClick = { clean(download = true) }) { Text("Download", color = Palette.accent) }
            },
            dismissButton = {
                TextButton(onClick = decline) { Text("Not now", color = Palette.text) }
            },
        )
    }

    ModalBottomSheet(
        onDismissRequest = { if (!busyNow.value) onDismiss() },
        sheetState = sheetState,
        sheetGesturesEnabled = !busy,
        containerColor = Palette.panel,
        contentColor = Palette.text,
        dragHandle = null,
    ) {
        // The sheet's own back handling hides it; while busy, back does nothing.
        BackHandler(enabled = busy) {}
        ExportSheetBody(busy = busy, close = close) {
            when (val now = phase) {
                ExportSheetPhase.Choosing -> ExportSheetChoosing(
                    model,
                    sides = sides,
                    side = side,
                    chooseSide = { side = it },
                    rates = rates,
                    rate = rate,
                    chooseRate = { rate = it },
                    quality = quality,
                    chooseQuality = { quality = it },
                    start = { start() },
                )
                is ExportSheetPhase.Cleaning -> ExportSheetCleaning(
                    step = now.step,
                    share = now.share,
                    stop = exportRun.cleaner?.let { cleaner -> { cleaner.stop() } },
                )
                is ExportSheetPhase.Writing -> ExportSheetWriting(
                    share = now.share,
                    saving = false,
                    stop = { exportRun.listener?.stop() },
                )
                ExportSheetPhase.Saving -> ExportSheetWriting(share = 1.0, saving = true, stop = {})
                is ExportSheetPhase.Finished -> ExportSheetFinished(
                    saved = now.saved,
                    share = {
                        runCatching { shareExportedMovie(context, now.file) }
                            .onFailure { model.show(it) }
                    },
                    done = close,
                )
                is ExportSheetPhase.Failed -> ExportSheetFailed(
                    message = now.message,
                    retry = { phase = ExportSheetPhase.Choosing },
                )
            }
        }
    }
}

/**
 * What the sheet holds: the grip, the title and the phase's rows. The rows
 * scroll when they are taller than the sheet can be, as they are with the
 * phone sideways or with large text, so the last row (the Export button)
 * can always be reached.
 */
@Composable
internal fun ExportSheetBody(busy: Boolean, close: () -> Unit, rows: @Composable () -> Unit) {
    Box(
        Modifier
            .fillMaxWidth()
            // As tall as the choices need, never under the progress's height.
            .heightIn(min = 280.dp),
    ) {
        Column(
            Modifier
                .fillMaxWidth()
                // The rows scroll under the title's line, not over the grip.
                .padding(top = 16.dp)
                .verticalScroll(rememberScrollState())
                .padding(start = 20.dp, end = 20.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            ExportSheetHeader(busy = busy, close = close)
            rows()
        }
        if (!busy) {
            Box(
                Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 5.dp)
                    .size(width = 36.dp, height = 5.dp)
                    .background(Palette.white(0.35), CircleShape),
            )
        }
    }
}

/**
 * The sound work an export waits for before its first frame: the cleaned
 * sounds of clips with Reduce noise or Enhance voice on, and the voice
 * model they need. The device tests stand in for it, as the real one needs
 * the model's download.
 */
internal interface ExportSounds {
    /** How many clips still lack their cleaned sound. */
    fun due(editor: Editor): UInt

    /** Whether the voice model is on the phone. */
    fun ready(root: String): Boolean

    /** What to ask before the model's download. */
    fun question(): String

    fun download(root: String, progress: AiProgress)

    /** Make the cleaned sounds [due] counts. */
    fun clean(editor: Editor, progress: AiProgress)
}

internal object RustExportSounds : ExportSounds {
    override fun due(editor: Editor): UInt = editor.voiceSweepDue(true)

    override fun ready(root: String): Boolean = aiModelReady(root, AiModelKind.VOICE)

    override fun question(): String = aiModelQuestion(AiModelKind.VOICE)

    override fun download(root: String, progress: AiProgress) {
        downloadAiModel(root, AiModelKind.VOICE, progress)
    }

    override fun clean(editor: Editor, progress: AiProgress) {
        editor.sweepVoices(true, progress)
    }
}

private sealed interface ExportSheetPhase {
    data object Choosing : ExportSheetPhase

    /** Cleaned sounds are made first: the step, and its share once known. */
    data class Cleaning(val step: String, val share: Double?) : ExportSheetPhase

    /** The share of the frames written, 0 to 1. */
    data class Writing(val share: Double) : ExportSheetPhase

    data object Saving : ExportSheetPhase

    /** The file, and whether Movies took it. */
    data class Finished(val file: File, val saved: ExportSheetSave) : ExportSheetPhase

    data class Failed(val message: String) : ExportSheetPhase
}

/** How saving to Movies went. */
private enum class ExportSheetSave { Saved, Denied, Failed }

/** What the running export and the permission prompt leave behind for the sheet. */
private class ExportSheetRun {
    var listener: ExportSheetListener? = null

    /** The editor while the sheet holds it for an export. */
    var editor: Editor? = null

    /** Hears the sounds cleaned before the frames, and keeps their Stop. */
    var cleaner: ExportSheetCleaner? = null

    /** The sheet has left the screen. */
    var closed = false
    var permission: CompletableDeferred<Boolean>? = null
}

@Composable
private fun ExportSheetHeader(busy: Boolean, close: () -> Unit) {
    Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
        Text("Export", color = Palette.text, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
        if (!busy) {
            Box(
                Modifier
                    .align(Alignment.CenterEnd)
                    .size(width = 40.dp, height = 32.dp)
                    .clickable(onClick = close)
                    .semantics {
                        contentDescription = "Close"
                        role = Role.Button
                    },
                contentAlignment = Alignment.Center,
            ) { HugeIcon("close", size = 20.dp, tint = Palette.text) }
        }
    }
}

@Composable
internal fun ExportSheetChoosing(
    model: EditorModel,
    sides: List<UInt>,
    side: UInt,
    chooseSide: (UInt) -> Unit,
    rates: List<UInt>,
    rate: UInt,
    chooseRate: (UInt) -> Unit,
    quality: ExportQuality,
    chooseQuality: (ExportQuality) -> Unit,
    start: () -> Unit,
) {
    Column(
        Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(20.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        ExportOption("Resolution") {
            ExportSegments(sides.map { it to exportSideLabel(it) }, side, chooseSide)
        }
        ExportOption("Frame rate") {
            ExportSegments(listOf(0u to "Auto") + rates.map { it to "$it" }, rate, chooseRate)
        }
        ExportOption("Quality") {
            ExportSegments(
                listOf(
                    ExportQuality.LOWER to "Lower",
                    ExportQuality.RECOMMENDED to "Recommended",
                    ExportQuality.HIGHER to "Higher",
                ),
                quality,
                chooseQuality,
            )
        }
        MasteringRows(model)
        Text("H.264 and AAC, saved to Movies", color = Palette.muted, fontSize = 13.sp)
        ExportWideButton("Export", start)
    }
}

/** A labelled segmented picker. */
@Composable
private fun ExportOption(title: String, picker: @Composable () -> Unit) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(title, color = Palette.muted, fontSize = 13.sp)
        picker()
    }
}

/**
 * The choices side by side, the chosen one raised, like a segmented picker;
 * in rows where large text leaves no room for them all in one.
 */
@Composable
internal fun <T> ExportSegments(choices: List<Pair<T, String>>, chosen: T, choose: (T) -> Unit) {
    val measurer = rememberTextMeasurer()
    val style = LocalTextStyle.current.copy(fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val room = constraints.maxWidth - with(LocalDensity.current) { 4.dp.roundToPx() }
        val widest = choices.maxOfOrNull { (_, label) ->
            measurer.measure(label, style, maxLines = 1, softWrap = false).size.width
        } ?: 0
        val across = choicesAcross(choices.size, widest, room)
        Column(
            Modifier
                .fillMaxWidth()
                .background(Palette.raised, RoundedCornerShape(16.dp))
                .padding(2.dp)
                .selectableGroup(),
        ) {
            for (row in choices.chunked(across)) {
                Row(Modifier.fillMaxWidth()) {
                    for ((choice, label) in row) {
                        val on = choice == chosen
                        Box(
                            Modifier
                                .weight(1f)
                                .heightIn(min = 28.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .background(if (on) Palette.white(0.36) else Palette.raised)
                                .selectable(selected = on, role = Role.Tab, onClick = { choose(choice) }),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                label,
                                color = Palette.text,
                                fontSize = 13.sp,
                                fontWeight = if (on) FontWeight.SemiBold else FontWeight.Medium,
                                maxLines = 1,
                            )
                        }
                    }
                    if (row.size < across) Spacer(Modifier.weight((across - row.size).toFloat()))
                }
            }
        }
    }
}

@Composable
private fun ExportSheetWriting(share: Double, saving: Boolean, stop: () -> Unit) {
    Column(
        Modifier
            .fillMaxWidth()
            .padding(top = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(4.dp)
                .clip(CircleShape)
                .background(Palette.raised),
        ) {
            Box(
                Modifier
                    .fillMaxWidth(share.toFloat().coerceIn(0f, 1f))
                    .fillMaxHeight()
                    .background(Palette.accent),
            )
        }
        Text(
            if (saving) "Saving to Movies" else "${(share * 100).toInt()}%",
            color = Palette.muted,
            fontSize = 13.sp,
            style = TextStyle(fontFeatureSettings = "tnum"),
        )
        if (!saving) {
            Text(
                "Stop",
                color = Palette.text,
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier
                    .padding(top = 8.dp)
                    .clickable(onClick = stop)
                    .semantics { role = Role.Button },
            )
        }
    }
}

/** The sounds cleaned before the frames: the step, its share once known, and a Stop once it can stop. */
@Composable
private fun ExportSheetCleaning(step: String, share: Double?, stop: (() -> Unit)?) {
    Column(
        Modifier
            .fillMaxWidth()
            .padding(top = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Box(
            Modifier
                .fillMaxWidth()
                .height(4.dp)
                .clip(CircleShape)
                .background(Palette.raised),
        ) {
            Box(
                Modifier
                    .fillMaxWidth((share ?: 0.0).toFloat().coerceIn(0f, 1f))
                    .fillMaxHeight()
                    .background(Palette.accent),
            )
        }
        Text(
            if (share == null) "$step…" else "$step ${(share * 100).toInt()}%",
            color = Palette.muted,
            fontSize = 13.sp,
            style = TextStyle(fontFeatureSettings = "tnum"),
        )
        if (stop != null) {
            Text(
                "Stop",
                color = Palette.text,
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier
                    .padding(top = 8.dp)
                    .clickable(onClick = stop)
                    .semantics { role = Role.Button },
            )
        }
    }
}

@Composable
private fun ExportSheetFinished(saved: ExportSheetSave, share: () -> Unit, done: () -> Unit) {
    Column(
        Modifier
            .fillMaxWidth()
            .padding(top = 8.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            HugeIcon(
                "saved",
                size = 20.dp,
                tint = if (saved == ExportSheetSave.Saved) Palette.accent else Palette.muted,
            )
            Text(
                when (saved) {
                    ExportSheetSave.Saved -> "Saved to Movies"
                    ExportSheetSave.Denied -> "Storage access is off. Share the movie instead."
                    ExportSheetSave.Failed -> "The movie could not be saved. Share it instead."
                },
                color = Palette.text,
                fontSize = 15.sp,
                textAlign = TextAlign.Center,
            )
        }
        Row(
            Modifier
                .clickable(onClick = share)
                .semantics { role = Role.Button },
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            HugeIcon("share", size = 18.dp, tint = Palette.text)
            Text("Share", color = Palette.text, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
        }
        ExportWideButton("Done", done)
    }
}

@Composable
private fun ExportSheetFailed(message: String, retry: () -> Unit) {
    Column(
        Modifier
            .fillMaxWidth()
            .padding(top = 8.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(message, color = Palette.muted, fontSize = 15.sp, textAlign = TextAlign.Center)
        ExportWideButton("Try again", retry)
    }
}

@Composable
private fun ExportWideButton(title: String, action: () -> Unit) {
    Box(
        Modifier
            .fillMaxWidth()
            .heightIn(min = 46.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(Palette.button)
            .clickable(onClick = action)
            .semantics { role = Role.Button },
        contentAlignment = Alignment.Center,
    ) {
        Text(title, color = Palette.buttonInk, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
    }
}

private fun exportSideLabel(side: UInt): String = if (side >= 2160u) "4K" else "${side}p"

private fun removeExportFolder(folder: File) {
    folder.deleteRecursively()
}

/** A file in `folder` named after the project. */
private fun exportFileNamed(folder: File, name: String): File {
    val kept = name.filter { it.isLetterOrDigit() || it == ' ' || it == '-' }.trim()
    folder.mkdirs()
    return File(folder, (kept.ifEmpty { "Cutlass" }) + ".mp4")
}

/**
 * Hears Rust's progress on the editor's thread. Reports only whole
 * percents, so the main thread is not woken for every frame.
 */
/**
 * Hears the voice model's download or the cleaning on Rust's threads: a
 * step's name, or the share done. A stop is kept here for Rust to read.
 */
private class ExportSheetCleaner(private val report: (String?, Double?) -> Unit) : AiProgress {
    private val stopping = AtomicBoolean(false)

    @Volatile private var shown = -1f

    val stopped: Boolean get() = stopping.get()

    fun stop() {
        stopping.set(true)
    }

    override fun stage(text: String) {
        shown = -1f
        report(text, null)
    }

    override fun fraction(done: Float): Boolean {
        if (done - shown >= 0.01f || done >= 1f) {
            shown = done
            report(null, done.toDouble())
        }
        return !stopping.get()
    }
}

private class ExportSheetListener(private val report: (Double) -> Unit) : ExportProgress {
    private val stopping = AtomicBoolean(false)
    private val percent = AtomicInteger(-1)

    val stopped: Boolean get() = stopping.get()

    fun stop() {
        stopping.set(true)
    }

    override fun progress(done: ULong, total: ULong): Boolean {
        val share = if (total == 0uL) 1.0 else done.toDouble() / total.toDouble()
        val whole = (share * 100).toInt()
        if (percent.getAndSet(whole) != whole) report(share)
        return !stopping.get()
    }
}

/**
 * Add the movie to Movies/Cutlass. Android 10 and later take it through
 * MediaStore without asking; Android 9 asks for storage access first and
 * writes the folder itself.
 */
private suspend fun saveExportToMovies(
    context: Context,
    file: File,
    askStorage: suspend () -> Boolean,
): ExportSheetSave {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        return withContext(Dispatchers.IO) { saveExportToMediaStore(context, file) }
    }
    val granted = ContextCompat.checkSelfPermission(
        context,
        Manifest.permission.WRITE_EXTERNAL_STORAGE,
    ) == PackageManager.PERMISSION_GRANTED || askStorage()
    if (!granted) return ExportSheetSave.Denied
    return withContext(Dispatchers.IO) { saveExportToMoviesFolder(context, file) }
}

/** Copy the movie into a pending MediaStore entry, then publish it. */
@RequiresApi(Build.VERSION_CODES.Q)
private fun saveExportToMediaStore(context: Context, file: File): ExportSheetSave {
    val resolver = context.contentResolver
    val values = ContentValues().apply {
        put(MediaStore.Video.Media.DISPLAY_NAME, file.name)
        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
        put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Cutlass")
        put(MediaStore.Video.Media.IS_PENDING, 1)
    }
    val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
    val uri = try {
        resolver.insert(collection, values)
    } catch (error: Exception) {
        Log.e("cutlass", "movies refused the movie: ${error.message}")
        null
    } ?: return ExportSheetSave.Failed
    return try {
        val sink = resolver.openOutputStream(uri) ?: error("no stream for $uri")
        sink.use { out -> file.inputStream().use { it.copyTo(out) } }
        val published = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
        resolver.update(uri, published, null, null)
        ExportSheetSave.Saved
    } catch (error: Exception) {
        Log.e("cutlass", "movies refused the movie: ${error.message}")
        runCatching { resolver.delete(uri, null, null) }
        ExportSheetSave.Failed
    }
}

/** Copy the movie into the Movies/Cutlass folder under a free name and have it scanned. */
private fun saveExportToMoviesFolder(context: Context, file: File): ExportSheetSave = try {
    @Suppress("DEPRECATION")
    val movies = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES)
    val folder = File(movies, "Cutlass").apply { mkdirs() }
    var target = File(folder, file.name)
    var count = 2
    while (target.exists()) {
        target = File(folder, "${file.nameWithoutExtension} $count.${file.extension}")
        count += 1
    }
    file.copyTo(target)
    MediaScannerConnection.scanFile(context, arrayOf(target.path), arrayOf("video/mp4"), null)
    ExportSheetSave.Saved
} catch (error: Exception) {
    Log.e("cutlass", "movies refused the movie: ${error.message}")
    ExportSheetSave.Failed
}

/** Offer the movie to other apps through the system share sheet. */
private fun shareExportedMovie(context: Context, file: File) {
    val uri = FileProvider.getUriForFile(context, context.packageName + ".files", file)
    val send = Intent(Intent.ACTION_SEND).apply {
        type = "video/mp4"
        putExtra(Intent.EXTRA_STREAM, uri)
        clipData = ClipData.newRawUri(file.name, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(send, null))
}
