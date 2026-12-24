package com.scytheralpha.cutlass_android

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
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
import java.io.File
import java.text.BreakIterator
import java.util.Locale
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
 * and removed once Movies has it, or when the sheet closes; one Movies did
 * not take is kept a day once it is shared.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ExportSheet(model: EditorModel, name: String, onDismiss: () -> Unit) =
    ExportSheet(model, name, RustExportSounds, onDismiss = onDismiss)

/** The sheet over `sounds` and `save`: Rust's and Movies in the app, stand-ins in the device tests. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun ExportSheet(
    model: EditorModel,
    name: String,
    sounds: ExportSounds,
    save: suspend (Context, File, suspend () -> Boolean) -> ExportSheetSave = ::saveExportToMovies,
    onDismiss: () -> Unit,
) {
    // The activity's context, for the share chooser and the permission prompt.
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val sides = remember { exportSides() }
    val rates = remember { exportRates() }
    val folder = remember { ExportFolders.writing(context.cacheDir) }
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
    // Not while only the model's question waits: nothing runs then, and a
    // phone put down with it unanswered would stay lit until someone came.
    KeepScreenOn(busy && question == null)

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
                    val saved = save(context, file) { askStorage() }
                    // Movies has it, so one here only takes room.
                    if (saved is ExportSheetSave.Saved) removeExportFolder(folder)
                    if (saved is ExportSheetSave.Saved || file.exists()) {
                        ExportSheetPhase.Finished(file, saved)
                    } else {
                        ExportSheetPhase.Failed("The movie could not be saved. Free some space on the phone and export it again.")
                    }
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

    /** Stop in the notification: the frames, the cleaning, or the sound check, whichever the export is at. */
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
            // The sound check cannot be cut short; its answer is dropped.
            else -> exportRun.stopAsked = true
        }
    }

    /**
     * Hold the app up for the export. Called only at a tap, while the app
     * is in front: Android refuses the service to an app that is not.
     */
    fun hold() {
        ExportService.begin(context, name) { stopRun() }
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
        exportRun.link = null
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
        exportRun.stopAsked = false
        hold()
        phase = ExportSheetPhase.Cleaning("Checking the sound", null)
        scope.launch {
            val due = withContext(Dispatchers.Default) { runCatching { sounds.due(editor) }.getOrDefault(0u) }
            // The sheet left during the check and gave the editor back.
            if (exportRun.editor !== editor) return@launch
            when {
                exportRun.stopAsked -> giveBack(ExportSheetPhase.Choosing)
                due == 0u -> write(editor)
                sounds.ready(Places.root) -> clean(download = false)
                else -> {
                    // Nothing runs until the question is answered, so nothing
                    // is held for it: a service kept up with no work shows a
                    // progress that never moves and uses up the hours Android
                    // gives one out of sight. The tap on Download takes it again.
                    ExportService.end(context)
                    question = sounds.question()
                }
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
                TextButton(
                    onClick = {
                        hold()
                        clean(download = true)
                    },
                ) { Text("Download", color = Palette.accent) }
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
                        runCatching {
                            val link = exportRun.link ?: linkToShare(context, now.file, now.saved).also { exportRun.link = it }
                            shareExportedMovie(context, now.file.name, link)
                        }.onFailure { model.show(it) }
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

/** What the running export and the permission prompt leave behind for the sheet. */
private class ExportSheetRun {
    var listener: ExportSheetListener? = null

    /** The editor while the sheet holds it for an export. */
    var editor: Editor? = null

    /** Hears the sounds cleaned before the frames, and keeps their Stop. */
    var cleaner: ExportSheetCleaner? = null

    /** The link the finished movie was shared by, for a second tap on Share. */
    var link: Uri? = null

    /** The sheet has left the screen. */
    var closed = false

    /** Stop was tapped in the notification while the sound was checked. */
    var stopAsked = false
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
        // Picked files still being copied in come first: the export takes
        // the editor, and one that arrived meanwhile would be dropped.
        val waits = model.isImporting
        Text(
            if (waits) EXPORT_WAITS else "H.264 and AAC, saved to Movies",
            color = Palette.muted,
            fontSize = 13.sp,
            textAlign = TextAlign.Center,
        )
        ExportWideButton("Export", start, enabled = !waits)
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
                tint = if (saved is ExportSheetSave.Saved) Palette.accent else Palette.muted,
            )
            Text(
                when (saved) {
                    is ExportSheetSave.Saved -> "Saved to Movies"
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
private fun ExportWideButton(title: String, action: () -> Unit, enabled: Boolean = true) {
    Box(
        Modifier
            .fillMaxWidth()
            .heightIn(min = 46.dp)
            .alpha(if (enabled) 1f else 0.4f)
            .clip(RoundedCornerShape(10.dp))
            .background(Palette.button)
            .clickable(enabled = enabled, onClick = action)
            .semantics { role = Role.Button },
        contentAlignment = Alignment.Center,
    ) {
        Text(title, color = Palette.buttonInk, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
    }
}

/** Said where an export is asked for while picked files are still being copied in. */
internal const val EXPORT_WAITS = "Wait for the picked files to come in, then export."

private fun exportSideLabel(side: UInt): String = if (side >= 2160u) "4K" else "${side}p"

private fun removeExportFolder(folder: File) {
    folder.deleteRecursively()
}

/** A file in `folder` named after the project. */
internal fun exportFileNamed(folder: File, name: String): File {
    folder.mkdirs()
    return File(folder, exportStem(name) + ".mp4")
}

/** What a file name may not hold in Android's shared folders. */
private const val NOT_IN_A_NAME = "\"*/:<>?\\|"

/**
 * The most bytes of a movie's name before its ending. Android takes 255 for
 * a whole file name, and puts words of its own before or after it while the
 * movie is written and saved.
 */
private const val STEM_BYTES = 200

/**
 * The movie's file name, without its ending, for a project called `name`:
 * the name as it is written, vowel signs and tone marks with their letters,
 * but for what a file name may not hold. A name too long for a file ends
 * after the last whole letter that fits.
 */
internal fun exportStem(name: String): String {
    val kept = StringBuilder()
    name.codePoints().forEach { letter ->
        val type = Character.getType(letter)
        val broken = type == Character.CONTROL.toInt() || type == Character.SURROGATE.toInt() ||
            type == Character.LINE_SEPARATOR.toInt() || type == Character.PARAGRAPH_SEPARATOR.toInt()
        if (!broken && (letter > 127 || letter.toChar() !in NOT_IN_A_NAME)) kept.appendCodePoint(letter)
    }
    // A name that begins with a dot is a hidden file.
    val whole = kept.trimStart { it == '.' || it.isWhitespace() }.toString()
    val letters = BreakIterator.getCharacterInstance(Locale.ROOT).apply { setText(whole) }
    var end = 0
    while (true) {
        val next = letters.next()
        if (next == BreakIterator.DONE || whole.substring(0, next).toByteArray().size > STEM_BYTES) break
        end = next
    }
    return whole.substring(0, end).trimEnd { it == '.' || it.isWhitespace() }.ifEmpty { "Cutlass" }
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
