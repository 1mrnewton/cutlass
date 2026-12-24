package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.hypot
import kotlin.math.min
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.AiRemoveState
import uniffi.cutlass_ffi_bindings.BodyPart
import uniffi.cutlass_ffi_bindings.CanvasPoint
import uniffi.cutlass_ffi_bindings.CanvasRect
import uniffi.cutlass_ffi_bindings.EditorException
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.FollowState
import uniffi.cutlass_ffi_bindings.JobProgress
import uniffi.cutlass_ffi_bindings.PickFeature
import uniffi.cutlass_ffi_bindings.PickStroke
import uniffi.cutlass_ffi_bindings.PickTap
import uniffi.cutlass_ffi_bindings.PickTarget
import uniffi.cutlass_ffi_bindings.RemoveBgState
import uniffi.cutlass_ffi_bindings.downloadPickModels
import uniffi.cutlass_ffi_bindings.pickFollowMs
import uniffi.cutlass_ffi_bindings.pickModelsQuestion
import uniffi.cutlass_ffi_bindings.pickModelsReady

/** What a finger on the preview does while Remove BG, AI remove or Tracking is open. */
enum class PickFinger {
    /** A tap selects the object under it (MobileSAM) on this frame. */
    SELECT,

    /** A drag paints what to keep or take out. */
    PAINT,

    /** A drag draws the box a track starts from. */
    BOX,

    /** A tap boxes the object under it, for a track. */
    TAP_BOX,
}

/** The models a pick feature waits for, asked about before they download. */
class PicksAsk(val feature: PickFeature, val question: String, val then: () -> Unit)

/** A slow picking job or download: its tool, clip, step and share. */
data class PicksWork(val tool: String, val clip: String, val stage: String, val fraction: Double?)

/**
 * What is being picked on the preview: the taps and strokes on one frame
 * not yet added, or the box a track starts from. Rust keeps the picks
 * added; this is only what the finger has done since.
 */
class PicksState {
    var finger by mutableStateOf<PickFinger?>(null)
    var keep by mutableStateOf(true)
    var smart by mutableStateOf(true)
    var brush by mutableDoubleStateOf(0.35)
    val taps = mutableStateListOf<PickTap>()
    val strokes = mutableStateListOf<PickStroke>()
    var live by mutableStateOf(emptyList<Offset>())
    var at = 0L
    var selecting by mutableStateOf(false)

    /** The clip to select on again once the select under way ends, for the taps made meanwhile. */
    internal var selectAgain: String? = null

    /** The clip the taps cut to what they are on, until that is added or taken off again. */
    internal var cut: String? = null

    /**
     * The clip whose marks an Apply under way has taken. Its cut comes off
     * in the edit that adds them, so the panel closing sends none of its
     * own: an edit while the clip is filled drew the clip as not yet
     * filled, and that picture stayed once it was.
     */
    internal var handed: String? = null

    /** Counts the visits to the picking tools: what a visit left waiting changes nothing in the next. */
    internal var visit = 0
    var lastSelectMs by mutableStateOf<Long?>(null)
    var box by mutableStateOf<CanvasRect?>(null)
    var finding by mutableStateOf(false)
    var ask by mutableStateOf<PicksAsk?>(null)
    /** Whether this phone has been timed following a video, which decides whether Custom removal is offered on one. */
    var followTimed by mutableStateOf(false)
    var work by mutableStateOf<PicksWork?>(null)
    internal var stop: AtomicBoolean? = null

    /** The last job to end: its tool, milliseconds and whether it landed. */
    var took: Triple<String, Long, Boolean>? = null

    val hasPicks: Boolean get() = taps.isNotEmpty() || strokes.isNotEmpty()

    fun reset() {
        finger = null
        keep = true
        taps.clear()
        strokes.clear()
        live = emptyList()
        // A select under way still ends, and takes off what it lands late.
        selectAgain = null
        cut = null
        box = null
        finding = false
        visit += 1
    }
}

/** Picking jobs outlive the panel; they land on the main thread. */
private val picksScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

// Reading

fun EditorModel.removeBgState(clip: String): RemoveBgState? =
    reading("removeBg:$clip", also = picks.followTimed, fallback = null) { it.removeBgState(clip) }

fun EditorModel.aiRemoveState(clip: String): AiRemoveState? =
    reading("aiRemove:$clip", fallback = null) { it.aiRemoveState(clip) }

fun EditorModel.followState(item: String): FollowState? =
    reading("following:$item", fallback = null) { it.following(item) }

/** Read the project again: an edit was made off the queue. */
private fun EditorModel.reload() = edit(save = false) {}

// Models and jobs

/**
 * Times this phone following a video the first time Remove BG opens with the follower here (a few
 * seconds, off the main thread), so Custom is offered only where it can follow one.
 */
suspend fun EditorModel.timeFollowing() {
    if (picks.followTimed) return
    val root = Places.root
    withContext(Dispatchers.Default) { pickFollowMs(root) }
    picks.followTimed = true
}

/** Run `then` once `feature`'s models are on the phone, asking before they download. */
fun EditorModel.withPickModels(feature: PickFeature, then: () -> Unit) {
    val root = Places.root
    if (pickModelsReady(root, feature)) return then()
    val question = pickModelsQuestion(root, feature) ?: return then()
    picks.ask = PicksAsk(feature, question, then)
}

private fun EditorModel.listener(stop: AtomicBoolean): JobProgress {
    val state = picks
    return object : JobProgress {
        @Volatile private var shown = -1f

        override fun fraction(done: Float): Boolean {
            if (done - shown >= 0.005f || done >= 1f) {
                shown = done
                picksScope.launch { state.work?.let { state.work = it.copy(fraction = done.toDouble()) } }
            }
            return !stop.get()
        }
    }
}

/** Download the models asked about, then do what waited for them: after the export, when one has the editor by then. */
fun EditorModel.acceptPickModels() = acceptPickModels(::downloadPickModels)

/** [acceptPickModels] with the download given, for a test. */
internal fun EditorModel.acceptPickModels(download: (String, PickFeature, JobProgress) -> Unit) {
    val ask = picks.ask ?: return
    picks.ask = null
    if (picks.work != null) return say("${picks.work?.tool} is still working")
    val stop = AtomicBoolean(false)
    val state = picks
    state.work = PicksWork("Download", "", "Downloading the models", 0.0)
    state.stop = stop
    val progress = listener(stop)
    val root = Places.root
    picksScope.launch {
        val result = withContext(Dispatchers.Default) {
            runCatching { download(root, ask.feature, progress) }
        }
        state.work = null
        state.stop = null
        result.onSuccess { onceFree(ask.then) }.onFailure {
            if (stop.get()) say("Download stopped. It goes on from here next time.") else show(it)
        }
    }
}

fun EditorModel.declinePickModels() {
    picks.ask = null
}

/**
 * Stop the picking job or download under way. What Remove BG or AI remove
 * was set to is an edit made before the slow part, so it stays, with the
 * clip still to be cut or filled; a stopped track changes nothing.
 */
fun EditorModel.stopPicks() {
    picks.stop?.set(true)
}

/**
 * Run a slow picking job on `clip` once `feature`'s models are in, with its
 * share and a Stop. `done` runs once it is through, `stopped` when Stop
 * ended it.
 */
fun EditorModel.runPicks(
    tool: String,
    clip: String,
    feature: PickFeature,
    done: () -> Unit = {},
    stopped: () -> Unit = {},
    stage: String = "Working",
    begun: () -> Unit = {},
    failed: () -> Unit = {},
    work: (EditorInterface, JobProgress) -> Unit,
) {
    withPickModels(feature) {
        val editor = offMain ?: return@withPickModels
        val state = picks
        if (state.work != null) return@withPickModels say("${state.work?.tool} is still working")
        pause()
        val stop = AtomicBoolean(false)
        state.work = PicksWork(tool, clip, stage, 0.0)
        state.stop = stop
        begun()
        val progress = listener(stop)
        val started = System.nanoTime()
        picksScope.launch {
            val result = withContext(Dispatchers.Default) {
                runCatching {
                    work(editor, progress)
                    saveJob(editor)
                }
            }
            state.work = null
            state.stop = null
            state.took = Triple(tool, (System.nanoTime() - started) / 1_000_000, result.isSuccess)
            result.onSuccess {
                reload()
                done()
            }.onFailure { error ->
                // The edit a job starts from landed without it: save it and
                // read it, or the panel shows Off over a clip that the
                // export refuses as still to be cut.
                edit {}
                val cause = error.rustError
                if (stop.get() || cause is EditorException.Failed && cause.message == "stopped") {
                    stopped()
                } else {
                    failed()
                    show(error)
                }
            }
        }
    }
}

// Remove BG

fun EditorModel.setAutoRemoval(clip: String, on: Boolean) {
    if (on) {
        // A photo is cut by the desktop's model, a video by the lighter
        // portrait one.
        val feature = if (clipState(clip)?.isPhoto == true) PickFeature.AUTO_REMOVAL_PHOTO else PickFeature.AUTO_REMOVAL
        runPicks("Remove BG", clip, feature) { editor, progress ->
            editor.setAutoRemoval(clip, true, progress)
        }
    } else {
        edit { it.clearRemoveBg(clip) }
    }
}

fun EditorModel.setRemoveBgEdge(clip: String, feather: Double, cleanUp: Double) {
    edit { it.setRemoveBgEdge(clip, feather, cleanUp) }
}

fun EditorModel.clearRemoveBg(clip: String) {
    leavePicking()
    edit { it.clearRemoveBg(clip) }
}

// Picking on the preview

fun EditorModel.startPicking(target: PickTarget) {
    val feature = if (target == PickTarget.KEEP) PickFeature.CUSTOM_REMOVAL else PickFeature.AI_REMOVE
    val visit = picks.visit
    withPickModels(feature) {
        // The panel closed while the models came in.
        if (picks.visit != visit) return@withPickModels
        pause()
        picks.cut?.let(::clearPickMarks)
        picks.taps.clear()
        picks.strokes.clear()
        picks.keep = true
        picks.finger = PickFinger.SELECT
    }
}

/** The taps and strokes so far are on another frame: start again. */
private fun EditorModel.pickHere() {
    if (picks.hasPicks && picks.at != playheadUs) {
        picks.taps.clear()
        picks.strokes.clear()
    }
    picks.at = playheadUs
}

/** A tap at canvas `point`: select what is under it with the taps before. */
fun EditorModel.pickTap(clip: String, point: Offset) {
    pickHere()
    picks.taps.add(PickTap(point.x.toDouble(), point.y.toDouble(), picks.keep))
    select(clip)
}

private fun EditorModel.select(clip: String) {
    val editor = offMain ?: return
    val state = picks
    state.cut = clip
    if (state.selecting) {
        state.selectAgain = clip
        return
    }
    val taps = state.taps.toList()
    val at = state.at
    state.selecting = true
    picksScope.launch {
        val result = withContext(Dispatchers.Default) { runCatching { editor.selectByTaps(clip, at, taps) } }
        state.selecting = false
        val again = state.selectAgain
        state.selectAgain = null
        if (state.cut != clip) {
            // Its marks went while the object was being found: what landed
            // after them comes off too, and nothing is said of a miss.
            if (result.isSuccess) onceFree { edit { it.clearPickSelection(clip) } }
        } else {
            result.onSuccess {
                state.lastSelectMs = it.toLong()
                reload()
            }.onFailure { show(it) }
        }
        if (again != null && state.taps.isNotEmpty()) select(again)
    }
}

/** A painted stroke, in canvas pixels. */
fun EditorModel.pickStroke(points: List<Offset>) {
    if (points.size < 2) return
    pickHere()
    picks.strokes.add(
        PickStroke(points.map { CanvasPoint(it.x.toDouble(), it.y.toDouble()) }, picks.brush, picks.keep, picks.smart),
    )
}

fun EditorModel.undoPickMark(clip: String) {
    val state = picks
    when {
        state.finger == PickFinger.PAINT && state.strokes.isNotEmpty() -> state.strokes.removeAt(state.strokes.lastIndex)
        state.taps.isNotEmpty() -> {
            state.taps.removeAt(state.taps.lastIndex)
            if (state.taps.isEmpty()) clearPickMarks(clip) else select(clip)
        }
        state.strokes.isNotEmpty() -> state.strokes.removeAt(state.strokes.lastIndex)
    }
}

/** Forget the taps and strokes not yet added, and the selection shown. */
fun EditorModel.clearPickMarks(clip: String) {
    picks.taps.clear()
    picks.strokes.clear()
    picks.cut = null
    edit { it.clearPickSelection(clip) }
}

/**
 * The picking tool closed, by its check, by Back or for another clip: the
 * marks not added go, and with them the cut the taps put on their clip, so
 * it does not stay cut to what was tapped and no other clip gets the marks.
 */
internal fun EditorModel.leavePicking() {
    // Not for marks an Apply under way has: it takes their cut off itself.
    // Undo or a delete may have taken the clip itself.
    picks.cut?.takeIf { it != picks.handed && onTimeline(it) }?.let(::clearPickMarks)
    picks.reset()
}

private fun EditorModel.onTimeline(clip: String) = lanes.any { lane -> lane.clips.any { it.id == clip } }

/** Add the taps and strokes to Custom removal (`KEEP`) or AI remove (`REMOVE`), and follow them. */
fun EditorModel.applyPicks(clip: String, target: PickTarget) {
    val state = picks
    if (!state.hasPicks) return say("Tap or paint on the preview first")
    val taps = state.taps.toList()
    val strokes = state.strokes.toList()
    val at = state.at
    val keep = target == PickTarget.KEEP
    // Added to the clip, followed or not: Apply again would add them twice.
    // Marks made since on another visit are not these.
    val visit = state.visit
    val added = {
        state.handed = null
        if (state.visit == visit) {
            state.taps.clear()
            state.strokes.clear()
            state.cut = null
            state.finger = null
        }
    }
    // The panel closed while this ran and left the cut to it: when it did
    // not add the marks, or was stopped, the cut is taken off here. It is
    // no edit when the marks were added, which took the cut off.
    val leftCut = {
        if (state.visit != visit && onTimeline(clip)) onceFree { edit { it.clearPickSelection(clip) } }
    }
    runPicks(
        if (keep) "Remove BG" else "AI remove",
        clip,
        if (keep) PickFeature.CUSTOM_REMOVAL else PickFeature.AI_REMOVE,
        done = added,
        stopped = {
            added()
            leftCut()
        },
        // Marks made on another visit while the models came in are not these.
        begun = { if (state.visit == visit) state.handed = clip },
        failed = {
            state.handed = null
            leftCut()
        },
    ) { editor, progress -> editor.addPick(clip, at, target, taps, strokes, progress) }
}

fun EditorModel.removePick(clip: String, target: PickTarget, frameUs: Long) {
    val keep = target == PickTarget.KEEP
    runPicks(if (keep) "Remove BG" else "AI remove", clip, if (keep) PickFeature.CUSTOM_REMOVAL else PickFeature.AI_REMOVE) {
            editor, progress ->
        editor.removePick(clip, target, frameUs, progress)
    }
}

fun EditorModel.makePicked(clip: String, target: PickTarget) {
    val keep = target == PickTarget.KEEP
    runPicks(if (keep) "Remove BG" else "AI remove", clip, if (keep) PickFeature.CUSTOM_REMOVAL else PickFeature.AI_REMOVE) {
            editor, progress ->
        editor.makePicked(clip, progress)
    }
}

// AI remove

fun EditorModel.setAiRemoveGrow(clip: String, grow: Double) {
    runPicks("AI remove", clip, PickFeature.AI_REMOVE) { editor, progress -> editor.setAiRemoveGrow(clip, grow, progress) }
}

fun EditorModel.clearAiRemove(clip: String) {
    leavePicking()
    edit { it.clearAiRemove(clip) }
}

// Tracking

/** Show the box a track for `item` starts with, around where it sits. */
fun EditorModel.startTrackBox(item: String) {
    val at = playheadUs
    val state = picks
    val visit = state.visit
    edit(save = false, then = { rect: CanvasRect? ->
        if (state.visit == visit) {
            state.box = rect
            if (rect != null && state.finger == null) state.finger = PickFinger.BOX
        }
    }) { editor ->
        runCatching { editor.trackStart(item, at) }.onFailure { picksScope.launch { show(it) } }.getOrNull()
    }
}

/** Box the face, body or hand in the video under `item` nearest it. */
fun EditorModel.findTrackPart(item: String, part: BodyPart) {
    withPickModels(PickFeature.TRACKING) {
        val editor = offMain ?: return@withPickModels
        pause()
        val at = playheadUs
        val state = picks
        val visit = state.visit
        state.finding = true
        picksScope.launch {
            val result = withContext(Dispatchers.Default) { runCatching { editor.findTrackPart(item, at, part) } }
            // The panel closed while it was looked for: the next tool gets no box.
            if (state.visit != visit) return@launch
            state.finding = false
            result.onSuccess { rect ->
                if (rect == null) {
                    say("No ${part.name.lowercase()} found in this frame")
                } else {
                    state.box = rect
                    state.finger = PickFinger.BOX
                }
            }.onFailure { show(it) }
        }
    }
}

/** A tap on the preview boxes what to follow, once the tracking models are in. */
fun EditorModel.startTrackTap() {
    val visit = picks.visit
    withPickModels(PickFeature.TRACKING) {
        // The panel closed while the models came in.
        if (picks.visit == visit) picks.finger = PickFinger.TAP_BOX
    }
}

/** Box the object tapped at canvas `point` in the video under `item`. */
fun EditorModel.tapTrackBox(item: String, point: Offset) {
    val editor = offMain ?: return
    val state = picks
    if (state.finding) return
    val at = playheadUs
    val visit = state.visit
    state.finding = true
    picksScope.launch {
        val result = withContext(Dispatchers.Default) {
            runCatching { editor.tapTrackBox(item, at, point.x.toDouble(), point.y.toDouble()) }
        }
        if (state.visit != visit) return@launch
        state.finding = false
        result.onSuccess {
            state.box = it
            state.finger = PickFinger.BOX
        }.onFailure { show(it) }
    }
}

/** Track what the box holds through the video under `item`, and make the item follow it. */
fun EditorModel.trackItem(item: String) {
    val state = picks
    val rect = state.box ?: return say("Draw a box around what to follow")
    val at = playheadUs
    val visit = state.visit
    runPicks("Tracking", item, PickFeature.TRACKING, done = {
        // Ended with another clip being picked on: that one keeps its tool and marks.
        if (state.visit == visit) {
            state.box = null
            state.finger = null
        }
    }) { editor, progress -> editor.trackItem(item, at, rect, progress) }
}

fun EditorModel.stopFollowing(item: String) {
    edit { it.stopFollowing(item) }
}

/** The download question for the models a picking tool waits for. */
@Composable
fun PicksModelQuestion(model: EditorModel) {
    val ask = model.picks.ask ?: return
    AlertDialog(
        onDismissRequest = model::declinePickModels,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text("Download the models?") },
        text = { Text(ask.question) },
        confirmButton = {
            TextButton(onClick = model::acceptPickModels) { Text("Download", color = Palette.accent) }
        },
        dismissButton = {
            TextButton(onClick = model::declinePickModels) { Text("Not now", color = Palette.text) }
        },
    )
}

private fun brushWidth(size: Double, canvas: Pair<Double, Double>, scale: Double): Float =
    maxOf(2 * (0.005 + 0.095 * size) * min(canvas.first, canvas.second) * scale, 2.0).toFloat()

/**
 * Taps, strokes and the track box on the preview, in canvas pixels, laid
 * over the picture as the draw and mask overlays are.
 */
@Composable
fun PicksOverlay(model: EditorModel) {
    val state = model.picks
    BoxWithConstraints(
        Modifier
            .fillMaxSize()
            .semantics { contentDescription = "Picking area" },
    ) {
        val canvas = model.canvasSize ?: (16.0 to 9.0)
        val rect = fitted(canvas, constraints.maxWidth.toFloat(), constraints.maxHeight.toFloat())
        val scale = rect.width / canvas.first
        val fit = rememberUpdatedState(rect to scale)
        Box(
            Modifier
                .fillMaxSize()
                .pointerInput(model) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()
                        val (area, by) = fit.value
                        val toCanvas = { p: Offset -> Offset(((p.x - area.left) / by).toFloat(), ((p.y - area.top) / by).toFloat()) }
                        val finger = state.finger
                        val start = down.position
                        var last = start
                        var points = listOf(toCanvas(start))
                        if (finger == PickFinger.PAINT) state.live = points
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) break
                            if (change.position != change.previousPosition) {
                                last = change.position
                                when (finger) {
                                    PickFinger.PAINT -> {
                                        points = points + toCanvas(last)
                                        state.live = points
                                    }
                                    PickFinger.BOX -> if (hypot(last.x - start.x, last.y - start.y) > 12) {
                                        val from = toCanvas(start)
                                        val to = toCanvas(last)
                                        state.box = CanvasRect(from.x.toDouble(), from.y.toDouble(), to.x.toDouble(), to.y.toDouble())
                                    }
                                    else -> {}
                                }
                            }
                            change.consume()
                        }
                        val clip = model.selectedClip ?: return@awaitEachGesture
                        val moved = hypot(last.x - start.x, last.y - start.y) > 12
                        when (finger) {
                            PickFinger.SELECT -> if (!moved) model.pickTap(clip, toCanvas(start))
                            PickFinger.TAP_BOX -> if (!moved) model.tapTrackBox(clip, toCanvas(start))
                            PickFinger.PAINT -> {
                                if (points.size == 1) points = points + (points[0] + Offset(0.5f, 0f))
                                state.live = emptyList()
                                model.pickStroke(points)
                            }
                            else -> {}
                        }
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            Canvas(Modifier.fillMaxSize()) {
                val toView = { x: Double, y: Double -> Offset((rect.left + x * scale).toFloat(), (rect.top + y * scale).toFloat()) }
                fun line(points: List<Offset>, color: Color, width: Float) {
                    if (points.isEmpty()) return
                    val path = Path().apply {
                        moveTo(points[0].x, points[0].y)
                        for (point in points.drop(1)) lineTo(point.x, point.y)
                    }
                    drawPath(path, color, style = Stroke(width = width, cap = StrokeCap.Round, join = StrokeJoin.Round))
                }
                for (stroke in state.strokes) {
                    line(
                        stroke.points.map { toView(it.x, it.y) },
                        (if (stroke.keep) Color.Green else Color.Red).copy(alpha = 0.45f),
                        brushWidth(stroke.size, canvas, scale),
                    )
                }
                line(
                    state.live.map { toView(it.x.toDouble(), it.y.toDouble()) },
                    (if (state.keep) Color.Green else Color.Red).copy(alpha = 0.45f),
                    brushWidth(state.brush, canvas, scale),
                )
                for (tap in state.taps) {
                    val at = toView(tap.x, tap.y)
                    drawCircle(if (tap.keep) Color.Green else Color.Red, radius = 9.dp.toPx(), center = at)
                    drawCircle(Color.White, radius = 9.dp.toPx(), center = at, style = Stroke(width = 2.dp.toPx()))
                }
                state.box?.let { box ->
                    val low = toView(min(box.x0, box.x1), min(box.y0, box.y1))
                    val high = toView(maxOf(box.x0, box.x1), maxOf(box.y0, box.y1))
                    drawRect(
                        Palette.accent,
                        topLeft = low,
                        size = Size(high.x - low.x, high.y - low.y),
                        style = Stroke(width = 2.dp.toPx()),
                    )
                }
            }
            if (state.selecting || state.finding) {
                CircularProgressIndicator(color = Color.White, modifier = Modifier.size(28.dp))
            }
        }
    }
}
