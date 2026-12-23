package com.scytheralpha.cutlass_android

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.EaseOut
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitLongPressOrCancellation
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.foundation.layout.wrapContentWidth
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.PointerInputScope
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.onPlaced
import androidx.compose.ui.platform.LocalViewConfiguration
import androidx.compose.ui.platform.ViewConfiguration
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.Cut
import uniffi.cutlass_ffi_bindings.DragSnap
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.RowGroup
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.MoveLanding
import uniffi.cutlass_ffi_bindings.Tile
import uniffi.cutlass_ffi_bindings.TimelineLine
import uniffi.cutlass_ffi_bindings.Wave
import uniffi.cutlass_ffi_bindings.clock

// Sizes are in dp, as the iOS strip's points. The model's pixelSize is dp
// per microsecond here, as it is points per microsecond on iOS, so the
// zoom, the ticks, the tiles and the coast match the iPhone's.

private const val RULER_HEIGHT = 26f
private const val LANE_GAP = 8f

/** Room between the ruler and main, where the lines of the kinds not open are drawn. */
private const val MAIN_TOP = 10f

/** A kind's line by main: how thick, from one line to the next, and its gap to main. */
private const val LINE_THICKNESS = 1f
private const val LINE_STEP = 2.75f
private const val LINE_ABOVE_GAP = 3f
private const val LINE_BELOW_GAP = 3f
private const val SQUARE = 52f

/** The band a video's sound draws in over the foot of its picture. */
private const val BAND = 16f

/** How far a snap reaches, in dp at this zoom. */
private const val SNAP = 10f

/** A keyframe mark's side. */
private const val DIAMOND = 11f

/** A "+ Add" row's height. */
private const val ADD_ROW = 34f

/**
 * How near a side of the strip a held clip or edge slides time, in dp.
 * Narrow, so a clip dragged a little toward a side does not set time
 * sliding; 120 dp a second at the inner end, rising to 720 at the side.
 */
private const val EDGE_REACH = 32f

/**
 * How far past each side of the strip a clip is still drawn. A long clip
 * zoomed in is cut to the strip and this much more, so its cut ends never
 * show and its size stays inside what a layout can hold.
 */
private const val REACH = 40f

/** Counts the clips the strip composes, for its test; a release build has no call to it. */
internal object StripWork {
    /** How many times a clip was composed, and which clips were. */
    var runs = 0
    val clips = HashSet<String>()

    fun clip(id: String) {
        runs += 1
        clips += id
    }

    fun clear() {
        runs = 0
        clips.clear()
    }
}

/** How far one trim step of TalkBack or Switch Access goes. */
private const val TRIM_STEP_US = 100_000L

/** How long a press must last before a clip lifts, as on iOS. */
private const val HOLD_MILLIS = 300L

private val VIDEO_FILL = Color(30, 76, 81)

/** A clip off main being moved, and how far the finger has gone, in dp. */
private data class StripMove(val id: String, val offset: Offset)

/** The edge being trimmed and how far it has gone, in dp. */
private data class StripTrim(val id: String, val startEdge: Boolean, val dx: Float)

/** A main clip being reordered: where the finger went down and where it is, in strip dp. */
private data class StripHold(val id: String, val pressX: Float, val fingerX: Float)

/** The squares as the finger left them, kept while they fade out. */
private data class StripFold(val held: StripHold, val lane: Lane, val shift: Float)

/** Where an element sits, so a finger on it can be read in the strip's own space. */
private class Placed {
    var coordinates: LayoutCoordinates? = null
}

/** What the fingers are doing to the clips, and how the rows sit. */
private class StripState(val scope: CoroutineScope) {
    var moving by mutableStateOf<StripMove?>(null)

    /** Where the moved clip would land as Rust last read it; a new row it would open shows as a line. */
    var landing by mutableStateOf<MoveLanding?>(null)

    /** The spot and start the landing was last asked about. */
    var landingAsked: Pair<Spot, Long>? = null
    var trimming by mutableStateOf<StripTrim?>(null)

    /** The clip whose media a slip is sliding, and how far the finger has gone, in dp. */
    var slipping by mutableStateOf<Pair<String, Float>?>(null)
    var reordering by mutableStateOf<StripHold?>(null)
    var parting by mutableStateOf<StripFold?>(null)

    /** How far the squares have scrolled right while a main clip is held near a side, in dp. */
    var rowShift by mutableFloatStateOf(0f)
    var rowScroll: Job? = null

    /** How far the rows are scrolled up, in dp: 0 or less. */
    var scrollY by mutableFloatStateOf(0f)

    /**
     * The time the rows and the ruler are laid out around. Play and a scrub
     * slide them by a translation from here to the playhead, so a moving
     * playhead neither lays out nor redraws them; they are laid out again
     * only when the playhead strays half a strip from it.
     */
    var anchorUs by mutableLongStateOf(0L)

    /** The playhead when a clip move or trim began; time slid under the finger since counts toward the drag. */
    var heldAt by mutableStateOf<Long?>(null)

    /** The held clip's or edge's snapping, asked on every move. */
    var snapper: DragSnap? = null

    /** The drag whose snapping was asked for last, gone once its finger lifts, as the answer can come after that. */
    var snapDrag: Any? = null

    /** How far snapping pulls the held clip or edge from the finger, in dp. */
    var snapShift by mutableFloatStateOf(0f)

    /** Where the snap line goes, while the held clip or edge lines up with something. */
    var snapLine by mutableStateOf<Long?>(null)

    /** A grip has the finger, so the clip under it does not lift. */
    var gripHeld = false

    /** The strip's width, the rows' shown height and their whole height, in dp. */
    var stripWidth = 0f
    var shown = 0f
    var rowsHeight = 0f

    /** The strip's own place, for reading fingers in it. */
    val strip = Placed()

    /** `local` on the element at `own`, in strip dp. */
    fun inStrip(own: Placed, local: Offset, density: Float): Offset? {
        val strip = strip.coordinates?.takeIf { it.isAttached } ?: return null
        val mine = own.coordinates?.takeIf { it.isAttached } ?: return null
        return strip.localPositionOf(mine, local) / density
    }
}

/**
 * The rows under a fixed playhead in the middle of the strip.
 *
 * Dragging sideways moves time under the playhead, and a swipe let go
 * slides on and slows to a stop until a finger lands; a pinch zooms; a
 * mostly upright drag scrolls the rows when they are taller than the strip.
 * Picture clips show a filmstrip. A tap selects a clip and a tap on empty
 * space clears it. A selected clip shows its length and a grip at each end
 * to trim it. A long press on a main clip folds the main row into squares
 * to reorder; on any other row it moves the clip in time or to another row.
 * A clip or edge held near a side slides time under it. Rust places, snaps
 * and packs when the finger lifts.
 */
@Composable
fun TimelineStrip(
    model: EditorModel,
    onAdd: () -> Unit,
    modifier: Modifier = Modifier,
    /** A tap on the button between two main clips, with the clip before it. */
    openCut: (String) -> Unit = {},
    /** A tap on Cover, left of the main row. */
    openCover: () -> Unit = {},
    /** A tap on "+ Add audio" or "+ Add text", shown while no row holds that kind. */
    addAudio: () -> Unit = {},
    addText: () -> Unit = {},
) {
    val scope = rememberCoroutineScope()
    val state = remember { StripState(scope) }
    val base = LocalViewConfiguration.current
    val configuration = remember(base) {
        object : ViewConfiguration by base {
            override val longPressTimeoutMillis: Long get() = HOLD_MILLIS
        }
    }
    CompositionLocalProvider(LocalViewConfiguration provides configuration) {
        BoxWithConstraints(
            modifier
                .clipToBounds()
                .onPlaced { state.strip.coordinates = it }
                .benchSpot("strip")
                .benchDraw("strip")
                .pointerInput(model) { scrubAndZoom(model, state) },
        ) {
            val width = maxWidth.value
            val middle = width / 2
            val shown = maxHeight.value - RULER_HEIGHT - MAIN_TOP
            // Laid out around the anchor; the playhead is read only where
            // the rows and the ruler are slid, so play recomposes nothing here.
            val origin = middle - model.stripX(state.anchorUs)
            state.stripWidth = width
            state.shown = shown
            state.rowsHeight = rowsHeight(model)
            LaunchedEffect(model, middle) {
                snapshotFlow { Triple(model.playheadUs, model.pixelSize, model.lanes) }.collect { (playhead, _, _) ->
                    if (abs(model.stripX(playhead - state.anchorUs)) > middle) state.anchorUs = playhead
                    model.refreshStrip(middle.toDouble())
                    // Time sliding under a held clip or edge moves it too.
                    updateSnap(model, state)
                    if (state.trimming != null) askTrimFilm(model, state)
                }
            }
            val slide = Modifier.graphicsLayer {
                translationX = model.stripX(state.anchorUs - model.playheadUs).dp.toPx()
            }
            LaunchedEffect(model.rows, shown) {
                state.scrollY = clamped(state.scrollY, state)
            }
            Ruler(model, origin, slide.benchDraw("ruler").fillMaxWidth().height(RULER_HEIGHT.dp))
            Box(
                Modifier
                    .padding(top = RULER_HEIGHT.dp)
                    .fillMaxSize()
                    .clipToBounds(),
            ) {
                // Main stays under the ruler; the other rows scroll up and
                // down behind it.
                val scrolled = Modifier.offset { IntOffset(0, state.scrollY.dp.roundToPx()) }
                Column(
                    Modifier
                        // Inside the clip, so the lines above main show.
                        .padding(top = MAIN_TOP.dp)
                        .then(slide)
                        .fillMaxWidth()
                        .wrapContentHeight(Alignment.Top, unbounded = true),
                    verticalArrangement = Arrangement.spacedBy(LANE_GAP.dp),
                ) {
                    model.rows.forEachIndexed { index, shown ->
                        key(index) {
                            val main = shown.lane.main
                            // A clip being moved rides over every row, main too.
                            val movingIn = state.moving?.let { moving -> shown.lane.clips.any { it.id == moving.id } } == true
                            Box(
                                if (main) {
                                    Modifier
                                        .zIndex(if (movingIn) 3f else 2f)
                                        .drawBehind {
                                            val gap = (LANE_GAP / 2).dp.toPx()
                                            val top = MAIN_TOP.dp.toPx()
                                            drawRect(
                                                Palette.strip,
                                                topLeft = Offset(-size.width, -top),
                                                size = Size(size.width * 3, size.height + top + gap),
                                            )
                                            kindLines(model, origin)
                                        }
                                } else {
                                    scrolled.zIndex(if (movingIn) 3f else 0f)
                                },
                            ) {
                                LaneRow(
                                    model, state, shown.lane, index, origin, width, openCut, openCover,
                                    shown.group, shown.summary, shown.stacked,
                                )
                            }
                        }
                    }
                    if (addRows(model) > 0 && model.lanes.none { it.kind == LaneKind.AUDIO }) {
                        Box(scrolled) { AddRow("Add audio", "audio", origin, addAudio) }
                    }
                    if (addRows(model) > 0 && model.lanes.none { it.kind == LaneKind.TEXT }) {
                        Box(scrolled) { AddRow("Add text", "text", origin, addText) }
                    }
                }
                val opens = state.landing?.takeIf { it.opens && state.moving != null }
                if (opens != null) {
                    Box(
                        Modifier
                            // The rows start under the space above main.
                            .offset { IntOffset(0, (MAIN_TOP + gapY(model, state, opens.row.toInt()) - 1.5f).dp.roundToPx()) }
                            .fillMaxWidth()
                            .height(3.dp)
                            .clip(RoundedCornerShape(1.5.dp))
                            .background(Color.White),
                    )
                }
            }
            Box(
                Modifier
                    .offset(x = (middle - 1).dp)
                    .width(2.dp)
                    .fillMaxHeight()
                    .background(Color.White),
            )
            SnapLine(model, state, middle)
            AddButton(
                enabled = !model.isOpening && !model.isImporting,
                onAdd = onAdd,
                modifier = Modifier.offset(x = (width - 52).dp, y = (RULER_HEIGHT + MAIN_TOP + 6).dp),
            )
            PlayheadControl(model, Modifier.fillMaxWidth().height(RULER_HEIGHT.dp))
        }
    }
}

/**
 * The playhead for TalkBack and Switch Access, over the ruler: a value they
 * step a second at a time. It draws nothing and leaves touches to the strip.
 */
@Composable
private fun PlayheadControl(model: EditorModel, modifier: Modifier) {
    if (model.durationUs <= 0) return
    // Whole seconds, so play composes this once a second and not every frame.
    val second by remember(model) { derivedStateOf { model.playheadUs / 1_000_000 } }
    val last = (model.durationUs + 999_999) / 1_000_000
    Box(
        modifier.semantics {
            contentDescription = "Playhead"
            stateDescription = "${clock(second * 1_000_000)} of ${clock(model.durationUs)}"
            progressBarRangeInfo = ProgressBarRangeInfo(second.toFloat(), 0f..last.toFloat(), (last - 1).toInt())
            setProgress { target ->
                // A step under a second would come back to the second it left.
                val to = when {
                    target > second -> max(target, second + 1f)
                    target < second -> min(target, second - 1f)
                    else -> return@setProgress false
                }
                model.stopCoast()
                model.pause()
                model.seek((to * 1_000_000.0).toLong())
                true
            }
        },
    )
}

// Time and dp

private fun EditorModel.stripX(time: Long): Float = (time * pixelSize).toFloat()

/**
 * The kinds not open while one is, each a thin line by main where its clips are, as Rust lays them
 * out: the picture kinds above main, the last nearest it, audio below. Drawn in main's own space.
 */
private fun DrawScope.kindLines(model: EditorModel, origin: Float) {
    val above = model.lines.filter { it.above }
    val below = model.lines.filter { !it.above }
    val thick = LINE_THICKNESS.dp.toPx()
    fun draw(line: TimelineLine, y: Float) {
        for (span in line.spans) {
            val left = (origin + model.stripX(span.startUs)).dp.toPx()
            val width = maxOf(model.stripX(span.endUs - span.startUs).dp.toPx(), thick)
            drawRoundRect(
                lineColor(line.group),
                topLeft = Offset(left, y),
                size = Size(width, thick),
                cornerRadius = CornerRadius(thick / 2),
            )
        }
    }
    above.forEachIndexed { place, line ->
        val fromMain = above.size - 1 - place
        draw(line, -(LINE_ABOVE_GAP + LINE_STEP * fromMain).dp.toPx() - thick)
    }
    below.forEachIndexed { place, line ->
        draw(line, size.height + (LINE_BELOW_GAP + LINE_STEP * place).dp.toPx())
    }
}

/** Each kind's line colour, brighter than its clips' so a thin line shows. */
private fun lineColor(group: RowGroup): Color = when (group) {
    RowGroup.OVERLAYS -> Color(70, 170, 180)
    RowGroup.AUDIO -> Color(80, 140, 230)
    RowGroup.TEXT_AND_STICKERS -> Color(215, 140, 55)
    RowGroup.EFFECTS -> Palette.white(0.6)
}

private fun EditorModel.micros(points: Float): Long = (points / pixelSize).toLong()

private fun rowHeight(lane: Lane): Float = if (lane.main) 56f else 40f

/** Whether one kind's own rows are shown, rather than every kind. */
private fun focused(model: EditorModel): Boolean {
    val focus = model.rowFocus ?: return false
    return model.rows.any { it.group == focus }
}

/** How many "+ Add" rows show under the others: none while one kind's rows show. */
private fun addRows(model: EditorModel): Int {
    if (!model.hasClips || focused(model)) return 0
    return (if (model.lanes.any { it.kind == LaneKind.AUDIO }) 0 else 1) +
        (if (model.lanes.any { it.kind == LaneKind.TEXT }) 0 else 1)
}

/** The rows' whole height, with a gap below the last. */
private fun rowsHeight(model: EditorModel): Float =
    model.rows.sumOf { (rowHeight(it.lane) + LANE_GAP).toDouble() }.toFloat() + addRows(model) * (ADD_ROW + LANE_GAP)

/**
 * `offset` kept between the rows under main starting right under it and the last row at the
 * bottom of the shown dp; main itself never moves.
 */
private fun clamped(offset: Float, state: StripState): Float =
    min(0f, max(offset, min(0f, state.shown - state.rowsHeight)))

/** The line on the time the held clip or edge lines up with, and a tick as it catches. */
@Composable
private fun SnapLine(model: EditorModel, state: StripState, middle: Float) {
    val haptics = LocalHapticFeedback.current
    val line = state.snapLine
    LaunchedEffect(line) {
        if (line != null) haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
    }
    if (line == null) return
    Box(
        Modifier
            .testTag("snapLine")
            .padding(top = RULER_HEIGHT.dp)
            .offset { IntOffset((middle + model.stripX(line - model.playheadUs) - 0.75f).dp.roundToPx(), 0) }
            .width(1.5.dp)
            .fillMaxHeight()
            .background(Palette.accent),
    )
}

/** Ask for snapping as a clip move (`edge` null) or an edge trim begins. */
private fun startSnap(model: EditorModel, state: StripState, clip: String, edge: Boolean?) {
    state.snapper?.close()
    state.snapper = null
    state.snapShift = 0f
    state.snapLine = null
    val drag = Any()
    state.snapDrag = drag
    model.dragSnap(clip, edge, model.micros(SNAP)) { snap ->
        // Only for the drag still going on. `trimming` and `moving` stay set
        // after the finger lifts, until the edit is read back.
        if (state.snapDrag === drag) {
            state.snapper?.close()
            state.snapper = snap
            updateSnap(model, state)
        } else {
            snap.close()
        }
    }
}

/** Where Rust would put the held clip or edge with the finger where it is: shift it there and show the line it lines up with. */
private fun updateSnap(model: EditorModel, state: StripState) {
    val snapper = state.snapper ?: return
    val clips = model.lanes.asSequence().flatMap { it.clips }
    val trim = state.trimming
    val move = state.moving
    val raw = when {
        trim != null -> {
            val clip = clips.firstOrNull { it.id == trim.id } ?: return
            (if (trim.startEdge) clip.startUs else clip.endUs) + model.micros(trim.dx + slid(model, state))
        }
        move != null -> {
            val clip = clips.firstOrNull { it.id == move.id } ?: return
            clip.startUs + model.micros(move.offset.x + slid(model, state))
        }
        else -> return
    }
    val look = snapper.at(raw, model.playheadUs)
    state.snapShift = model.stripX(look.timeUs - raw)
    state.snapLine = look.lineUs
}

/** The finger lifted: stop asking and hide the line. The shift stays until the clip is read back where it landed. */
private fun liftSnap(state: StripState) {
    state.snapDrag = null
    state.snapper?.close()
    state.snapper = null
    state.snapLine = null
}

/** Dp time has slid under a held clip or edge since it was taken. */
private fun slid(model: EditorModel, state: StripState): Float =
    state.heldAt?.let { model.stripX(model.playheadUs - it) } ?: 0f

/**
 * Slide time while a held clip or edge is within reach of a side of the
 * strip, faster the nearer the side. Only once the finger has gone toward
 * that side since it took the clip or edge at `startX`: a clip held where it
 * already sits near a side, as an overlay running off the right often does,
 * stays still under the finger rather than sliding off while it is only held.
 */
private fun slideNear(model: EditorModel, state: StripState, fingerX: Float, startX: Float) {
    val right = state.stripWidth - fingerX
    when {
        right < EDGE_REACH && fingerX > startX + EDGE_LEAD -> model.edgeSlide(edgePace(right))
        fingerX < EDGE_REACH && fingerX < startX - EDGE_LEAD -> model.edgeSlide(-edgePace(fingerX))
        else -> model.edgeSlide(0.0)
    }
}

/** How far, in dp, a finger goes toward a side before time slides there. */
private const val EDGE_LEAD = 12f

/** 120 dp a second at the reach's inner end, rising to 720 at the side: 2 to 12 dp a frame at 60 a second. */
private fun edgePace(distance: Float): Double {
    val inside = (EDGE_REACH - distance.coerceIn(0f, EDGE_REACH)) / EDGE_REACH
    return 120.0 + 600.0 * inside
}

/**
 * While the start of the first main clip is dragged out past the row's
 * start, how far left its edge has gone, so Cover and Sound stay beside it
 * rather than over the footage it shows.
 */
private fun leadingPull(model: EditorModel, state: StripState, lane: Lane): Float {
    val trim = state.trimming ?: return 0f
    if (!lane.main || !trim.startEdge || trim.id != lane.clips.firstOrNull()?.id) return 0f
    return min(trim.dx + slid(model, state) + state.snapShift, 0f)
}

/**
 * While the end of a main clip is dragged, how far what sits at `time` or
 * later on that row moves with it: the main row stays packed, as it will be
 * when the finger lifts.
 */
private fun pushed(model: EditorModel, state: StripState, time: Long, lane: Lane): Float {
    val trim = state.trimming ?: return 0f
    if (!lane.main || trim.startEdge) return 0f
    val held = lane.clips.firstOrNull { it.id == trim.id } ?: return 0f
    if (time < held.endUs) return 0f
    return max(trim.dx + slid(model, state) + state.snapShift, 4 - model.stripX(held.durationUs))
}

/** Whether `cut` sits on an edge of the selected main clip. Its button would cover that edge's grip, so it hides. */
private fun onSelectedEdge(model: EditorModel, cut: Cut, lane: Lane): Boolean {
    val id = model.selectedClip ?: return false
    val clip = lane.clips.firstOrNull { it.id == id } ?: return false
    return cut.outgoingId == id || cut.atUs == clip.startUs
}

/** Ask for the dragged clip's frames at the edge's time now. */
private fun askTrimFilm(model: EditorModel, state: StripState) {
    val trim = state.trimming ?: return
    val clip = model.lanes.asSequence().flatMap { it.clips }.firstOrNull { it.id == trim.id } ?: return
    val edge = if (trim.startEdge) clip.startUs else clip.endUs
    model.trimPreview(trim.id, trim.startEdge, edge + model.micros(trim.dx + slid(model, state) + state.snapShift))
}

// Ruler

/**
 * A label on each major tick and a dot on each minor one, as Rust laid
 * them out for this zoom.
 */
@Composable
private fun Ruler(model: EditorModel, origin: Float, modifier: Modifier) {
    // Every label of the window read stays measured, so a moving ruler never measures again.
    val measurer = rememberTextMeasurer(cacheSize = 64)
    val style = remember {
        TextStyle(color = Color.White.copy(alpha = 0.55f), fontSize = 10.sp, fontFeatureSettings = "tnum")
    }
    val ticks = model.ticks
    val pixelSize = model.pixelSize
    Canvas(modifier) {
        val unit = 1.dp.toPx()
        val width = size.width / unit
        val middle = size.height / 2
        // A dot is left out within 22 dp of a label, or 14 of the dot before it.
        val labels = ticks.filter { it.major }.map { origin + (it.timeUs * pixelSize).toFloat() }
        var last = Float.NEGATIVE_INFINITY
        for (tick in ticks) {
            val position = origin + (tick.timeUs * pixelSize).toFloat()
            // The ruler slides up to half its width either way before it is drawn again.
            if (position <= -width - 40f || position >= 2 * width + 40f) continue
            if (!tick.major) {
                if (position - last < 14f) continue
                if (labels.any { abs(it - position) < 22f }) continue
                last = position
            }
            val label = tick.label
            if (tick.major && label != null) {
                val text = measurer.measure(label, style)
                drawText(
                    text,
                    topLeft = Offset(
                        position * unit - text.size.width / 2f,
                        middle - text.size.height / 2f,
                    ),
                )
            } else {
                drawCircle(
                    Color.White.copy(alpha = 0.3f),
                    radius = 1.5f * unit,
                    center = Offset(position * unit, middle),
                )
            }
        }
    }
}

// Rows

@Composable
private fun LaneRow(
    model: EditorModel,
    state: StripState,
    lane: Lane,
    index: Int,
    origin: Float,
    stripWidth: Float,
    openCut: (String) -> Unit,
    openCover: () -> Unit,
    group: RowGroup?,
    summary: Boolean = false,
    stacked: Set<String> = emptySet(),
) {
    val height = rowHeight(lane)
    val held = state.reordering
    // The held clip's row stays under the squares: it owns the gesture,
    // which ends only while it is there.
    val folded = lane.main && held != null
    val shown by animateFloatAsState(
        if (folded) 0f else 1f,
        tween(180, easing = EaseOut),
        label = "fold",
    )
    Box(
        Modifier
            .fillMaxWidth()
            .height(height.dp),
    ) {
        FreeRow(Modifier.fillMaxSize().alpha(shown)) {
            // Only what could show is composed: a captioned project holds
            // hundreds of clips and a screen a few. What a finger may hold
            // stays wherever it is, as its gesture ends with it.
            // Given to each clip as its own flag, so a tap composes the two
            // clips it changes and not the whole row.
            val chosen = model.selectedClip
            val picked = model.picked
            val kept = only(model, state) {
                setOfNotNull(model.selectedClip, state.trimming?.id, state.moving?.id, state.slipping?.first, state.reordering?.id)
            }
            val push = pushed(model, state, Long.MAX_VALUE, lane)
            for (clip in lane.clips) {
                val left = origin + model.stripX(clip.startUs)
                val width = model.stripX(clip.durationUs)
                if (!nearStrip(left, width, push, stripWidth) && clip.id !in kept) continue
                key(clip.id) {
                    ClipView(
                        model, state, clip, lane, index, origin, stripWidth, summary, clip.id in stacked,
                        selected = clip.id == chosen,
                        picked = picked?.contains(clip.id) == true,
                    )
                }
            }
            if (lane.main) {
                for (cut in model.cuts) {
                    if (!nearStrip(origin + model.stripX(cut.atUs) - 17, 34f, push, stripWidth)) continue
                    if (onSelectedEdge(model, cut, lane)) continue
                    key(cut.outgoingId) {
                        val x = origin + model.stripX(cut.atUs) - 11 + pushed(model, state, cut.atUs, lane)
                        Junction(model, cut, openCut, Modifier.offset(x = (x - 6).dp, y = ((height - 22) / 2 - 6).dp))
                    }
                }
            }
            if (lane.main && lane.clips.isNotEmpty()) {
                val lead = leadingPull(model, state, lane)
                CoverButton(model.coverImage, openCover, Modifier.offset(x = (origin - 96 + lead).dp, y = ((height - 40) / 2).dp))
                MuteButton(lane, { model.setMuted(lane, !lane.muted) }, Modifier.offset(x = (origin - 50 + lead).dp, y = ((height - 40) / 2).dp))
            }
            if (group != null) {
                GroupButton(model, group, lane.off, index, Modifier.offset(x = (origin - 48).dp, y = ((height - 36) / 2).dp))
            }
            if (lane.main && lane.clips.isEmpty()) {
                Text(
                    "Tap + to add a photo or video",
                    color = Color.White.copy(alpha = 0.45f),
                    fontSize = 13.sp,
                    modifier = Modifier
                        .offset(x = (origin + 12).dp)
                        .height(height.dp)
                        .wrapContentHeight(),
                )
            }
        }
        if (lane.main) {
            AnimatedVisibility(
                visible = folded,
                enter = fadeIn(tween(180, easing = EaseOut)),
                exit = fadeOut(tween(180, easing = EaseOut)),
            ) {
                val fold = state.reordering?.let { StripFold(it, lane, state.rowShift) } ?: state.parting
                if (fold != null) Squares(model, state, fold, Modifier.fillMaxSize())
            }
        }
    }
}

/**
 * Whether something `width` dp long at `left` is within what the strip
 * draws, where it lies or slid along by `push`. The rows slide up to half a
 * strip from where they were laid out, so a strip's width more each side is
 * drawn.
 */
internal fun nearStrip(left: Float, width: Float, push: Float, stripWidth: Float): Boolean {
    val from = -stripWidth - REACH
    val to = 2 * stripWidth + REACH
    return (left + width > from && left < to) || (push != 0f && left + push + width > from && left + push < to)
}

/** What `read` gives, composing the caller again only when that changes, not whenever something `read` looked at does. The two keys stand for all it captures. */
@Composable
private fun <T> only(key: Any, other: Any, read: () -> T): T = remember(key, other) { derivedStateOf(read) }.value

/**
 * A row whose children keep the size they ask for and sit at their own
 * offset, even past its edges, as a SwiftUI ZStack lets them.
 */
@Composable
private fun FreeRow(modifier: Modifier, content: @Composable () -> Unit) {
    Layout(content, modifier) { measurables, constraints ->
        val placeables = measurables.map { it.measure(Constraints()) }
        layout(constraints.maxWidth, constraints.maxHeight) {
            placeables.forEach { it.place(0, 0) }
        }
    }
}

/** A row with nothing on it yet: a button that adds the first clip of its kind, from time zero. */
@Composable
private fun AddRow(label: String, icon: String, origin: Float, action: () -> Unit) {
    FreeRow(Modifier.fillMaxWidth().height(ADD_ROW.dp)) {
        Row(
            Modifier
                .offset(x = origin.dp)
                .height(ADD_ROW.dp)
                .clip(RoundedCornerShape(6.dp))
                .background(Palette.white(0.15))
                .clickable(onClick = action)
                .padding(horizontal = 12.dp)
                .semantics {
                    contentDescription = label
                    role = Role.Button
                },
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            val ink = Color.White.copy(alpha = 0.75f)
            HugeIcon(icon, size = 16.dp, tint = ink)
            Text("+ $label", color = ink, fontSize = 13.sp, lineHeight = 1.2.em)
        }
    }
}

/**
 * The button on a cut between two main clips: white, marked when the cut
 * has a transition. A tap opens the transitions. It takes touches 6 dp past
 * its 22 dp square.
 */
@Composable
private fun Junction(model: EditorModel, cut: Cut, openCut: (String) -> Unit, modifier: Modifier) {
    val chosen = model.selectedCut == cut.outgoingId
    val shape = RoundedCornerShape(5.dp)
    Box(
        modifier
            .size(34.dp)
            .clickable(
                interactionSource = null,
                indication = null,
            ) {
                model.stopCoast()
                model.pause()
                model.selectedClip = null
                model.selectedCut = cut.outgoingId
                openCut(cut.outgoingId)
            }
            .semantics {
                contentDescription = if (cut.name.isEmpty()) "Add transition" else "Transition ${cut.name}"
                role = Role.Button
            },
        contentAlignment = Alignment.Center,
    ) {
        Box(
            Modifier
                .size(22.dp)
                .shadow(2.dp, shape, ambientColor = Color.Black.copy(alpha = 0.4f), spotColor = Color.Black.copy(alpha = 0.4f))
                .background(if (chosen) Palette.accent else Color.White, shape),
            contentAlignment = Alignment.Center,
        ) {
            if (cut.transition != null || cut.name.isNotEmpty()) {
                BothWays(Modifier.size(width = 12.dp, height = 8.dp))
            } else {
                Box(Modifier.size(width = 2.dp, height = 10.dp).background(Color.Black))
            }
        }
    }
}

/** A small black arrow pointing both ways, the mark of a cut with a transition. */
@Composable
private fun BothWays(modifier: Modifier) {
    Canvas(modifier) {
        val stroke = 1.6.dp.toPx()
        val y = size.height / 2
        val head = size.height / 2
        drawLine(Color.Black, Offset(0f, y), Offset(size.width, y), stroke, StrokeCap.Round)
        drawLine(Color.Black, Offset(0f, y), Offset(head, y - head), stroke, StrokeCap.Round)
        drawLine(Color.Black, Offset(0f, y), Offset(head, y + head), stroke, StrokeCap.Round)
        drawLine(Color.Black, Offset(size.width, y), Offset(size.width - head, y - head), stroke, StrokeCap.Round)
        drawLine(Color.Black, Offset(size.width, y), Offset(size.width - head, y + head), stroke, StrokeCap.Round)
    }
}

/** Cover, left of the sound switch: the cover when there is one. */
@Composable
private fun CoverButton(image: ImageBitmap?, openCover: () -> Unit, modifier: Modifier) {
    Box(
        modifier
            .size(40.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(Palette.white(0.17))
            .clickable(onClick = openCover)
            .semantics {
                contentDescription = "Cover"
                role = Role.Button
            },
        contentAlignment = Alignment.Center,
    ) {
        if (image != null) {
            Image(image, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.35f)))
        }
        // The square cannot grow: it sits between the clips and the screen's side.
        Text(
            "Cover",
            color = Color.White.copy(alpha = 0.9f),
            fontSize = atMost(10.sp, 13.dp),
            lineHeight = atMost(24.sp, 24.dp),
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
        )
    }
}

/** The main row's sound switch, left of time zero; it scrolls away with the rows. */
@Composable
private fun MuteButton(lane: Lane, toggle: () -> Unit, modifier: Modifier) {
    val ink = Color.White.copy(alpha = 0.85f)
    Column(
        modifier
            .size(40.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(Palette.white(0.17))
            .clickable(onClick = toggle)
            .semantics {
                contentDescription = if (lane.muted) "Unmute clip audio" else "Mute clip audio"
                role = Role.Button
            },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(2.dp, Alignment.CenterVertically),
    ) {
        HugeIcon(if (lane.muted) "volumeOff" else "volume", size = 18.dp, tint = ink)
        Text(
            if (lane.muted) "Muted" else "Sound",
            color = ink,
            fontSize = atMost(9.sp, 12.dp),
            lineHeight = atMost(10.sp, 14.dp),
            maxLines = 1,
        )
    }
}

/**
 * A grouped row's switch, left of time zero, like main's sound switch: a tap turns its kind off, or
 * the one row while its kind is open, and on again. Off, its icon is struck through.
 */
@Composable
private fun GroupButton(model: EditorModel, group: RowGroup, off: Boolean, row: Int, modifier: Modifier) {
    Box(
        modifier
            .size(36.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(Palette.white(0.17))
            .clickable {
                model.stopCoast()
                model.toggleRowOff(row)
            }
            .semantics {
                contentDescription = if (off) "Turn ${group.label} on" else "Turn ${group.label} off"
                role = Role.Button
            },
        contentAlignment = Alignment.Center,
    ) {
        HugeIcon(group.icon, size = 18.dp, tint = Color.White.copy(alpha = if (off) 0.5f else 0.85f))
        if (off) StrikeThrough(Modifier.size(18.dp))
    }
}

/**
 * A slash across an icon that is turned off, edged in the tile's colour so it reads over the icon's
 * strokes.
 */
@Composable
private fun StrikeThrough(modifier: Modifier) {
    Canvas(modifier) {
        val from = Offset(size.width * 0.1f, size.height * 0.1f)
        val to = Offset(size.width * 0.9f, size.height * 0.9f)
        drawLine(Palette.white(0.17), from, to, strokeWidth = 4.5.dp.toPx(), cap = StrokeCap.Round)
        drawLine(Color.White.copy(alpha = 0.9f), from, to, strokeWidth = 1.6.dp.toPx(), cap = StrokeCap.Round)
    }
}

/** The icon a grouped row shows left of time zero. */
private val RowGroup.icon: String
    get() = when (this) {
        RowGroup.OVERLAYS -> "overlay"
        RowGroup.AUDIO -> "audio"
        RowGroup.TEXT_AND_STICKERS -> "text"
        RowGroup.EFFECTS -> "effects"
    }

/** What its rows are called, for TalkBack. */
private val RowGroup.label: String
    get() = when (this) {
        RowGroup.OVERLAYS -> "overlay"
        RowGroup.AUDIO -> "audio"
        RowGroup.TEXT_AND_STICKERS -> "text and sticker"
        RowGroup.EFFECTS -> "effect"
    }

/** What a clip is, by its row, for TalkBack. */
private val Lane.clipLabel: String
    get() = if (main) {
        "Main clip"
    } else {
        when (kind) {
            LaneKind.VIDEO -> "Overlay clip"
            LaneKind.AUDIO -> "Sound clip"
            LaneKind.TEXT -> "Text clip"
            LaneKind.STICKER -> "Sticker"
            LaneKind.EFFECT -> "Effect"
            LaneKind.FILTER -> "Filter"
            LaneKind.ADJUST -> "Adjustment"
            LaneKind.OTHER -> "Clip"
        }
    }

@Composable
private fun ClipView(
    model: EditorModel,
    state: StripState,
    clip: Clip,
    lane: Lane,
    index: Int,
    origin: Float,
    stripWidth: Float,
    summary: Boolean = false,
    stacked: Boolean = false,
    selected: Boolean,
    picked: Boolean,
) {
    if (BuildConfig.BENCH) StripWork.clip(clip.id)
    val height = rowHeight(lane)
    // Read as what each means for this clip, so that another clip's drag or
    // film does not compose this one again.
    val trim = only(state, clip.id) { state.trimming?.takeIf { it.id == clip.id } }
    val moving = only(state, clip.id) { state.moving?.takeIf { it.id == clip.id } }
    val film = only(model, clip.id) { model.films[clip.id].orEmpty() }
    val slid = if (trim != null || moving != null) slid(model, state) + state.snapShift else 0f
    var left = origin + model.stripX(clip.startUs)
    var width = model.stripX(clip.durationUs)
    var shownUs = clip.durationUs
    if (trim != null) {
        if (trim.startEdge) {
            val dx = min(trim.dx + slid, width - 4f)
            left += dx
            width -= dx
        } else {
            width = max(width + trim.dx + slid, 4f)
        }
        shownUs = model.micros(width)
    }
    // The clip being moved, then the selected one, over the rest of its row.
    val lift = if (moving != null) 2f else if (selected) 1f else 0f
    val moved = moving?.offset?.let { it.copy(x = it.x + slid) } ?: Offset.Zero
    // Dp cut off the left by a start trim being dragged.
    val cutLeft = left - (origin + model.stripX(clip.startUs))
    // While an edge is dragged, the frames the trim would show, from where
    // the edge lands (which stops where the media does); until they come,
    // the clip's own, slid along.
    val preview = if (trim != null) model.trimFilm?.takeIf { it.id == clip.id } else null
    val filmLeft = if (preview != null && trim?.startEdge == true) {
        cutLeft - model.stripX(preview.edgeUs - clip.startUs)
    } else {
        cutLeft
    }
    val push = if (trim != null) 0f else only(clip, lane) { pushed(model, state, clip.startUs, lane) }
    // The whole clip, then the part of it drawn: the strip and a little more.
    val clipLeft = left + 1 + moved.x + push
    val clipWidth = max(width - 2, 2f)
    // The rows slide up to half a strip from where they were laid out, so a
    // strip's width more each side is drawn.
    val from = max(clipLeft, -stripWidth - REACH)
    val to = min(clipLeft + clipWidth, 2 * stripWidth + REACH)
    val cut = from - clipLeft
    val drawn = max(to - from, 0f)
    val placed = remember { Placed() }
    // While a slip is dragged, the frames the slid media would show.
    val slipTiles = if (only(state, clip.id) { state.slipping?.first == clip.id }) {
        model.slipLook?.takeIf { it.id == clip.id && it.look.tiles.isNotEmpty() }?.look?.tiles
    } else {
        null
    }
    val slipMode = selected && model.slipClip == clip.id && !lane.locked
    val tiles = slipTiles ?: preview?.tiles ?: film

    val choose = {
        model.stopCoast()
        if (model.picked != null) model.togglePicked(clip.id) else model.selectedClip = clip.id
    }
    val gestures = when {
        lane.locked -> Modifier
        slipMode -> Modifier.pointerInput(clip, "slip") { slipDrag(model, state, clip, placed) }
        lane.main -> Modifier.pointerInput(clip) { reorder(model, state, clip, placed) }
        else -> Modifier.pointerInput(clip, index) { move(model, state, clip, index, placed) }
    }
    if (stacked && drawn > 2 * STACK_INSET) {
        // On a row of several lanes, a clip over another of the same start
        // and end shows the edge of a card behind it: its colour, darker,
        // set in and peeking out above.
        Box(
            Modifier
                .zIndex(lift)
                .offset { IntOffset((from + STACK_INSET).dp.roundToPx(), (moved.y - STACK_RISE).dp.roundToPx()) }
                .size((drawn - 2 * STACK_INSET).dp, height.dp)
                .graphicsLayer { if (lane.off) alpha = 0.4f }
                .background(fill(lane.kind), RoundedCornerShape(6.dp))
                .background(Color.Black.copy(alpha = 0.35f), RoundedCornerShape(6.dp)),
        )
    }
    Box(
        Modifier
            .zIndex(lift)
            .offset { IntOffset(from.dp.roundToPx(), moved.y.dp.roundToPx()) }
            .size(drawn.dp, height.dp)
            .onPlaced { placed.coordinates = it }
            .benchSpot("clip:${clip.id}")
            .benchDraw("clip")
            .graphicsLayer {
                // A row turned off from its icon is faded along its length.
                if (lane.off) alpha = 0.4f
                if (moving != null) {
                    // Lifted in height only: grown along time, a long clip's
                    // edges would leave their times and the finger.
                    scaleY = 1.04f
                    shadowElevation = 6.dp.toPx()
                    shape = RoundedCornerShape(6.dp)
                }
            }
            .pointerInput(clip.id) {
                detectTapGestures(onTap = { choose() })
            }
            .then(gestures)
            // The name and the length drawn on it are said here, with the rest.
            .semantics {
                contentDescription = listOf(
                    lane.clipLabel,
                    clip.name,
                    "from ${clock(clip.startUs)}",
                    String.format(Locale.ROOT, "%.1f seconds", clip.durationUs / 1_000_000.0),
                ).filter { it.isNotEmpty() }.joinToString()
                this.selected = selected || picked
                role = Role.Button
                onClick(label = "Select") {
                    choose()
                    true
                }
                customActions = listOf(
                    CustomAccessibilityAction("Put the playhead at its start") {
                        model.stopCoast()
                        model.pause()
                        model.seek(clip.startUs)
                        true
                    },
                )
            },
    ) {
        ClipBlock(
            clip = clip,
            kind = lane.kind,
            selected = selected || picked,
            height = height,
            tiles = tiles,
            thumbs = model.thumbs,
            wave = only(model, clip.id) { model.waves[clip.id] },
            beats = clip.beatsUs.map { model.stripX(it - clip.startUs) },
            shift = filmLeft + cut,
            waveShift = cutLeft + cut,
            nameLeft = -cut,
            nameWidth = clipWidth,
            // On a row of several lanes a thin ring of the strip's colour
            // sets each clip apart from one it starts over, as the reference does.
            modifier = Modifier.fillMaxSize().then(
                if (summary) Modifier.border(STACK_RING.dp, Palette.strip, RoundedCornerShape(6.dp)) else Modifier,
            ),
        )
        if (selected) {
            // A clip that shows its name keeps the length below it.
            val filmed = film.isNotEmpty()
            Text(
                String.format(Locale.ROOT, "%.1fs", shownUs / 1_000_000.0),
                color = Color.White,
                fontSize = 10.sp,
                fontWeight = FontWeight.SemiBold,
                style = TextStyle(fontFeatureSettings = "tnum"),
                maxLines = 1,
                softWrap = false,
                modifier = Modifier
                    .align(if (filmed) Alignment.TopStart else Alignment.BottomStart)
                    .offset(x = (-cut + if (lane.locked) 4f else 16f).dp, y = (if (filmed) 4f else -4f).dp)
                    .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(3.dp))
                    .padding(horizontal = 4.dp, vertical = 1.dp)
                    .clearAndSetSemantics {},
            )
        }
        if (slipMode) {
            Box(
                Modifier
                    .fillMaxSize()
                    .border(2.dp, Palette.accent, RoundedCornerShape(4.dp)),
            )
            // Slip shows the stretch of the media the clip plays.
            model.slipLook?.takeIf { it.id == clip.id }?.look?.let { look ->
                Text(
                    "${slipClock(look.startUs)} – ${slipClock(look.startUs + look.lengthUs)}",
                    color = Color.Black,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.SemiBold,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    maxLines = 1,
                    softWrap = false,
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .offset(y = 4.dp)
                        .background(Palette.accent, RoundedCornerShape(3.dp))
                        .padding(horizontal = 5.dp, vertical = 1.dp),
                )
            }
        }
        if (selected && !lane.locked && !slipMode) {
            Grip(model, state, clip, startEdge = true, Modifier.offset(x = (-cut - 8).dp))
            Grip(model, state, clip, startEdge = false, Modifier.offset(x = (-cut + clipWidth - 20).dp))
        }
        val keys = if (selected) model.keys else null
        if (keys != null) {
            for (time in keys.timesUs) {
                KeyDiamond(
                    Modifier
                        .align(Alignment.CenterStart)
                        .offset(x = (model.stripX(time - clip.startUs) - 1 - DIAMOND / 2 - cut - cutLeft).dp),
                )
            }
        }
    }
}

/**
 * A white tab on one end of the selected clip. Dragging it trims that end.
 * It takes the finger at once, before the strip or the clip can, in a box
 * 8 dp wider than the tab on its inner and outer side. TalkBack and Switch
 * Access, which cannot drag it, trim to the playhead or a step at a time.
 */
@Composable
private fun Grip(model: EditorModel, state: StripState, clip: Clip, startEdge: Boolean, modifier: Modifier) {
    val shape = if (startEdge) {
        RoundedCornerShape(topStart = 6.dp, bottomStart = 6.dp)
    } else {
        RoundedCornerShape(topEnd = 6.dp, bottomEnd = 6.dp)
    }
    val placed = remember { Placed() }
    val trimTo = { time: Long ->
        model.stopCoast()
        model.pause()
        model.trim(clip.id, startEdge, time, 0)
        true
    }
    val edge = if (startEdge) clip.startUs else clip.endUs
    Box(
        modifier
            .width(28.dp)
            .fillMaxHeight()
            .onPlaced { placed.coordinates = it }
            .benchSpot("grip:${clip.id}:$startEdge")
            .pointerInput(clip, startEdge) { trimEdge(model, state, clip, startEdge, placed) }
            .semantics {
                contentDescription = if (startEdge) "Trim start" else "Trim end"
                stateDescription = String.format(Locale.ROOT, "Clip is %.1f seconds", clip.durationUs / 1_000_000.0)
                role = Role.Button
                onClick(label = "Trim to the playhead") {
                    val at = model.playheadUs
                    if (at > clip.startUs && at < clip.endUs) {
                        trimTo(at)
                    } else {
                        model.say("Put the playhead over the clip first")
                        false
                    }
                }
                customActions = listOf(
                    CustomAccessibilityAction("Earlier by 0.1 seconds") { trimTo(edge - TRIM_STEP_US) },
                    CustomAccessibilityAction("Later by 0.1 seconds") { trimTo(edge + TRIM_STEP_US) },
                )
            },
    ) {
        Box(
            Modifier
                .offset(x = 8.dp)
                .width(12.dp)
                .fillMaxHeight()
                .background(Color.White, shape),
            contentAlignment = Alignment.Center,
        ) {
            Box(
                Modifier
                    .size(width = 2.dp, height = 16.dp)
                    .background(Color.Black.copy(alpha = 0.45f), CircleShape),
            )
        }
    }
}

/** The pinned add button over the main row. */
@Composable
private fun AddButton(enabled: Boolean, onAdd: () -> Unit, modifier: Modifier) {
    val shape = RoundedCornerShape(8.dp)
    Box(
        modifier
            .size(40.dp)
            .shadow(
                4.dp,
                shape,
                ambientColor = Color.Black.copy(alpha = 0.4f),
                spotColor = Color.Black.copy(alpha = 0.4f),
            )
            .background(Color.White, shape)
            .clip(shape)
            .clickable(role = Role.Button, enabled = enabled, onClick = onAdd)
            .semantics { contentDescription = "Add media" },
        contentAlignment = Alignment.Center,
    ) {
        HugeIcon("plus", size = 22.dp, tint = Color.Black)
    }
}

// Trim

/**
 * Drag an edge. The finger is read in the strip, which stays put: the grip
 * itself moves with the edge, and a drag read in its own space would feed
 * that move back in and shake the edge. Pause once, at the start.
 */
private suspend fun PointerInputScope.trimEdge(
    model: EditorModel,
    state: StripState,
    clip: Clip,
    startEdge: Boolean,
    placed: Placed,
) {
    awaitEachGesture {
        val down = awaitFirstDown(requireUnconsumed = false)
        down.consume()
        state.gripHeld = true
        val start = state.inStrip(placed, down.position, density)
        var dx = 0f
        var dragged = false
        var sent = false
        try {
            while (start != null) {
                val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                change.consume()
                if (!change.pressed) break
                val at = state.inStrip(placed, change.position, density) ?: continue
                if (!dragged && abs(at.x - start.x) < 1f) continue
                if (!dragged) {
                    dragged = true
                    model.pause()
                    state.heldAt = model.playheadUs
                    startSnap(model, state, clip.id, startEdge)
                }
                dx = at.x - start.x
                state.trimming = StripTrim(clip.id, startEdge, dx)
                updateSnap(model, state)
                slideNear(model, state, at.x, start.x)
                askTrimFilm(model, state)
            }
            if (dragged) {
                model.edgeSlide(0.0)
                liftSnap(state)
                val edge = if (startEdge) clip.startUs else clip.endUs
                val ended = state.trimming
                // The edge stays where the finger left it until the trimmed
                // clip is read back, so it does not jump back first.
                model.trim(clip.id, startEdge, edge + model.micros(dx + slid(model, state)), model.micros(SNAP)) {
                    if (state.trimming == ended) {
                        state.trimming = null
                        state.heldAt = null
                        state.snapShift = 0f
                        model.endTrimPreview()
                    }
                }
                sent = true
            }
        } finally {
            state.gripHeld = false
            if (dragged && !sent) {
                // A cancelled drag records nothing and shows the clip as it is.
                model.edgeSlide(0.0)
                liftSnap(state)
                state.snapShift = 0f
                state.trimming = null
                state.heldAt = null
                model.endTrimPreview()
            }
        }
    }
}

// Slip

/**
 * In slip mode, a drag on the clip slides its media under it: right shows
 * earlier footage, left later. Rust shows the frames as the finger goes
 * and records one slip when it lifts.
 */
private suspend fun PointerInputScope.slipDrag(
    model: EditorModel,
    state: StripState,
    clip: Clip,
    placed: Placed,
) {
    awaitEachGesture {
        val down = awaitFirstDown(requireUnconsumed = false)
        down.consume()
        val start = state.inStrip(placed, down.position, density)
        var dx = 0f
        var dragged = false
        var lifted = false
        try {
            while (start != null) {
                val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                change.consume()
                if (!change.pressed) {
                    lifted = true
                    break
                }
                val at = state.inStrip(placed, change.position, density) ?: continue
                if (!dragged && abs(at.x - start.x) < 1f) continue
                if (!dragged) {
                    dragged = true
                    model.pause()
                }
                dx = at.x - start.x
                state.slipping = clip.id to dx
                model.slipPreview(clip.id, model.micros(dx))
            }
        } finally {
            if (dragged && lifted) {
                val ended = state.slipping
                model.slip(clip.id, model.micros(dx)) {
                    if (state.slipping == ended) state.slipping = null
                    // The page reads the stretch the clip plays now.
                    model.slipPreview(clip.id, 0)
                }
            } else if (dragged) {
                // A cancelled drag records nothing and shows the clip as it is.
                state.slipping = null
                model.slipPreview(clip.id, 0)
            }
        }
    }
}

// Move off main

/**
 * Hold, then drag a clip to another time or row, or into the gap between two rows, where it opens a row of its
 * own. A line shows where such a row would open. Held near a side of the strip, time slides under it.
 */
private suspend fun PointerInputScope.move(
    model: EditorModel,
    state: StripState,
    clip: Clip,
    row: Int,
    placed: Placed,
) {
    awaitEachGesture {
        val down = awaitFirstDown()
        val long = awaitLongPressOrCancellation(down.id) ?: return@awaitEachGesture
        if (state.gripHeld) return@awaitEachGesture
        val start = state.inStrip(placed, long.position, density) ?: return@awaitEachGesture
        long.consume()
        model.pause()
        model.holdingRows = true
        model.selectedClip = clip.id
        state.heldAt = model.playheadUs
        state.moving = StripMove(clip.id, Offset.Zero)
        state.landing = null
        state.landingAsked = null
        startSnap(model, state, clip.id, null)
        var landed = false
        var sent = false
        try {
            while (true) {
                val change = awaitPointerEvent().changes.firstOrNull { it.id == long.id } ?: break
                change.consume()
                if (!change.pressed) {
                    landed = true
                    break
                }
                val at = state.inStrip(placed, change.position, density) ?: continue
                state.moving = StripMove(clip.id, at - start)
                updateSnap(model, state)
                slideNear(model, state, at.x, start.x)
                askLanding(model, state, clip, row, at - start)
            }
            model.edgeSlide(0.0)
            liftSnap(state)
            val offset = state.moving?.takeIf { it.id == clip.id }?.offset
            if (landed && offset != null) {
                val drawn = drawnSpot(model.rows, row, offset.y, state.scrollY)
                val spot = model.laneSpot(drawn.row, drawn.between, row, clip.id)
                // The clip stays where the finger left it until the rows
                // are read back with it in its new place.
                val ended = state.moving
                model.moveClip(
                    clip.id,
                    row = spot.first,
                    between = spot.second,
                    startUs = clip.startUs + model.micros(offset.x + slid(model, state)),
                    snapUs = model.micros(SNAP),
                ) {
                    if (state.moving == ended) {
                        state.moving = null
                        state.heldAt = null
                        state.snapShift = 0f
                    }
                }
                sent = true
            }
        } finally {
            model.edgeSlide(0.0)
            if (!sent) {
                liftSnap(state)
                state.snapShift = 0f
                if (state.moving?.id == clip.id) state.moving = null
                state.heldAt = null
            }
            state.landing = null
            state.landingAsked = null
            model.holdingRows = false
        }
    }
}

/** Ask Rust where the held clip would land, when the spot under it or its start has moved a few dp since the last ask. */
private fun askLanding(model: EditorModel, state: StripState, clip: Clip, row: Int, offset: Offset) {
    val drawn = drawnSpot(model.rows, row, offset.y, state.scrollY)
    val spot = model.laneSpot(drawn.row, drawn.between, row, clip.id).let { Spot(it.first, it.second) }
    val startUs = clip.startUs + model.micros(offset.x + slid(model, state))
    val asked = state.landingAsked
    if (asked != null && asked.first == spot && abs(model.stripX(asked.second) - model.stripX(startUs)) < 4f) return
    val now = spot to startUs
    state.landingAsked = now
    model.moveLanding(clip.id, spot.row, spot.between, startUs, model.micros(SNAP)) { answer ->
        // A later ask, or a lifted finger, wins over this answer.
        if (state.moving?.id == clip.id && state.landingAsked == now) state.landing = answer
    }
}

/** A row, or the gap above row `row` (the row count is under the last). */
private data class Spot(val row: Int, val between: Boolean)

/** How far into a row, from its top or bottom, a held clip is between rows, in dp. */
private const val ROW_EDGE = 8f

/** The tops of the drawn rows, as they show: main where it is pinned, the others scrolled by `scrollY`. */
private fun drawnTops(rows: List<ShownRow>, scrollY: Float): List<Float> {
    val tops = ArrayList<Float>(rows.size)
    var top = 0f
    for (shown in rows) {
        tops.add(top + if (shown.lane.main) 0f else scrollY)
        top += rowHeight(shown.lane) + LANE_GAP
    }
    return tops
}

/**
 * What the middle of a clip on drawn row `row`, dragged down by `dy` dp, is over: a drawn row, or the gap above
 * drawn row `row` (the row count is under the last). Main covers the rows scrolled behind it, and the gap under it
 * is the gap above the row after it.
 */
private fun drawnSpot(rows: List<ShownRow>, row: Int, dy: Float, scrollY: Float): Spot {
    if (row !in rows.indices) return Spot(row, false)
    val tops = drawnTops(rows, scrollY)
    val finger = tops[row] + rowHeight(rows[row].lane) / 2 + dy
    var below = Float.NEGATIVE_INFINITY
    val main = rows.indexOfFirst { it.lane.main }
    if (main >= 0) {
        val bottom = tops[main] + rowHeight(rows[main].lane)
        if (finger <= bottom - ROW_EDGE) return Spot(main, false)
        if (finger <= bottom + LANE_GAP) return Spot(main + 1, true)
        below = bottom + LANE_GAP
    }
    for ((index, shown) in rows.withIndex()) {
        if (shown.lane.main) continue
        val top = tops[index]
        val bottom = top + rowHeight(shown.lane)
        // Hidden behind main.
        if (bottom <= below) continue
        if (finger < top + ROW_EDGE) return Spot(index, true)
        if (finger <= bottom - ROW_EDGE) return Spot(index, false)
        if (finger <= bottom + LANE_GAP) return Spot(index + 1, true)
    }
    return Spot(rows.size, true)
}

/** The middle of the drawn gap where a new lane at `lane` for the held clip shows, in dp from the top of the rows. */
private fun gapY(model: EditorModel, state: StripState, lane: Int): Float {
    val rows = model.rows
    val held = state.moving?.id
    val kind = model.lanes.firstOrNull { it.clips.any { clip -> clip.id == held } }?.group
    val drawn = model.drawnGap(lane, kind)
    if (drawn <= 0 || rows.isEmpty()) return 0f
    val above = drawn - 1
    return drawnTops(rows, state.scrollY)[above] + rowHeight(rows[above].lane) + LANE_GAP / 2
}

// Reorder main

/**
 * Hold a main clip: the row folds into squares, the held one follows the
 * finger, and the others make room where it would land. Held near a side
 * with more squares past it, the squares scroll.
 */
private suspend fun PointerInputScope.reorder(
    model: EditorModel,
    state: StripState,
    clip: Clip,
    placed: Placed,
) {
    awaitEachGesture {
        val down = awaitFirstDown()
        val long = awaitLongPressOrCancellation(down.id) ?: return@awaitEachGesture
        if (state.gripHeld) return@awaitEachGesture
        val start = state.inStrip(placed, long.position, density) ?: return@awaitEachGesture
        long.consume()
        // The squares gather on the middle of the held clip's part on
        // screen, not under the finger.
        model.pause()
        model.selectedClip = clip.id
        val x = shownMiddle(model, state, clip)
        state.rowShift = 0f
        state.parting = null
        state.reordering = StripHold(clip.id, x, x)
        startRowScroll(model, state)
        var landed = false
        try {
            while (true) {
                val change = awaitPointerEvent().changes.firstOrNull { it.id == long.id } ?: break
                change.consume()
                if (!change.pressed) {
                    landed = true
                    break
                }
                val at = state.inStrip(placed, change.position, density) ?: continue
                val held = state.reordering ?: break
                state.reordering = held.copy(fingerX = held.pressX + (at.x - start.x))
            }
        } finally {
            state.rowScroll?.cancel()
            state.rowScroll = null
            if (landed) landReorder(model, state, clip.id) else state.reordering = null
        }
    }
}

private fun landReorder(model: EditorModel, state: StripState, id: String) {
    val held = state.reordering?.takeIf { it.id == id } ?: return
    val main = model.lanes.firstOrNull { it.main }
    if (main == null) {
        state.reordering = null
        return
    }
    val place = landing(held, main, state)
    state.parting = StripFold(held, main, state.rowShift)
    state.reordering = null
    state.rowShift = 0f
    if (place != main.clips.indexOfFirst { it.id == held.id }) model.reorder(held.id, place)
}

/**
 * Where the held square starts: the middle of the part of `clip` inside the
 * strip, slid so the whole row of squares stays clear of the edges and the
 * add button when it fits.
 */
private fun shownMiddle(model: EditorModel, state: StripState, clip: Clip): Float {
    val stripWidth = state.stripWidth
    val origin = stripWidth / 2 - model.stripX(model.playheadUs)
    val left = max(origin + model.stripX(clip.startUs), 0f)
    val right = min(origin + model.stripX(clip.startUs + clip.durationUs), stripWidth)
    var middle = if (right > left) (left + right) / 2 else stripWidth / 2
    val main = model.lanes.firstOrNull { it.main } ?: return middle
    val index = main.clips.indexOfFirst { it.id == clip.id }
    if (index < 0) return middle
    val step = SQUARE + 6
    val margin = 8f
    val room = stripWidth - 60
    // A row too long for the strip is not slid, so the held square starts
    // where the finger pressed; holding it near a side scrolls the rest in.
    if (main.clips.size * step - 6 > room - 2 * margin) {
        return min(max(middle, margin + SQUARE / 2), room - margin - SQUARE / 2)
    }
    val rowLeft = middle - index * step - SQUARE / 2
    val rowRight = rowLeft + main.clips.size * step - 6
    if (rowRight > room - margin) middle -= rowRight - (room - margin)
    if (middle - index * step - SQUARE / 2 < margin) middle = margin + index * step + SQUARE / 2
    return middle
}

/** The middle of the held square: it follows the finger but stays on screen, clear of the add button. */
private fun heldMiddle(held: StripHold, stripWidth: Float): Float =
    min(max(held.fingerX, SQUARE / 2 + 2), stripWidth - 60 - SQUARE / 2)

/** The place the held clip lands in the order without it. */
private fun landing(held: StripHold, lane: Lane, state: StripState, shift: Float = state.rowShift): Int {
    val start = lane.clips.indexOfFirst { it.id == held.id }.coerceAtLeast(0)
    val steps = ((heldMiddle(held, state.stripWidth) - held.pressX - shift) / (SQUARE + 6)).roundToInt()
    return (start + steps).coerceIn(0, max(lane.clips.size - 1, 0))
}

/** While a main clip is held, scroll the squares at the screen's pace when the held one is near a side and more squares lie past it. */
private fun startRowScroll(model: EditorModel, state: StripState) {
    state.rowScroll?.cancel()
    state.rowScroll = state.scope.launch {
        var last = System.nanoTime()
        while (isActive) {
            delay(16)
            val now = System.nanoTime()
            scrollRow(model, state, (now - last) / 1e9f)
            last = now
        }
    }
}

private fun scrollRow(model: EditorModel, state: StripState, seconds: Float) {
    val held = state.reordering ?: return
    val main = model.lanes.firstOrNull { it.main } ?: return
    val start = main.clips.indexOfFirst { it.id == held.id }
    if (start < 0) return
    val step = SQUARE + 6
    val margin = 8f
    val room = state.stripWidth - 60
    // The row may slide until its first square reaches the left margin or
    // its last one the add button's.
    val first = held.pressX - start * step - SQUARE / 2
    val end = held.pressX + (main.clips.size - 1 - start) * step + SQUARE / 2
    val most = max(margin - first, 0f)
    val least = min(room - margin - end, 0f)
    val middle = heldMiddle(held, state.stripWidth)
    val left = middle - SQUARE / 2
    val right = room - (middle + SQUARE / 2)
    val speed = when {
        left < EDGE_REACH -> edgePace(left).toFloat() / 2
        right < EDGE_REACH -> -edgePace(right).toFloat() / 2
        else -> 0f
    }
    val shifted = (state.rowShift + speed * seconds).coerceIn(least, most)
    if (shifted != state.rowShift) state.rowShift = shifted
}

@Composable
private fun Squares(model: EditorModel, state: StripState, fold: StripFold, modifier: Modifier) {
    val held = fold.held
    val lane = fold.lane
    val start = lane.clips.indexOfFirst { it.id == held.id }.coerceAtLeast(0)
    val place = landing(held, lane, state, fold.shift)
    val others = lane.clips.filter { it.id != held.id }
    val shape = RoundedCornerShape(6.dp)
    FreeRow(modifier) {
        others.forEachIndexed { index, clip ->
            key(clip.id) {
                val slot = if (index < place) index else index + 1
                // The place eases; the row's scroll follows at once.
                val step by animateFloatAsState(
                    (slot - start).toFloat(),
                    tween(150, easing = EaseOut),
                    label = "slot",
                )
                SquareClip(
                    clip,
                    model.films[clip.id]?.firstOrNull(),
                    model.thumbs,
                    Modifier
                        .offset(x = (held.pressX + fold.shift + step * (SQUARE + 6) - SQUARE / 2).dp, y = 2.dp)
                        .size(SQUARE.dp),
                )
            }
        }
        val clip = lane.clips.firstOrNull { it.id == held.id }
        if (clip != null) {
            SquareClip(
                clip,
                model.films[clip.id]?.firstOrNull(),
                model.thumbs,
                Modifier
                    .zIndex(1f)
                    .offset(x = (heldMiddle(held, state.stripWidth) - SQUARE / 2).dp, y = 2.dp)
                    .graphicsLayer {
                        scaleX = 1.08f
                        scaleY = 1.08f
                        shadowElevation = 6.dp.toPx()
                        this.shape = shape
                    }
                    .size(SQUARE.dp)
                    .border(2.dp, Color.White, shape),
            )
        }
    }
}

// Scrub and zoom

/**
 * One finger scrubs and coasts when let go, or, mostly upright, scrolls the
 * rows when they are taller than the strip; two pinch. A finger landing
 * stops a coast. A tap nothing else took clears the selection. A clip, a
 * grip or a button that took the finger keeps it.
 */
private suspend fun PointerInputScope.scrubAndZoom(model: EditorModel, state: StripState) {
    awaitEachGesture {
        val down = awaitFirstDown(requireUnconsumed = false)
        model.stopCoast()
        val tracker = VelocityTracker()
        tracker.addPosition(down.uptimeMillis, down.position)
        var scrubFrom: Long? = null
        var scrollFrom: Float? = null
        var pinchFrom: Double? = null
        var pinchSpan = 0f
        var taken = false
        while (true) {
            val event = awaitPointerEvent()
            val pressed = event.changes.filter { it.pressed }
            if (pressed.isEmpty()) {
                if (scrubFrom != null) {
                    event.changes.firstOrNull { it.id == down.id }?.let {
                        tracker.addPosition(it.uptimeMillis, it.position)
                    }
                    model.coast((tracker.calculateVelocity().x / density).toDouble())
                } else {
                    // A scrub a pinch took over ends here.
                    model.stopMoving()
                    if (!taken && pinchFrom == null && scrollFrom == null && event.changes.none { it.isConsumed }) {
                        model.selectedClip = null
                    }
                }
                break
            }
            // Two fingers pinch wherever they land: a second finger on a clip
            // has its press taken by the clip's tap, which must not stop the zoom.
            val pinching = pressed.size >= 2 && scrollFrom == null &&
                state.reordering == null && state.moving == null && !state.gripHeld
            if (!pinching && scrubFrom == null && scrollFrom == null && event.changes.any { it.isConsumed }) taken = true
            if (!pinching && (taken || state.reordering != null)) continue
            if (pinching) {
                val span = (pressed[0].position - pressed[1].position).getDistance()
                val start = pinchFrom ?: model.pixelSize.also {
                    pinchFrom = it
                    pinchSpan = span
                    scrubFrom = null
                    scrollFrom = null
                }
                if (pinchSpan > 0f && span > 0f) {
                    model.zoom(start, (span / pinchSpan).toDouble(), (size.width / density).toDouble())
                }
                event.changes.forEach { it.consume() }
                continue
            }
            if (pinchFrom != null) continue
            val change = pressed.firstOrNull { it.id == down.id } ?: continue
            tracker.addPosition(change.uptimeMillis, change.position)
            val travel = change.position - down.position
            if (scrubFrom == null && scrollFrom == null) {
                if (travel.getDistance() < viewConfiguration.touchSlop) continue
                val upright = abs(travel.y) > abs(travel.x)
                if (upright && state.rowsHeight > state.shown) {
                    scrollFrom = state.scrollY
                } else {
                    model.pause()
                    model.startMoving()
                    scrubFrom = model.playheadUs
                }
            }
            scrollFrom?.let { from ->
                state.scrollY = clamped(from + travel.y / density, state)
                change.consume()
            }
            scrubFrom?.let { from ->
                model.seek(from - model.micros(travel.x / density))
                change.consume()
            }
        }
    }
}

// Clips

/**
 * One clip: a filmstrip for a picture, else its colour by kind and its
 * name, with a white frame when selected. `shift` is the dp the filmstrip
 * is slid left: those cut off by a start trim and by the strip's edge, less
 * any a trim preview's tiles were read without; `waveShift` is the same for
 * the sound, which is read for the clip as it stands. `nameLeft` and
 * `nameWidth` place the name on the whole clip.
 */
@Composable
private fun ClipBlock(
    clip: Clip,
    kind: LaneKind,
    selected: Boolean,
    height: Float,
    tiles: List<Tile>,
    thumbs: Map<String, ImageBitmap>,
    wave: Wave?,
    beats: List<Float>,
    shift: Float,
    waveShift: Float,
    nameLeft: Float,
    nameWidth: Float,
    modifier: Modifier,
) {
    val shape = RoundedCornerShape(6.dp)
    Box(
        modifier
            .clip(shape)
            .background(fill(kind))
            .then(if (selected) Modifier.border(2.dp, Color.White, shape) else Modifier),
    ) {
        if (tiles.isEmpty()) {
            Text(
                clip.name,
                color = Color.White.copy(alpha = 0.9f),
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                softWrap = false,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .offset(x = (nameLeft + if (selected) 16 else 6).dp, y = 4.dp)
                    .wrapContentWidth(Alignment.Start, unbounded = true)
                    .widthIn(max = (nameWidth - if (selected) 22 else 12).coerceIn(0f, 4_000f).dp)
                    .clearAndSetSemantics {},
            )
        } else {
            Film(tiles, thumbs, shift, Modifier.fillMaxSize())
        }
        Sound(wave, height, waveShift, Modifier.align(Alignment.BottomStart))
        if (beats.isNotEmpty()) Beats(beats, waveShift, Modifier.fillMaxSize())
    }
}

/** A yellow dot near the foot of the clip for each beat, `beats` dp from the clip's start. */
@Composable
private fun Beats(beats: List<Float>, shift: Float, modifier: Modifier) {
    Canvas(modifier) {
        val radius = 3.dp.toPx()
        val y = size.height - 2 * radius
        for (beat in beats) {
            val x = (beat - shift).dp.toPx()
            if (x < -radius || x > size.width + radius) continue
            drawCircle(BEAT, radius, Offset(x, y))
        }
    }
}

private val BEAT = Color(1f, 0.82f, 0.2f)

/** The tiles as Rust laid them out, each picture filling its tile. */
@Composable
private fun Film(tiles: List<Tile>, thumbs: Map<String, ImageBitmap>, shift: Float, modifier: Modifier) {
    Canvas(modifier.benchDraw("film")) {
        val empty = Palette.white(0.16)
        for (tile in tiles) {
            val left = (tile.left.toFloat() - shift).dp.toPx()
            val width = tile.width.toFloat().dp.toPx()
            if (left + width < 0f || left > size.width) continue
            val image = thumbs[tile.key]
            if (image == null || image.width <= 0 || image.height <= 0) {
                drawRect(empty, Offset(left, 0f), Size(width, size.height))
                continue
            }
            val x = left.roundToInt()
            val drawnWidth = (left + width).roundToInt() - x
            val drawnHeight = size.height.roundToInt()
            if (drawnWidth <= 0 || drawnHeight <= 0) continue
            val fit = max(drawnWidth.toFloat() / image.width, drawnHeight.toFloat() / image.height)
            val sourceWidth = (drawnWidth / fit).roundToInt().coerceIn(1, image.width)
            val sourceHeight = (drawnHeight / fit).roundToInt().coerceIn(1, image.height)
            drawImage(
                image,
                srcOffset = IntOffset((image.width - sourceWidth) / 2, (image.height - sourceHeight) / 2),
                srcSize = IntSize(sourceWidth, sourceHeight),
                dstOffset = IntOffset(x, 0),
                dstSize = IntSize(drawnWidth, drawnHeight),
            )
        }
    }
}

/**
 * The clip's waveform: bars from the middle of an audio clip, from the
 * foot of a video's band. Dim when the row is muted.
 */
@Composable
private fun Sound(wave: Wave?, height: Float, shift: Float, modifier: Modifier) {
    if (wave == null) return
    val under = wave.underPicture
    val band = Color.Black.copy(alpha = 0.45f)
    if (wave.levels.isEmpty()) {
        if (under) Box(modifier.fillMaxWidth().height(BAND.dp).background(band))
        return
    }
    val tall = if (under) BAND else height
    Canvas(
        modifier
            .fillMaxWidth()
            .height(tall.dp)
            .then(if (under) Modifier.background(band) else Modifier),
    ) {
        val unit = 1.dp.toPx()
        val path = Path()
        val left = wave.first.toLong().toFloat() - shift
        val reach = if (under) size.height - 2 * unit else size.height * 0.8f
        wave.levels.forEachIndexed { index, level ->
            val x = left + index
            if (x >= -1f && x * unit <= size.width) {
                val bar = max(level * reach, unit)
                val top = if (under) size.height - bar else (size.height - bar) / 2
                path.addRect(Rect(x * unit, top, x * unit + unit, top + bar))
            }
        }
        drawPath(path, Color.White.copy(alpha = if (wave.muted) 0.25f else 0.7f))
    }
}

/** Dp the edge of a card behind a stacked clip shows above it, its ring included. */
private const val STACK_RISE = 2f

/** Dp of the ring that sets a clip apart on a row of several lanes. */
private const val STACK_RING = 0.6f

/** Dp that edge is set in from each side of the clip. */
private const val STACK_INSET = 4f

private fun fill(kind: LaneKind): Color = when (kind) {
    LaneKind.VIDEO -> VIDEO_FILL
    LaneKind.AUDIO -> Color(29, 54, 94)
    LaneKind.TEXT -> Color(120, 84, 40)
    else -> Palette.white(0.3)
}

/** A main clip folded to a square while the row is reordered. */
@Composable
private fun SquareClip(clip: Clip, tile: Tile?, thumbs: Map<String, ImageBitmap>, modifier: Modifier) {
    val image = tile?.let { thumbs[it.key] }
    Box(modifier.clip(RoundedCornerShape(6.dp))) {
        if (image != null) {
            Image(
                image,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize(),
            )
        } else {
            Box(
                Modifier
                    .fillMaxSize()
                    .background(VIDEO_FILL)
                    .padding(3.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    clip.name,
                    color = Color.White.copy(alpha = 0.8f),
                    fontSize = 9.sp,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

/** A keyframe's mark on the selected clip. */
@Composable
private fun KeyDiamond(modifier: Modifier) {
    Box(modifier.size(DIAMOND.dp), contentAlignment = Alignment.Center) {
        Box(
            Modifier
                .size((DIAMOND / 1.414f).dp)
                .rotate(45f)
                .background(Color(1f, 0.3f, 0.45f))
                .border(1.5.dp, Color.White),
        )
    }
}
