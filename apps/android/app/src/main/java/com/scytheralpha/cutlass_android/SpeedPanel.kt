package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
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
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.math.BigDecimal
import java.math.MathContext
import java.util.Locale
import kotlin.math.abs
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.ClipSpeed
import uniffi.cutlass_ffi_bindings.CurvePoint
import uniffi.cutlass_ffi_bindings.addCurvePoint
import uniffi.cutlass_ffi_bindings.curveHeight
import uniffi.cutlass_ffi_bindings.curveLine
import uniffi.cutlass_ffi_bindings.curvePointNear
import uniffi.cutlass_ffi_bindings.curveSpeedOfHeight
import uniffi.cutlass_ffi_bindings.dragCurvePoint
import uniffi.cutlass_ffi_bindings.evenSpeedCurve
import uniffi.cutlass_ffi_bindings.removeCurvePoint
import uniffi.cutlass_ffi_bindings.speedAt
import uniffi.cutlass_ffi_bindings.speedCurvePresets
import uniffi.cutlass_ffi_bindings.speedPosition

/** How `clip` plays, or null for a clip with no speed. */
fun EditorModel.clipSpeed(clip: String): ClipSpeed? = reading("speed:$clip", fallback = null) { it.speed(clip) }

/** How long `clip` would run on `curve`; null when it cannot. */
fun EditorModel.speedLength(clip: String, curve: List<CurvePoint>): Long? =
    reading("speedLength:$clip", also = curve, fallback = null) { it.speedLength(clip, curve) }

fun EditorModel.setSpeedCurve(clip: String, curve: List<CurvePoint>) {
    pause()
    edit { it.setSpeedCurve(clip, curve) }
}

fun EditorModel.setSpeedPreset(clip: String, id: String) {
    pause()
    edit { it.setSpeedPreset(clip, id) }
}

fun EditorModel.setChangePitch(clip: String, on: Boolean) = edit { it.setChangePitch(clip, on) }

private enum class SpeedTab(val label: String) { NORMAL("Normal"), CURVE("Curve") }

/**
 * Speed: Normal plays the clip at one speed from 0.1× to 100×; Curve runs
 * a video on a preset or a curve shaped point by point. The clip's length
 * before and after shows on top, and whether the pitch follows the speed.
 */
@Composable
fun SpeedPanel(model: EditorModel, clip: Clip, done: () -> Unit) {
    // Read again after every edit, undo included.
    val speed = model.clipSpeed(clip.id)
    // Chosen when the speed comes in: the first read of a clip starts at null.
    var tab by remember(clip.id, speed == null) {
        mutableStateOf(if (speed?.curve?.isNotEmpty() == true) SpeedTab.CURVE else SpeedTab.NORMAL)
    }
    PanelFrame(title = "Speed", close = done) {
        if (speed?.takesCurve == true) {
            Segmented(SpeedTab.entries, tab, { it.label }) { tab = it }
        }
        if (speed != null) {
            if (tab == SpeedTab.CURVE && speed.takesCurve) {
                CurvePage(model, clip, speed)
            } else {
                NormalPage(model, clip, speed)
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("Change audio pitch", fontSize = 13.sp, modifier = Modifier.weight(1f))
                Switch(
                    checked = speed.changePitch,
                    onCheckedChange = { model.setChangePitch(clip.id, it) },
                    colors = switchColors(),
                    modifier = Modifier.semantics { contentDescription = "Change audio pitch" },
                )
            }
        }
    }
}

@Composable
internal fun switchColors() = SwitchDefaults.colors(
    checkedThumbColor = Palette.accentInk,
    checkedTrackColor = Palette.accent,
    checkedBorderColor = Palette.accent,
    uncheckedThumbColor = Color.White,
    uncheckedTrackColor = Palette.white(0.3),
    uncheckedBorderColor = Palette.white(0.3),
)

/** Two or more choices side by side, the chosen one raised. */
@Composable
internal fun <T> Segmented(choices: List<T>, chosen: T, label: (T) -> String, choose: (T) -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .height(32.dp)
            .background(Palette.white(0.19), CircleShape)
            .padding(2.dp),
    ) {
        for (choice in choices) {
            val on = choice == chosen
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxSize()
                    .background(if (on) Palette.white(0.4) else Color.Transparent, CircleShape)
                    .clickable { choose(choice) }
                    .semantics {
                        role = Role.Tab
                        selected = on
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    label(choice),
                    fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.SemiBold else FontWeight.Medium,
                    color = Color.White,
                )
            }
        }
    }
}

/** "Duration a → b", with a value on the right. */
@Composable
private fun LengthLine(before: Long, after: Long, trailing: String?) {
    Row(
        // Read as one line, as iOS combines it.
        Modifier.fillMaxWidth().semantics(mergeDescendants = true) {},
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        val dim = Color.White.copy(alpha = 0.55f)
        Text("Duration", style = speedDigits(13), color = dim)
        Text(speedSeconds(before), style = speedDigits(13), color = dim)
        HugeIcon("arrowRight", size = 14.dp, tint = Palette.accent)
        Text(speedSeconds(after), style = speedDigits(13))
        Spacer(Modifier.weight(1f))
        if (trailing != null) Text(trailing, style = speedDigits(13, FontWeight.SemiBold))
    }
}

/** The speeds labelled under the scale, the same distance apart. */
private val speedMarks = listOf(0.1, 1.0, 2.0, 5.0, 10.0, 100.0)

/** Space at each end of the scale, so its end labels fit. */
private val speedInset = 20.dp

/** One speed on a scale whose marks sit the same distance apart. */
@Composable
private fun NormalPage(model: EditorModel, clip: Clip, speed: ClipSpeed) {
    var position by remember { mutableDoubleStateOf(speedPosition(speed.speed)) }
    LaunchedEffect(speed.speed) { position = speedPosition(speed.speed) }
    // The source length stays; the timeline length follows the speed.
    val newLength = (speed.sourceUs.toDouble() / maxOf(speedAt(position), 0.01)).toLong()
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        LengthLine(speed.sourceUs, newLength, speedLabel(speedAt(position)))
        if (speed.curve.isNotEmpty()) {
            Text(
                "The clip runs on a curve; a speed here replaces it.",
                fontSize = 12.sp,
                color = Color.White.copy(alpha = 0.55f),
            )
        }
        SpeedScale(
            position = position,
            move = { position = it },
            commit = { model.setSpeed(clip.id, speedAt(position)) },
        )
    }
}

/**
 * The scale: minor ticks, a major one at each mark with its label under
 * it, and a ringed thumb. A tap anywhere moves the thumb there, and a drag
 * along the scale moves it with the finger. A drag up or down is left to
 * the panel, which scrolls where the screen is short: taken here from the
 * first touch, a swipe to reach the rows below set a speed instead.
 */
@Composable
private fun SpeedScale(position: Double, move: (Double) -> Unit, commit: () -> Unit) {
    val measurer = rememberTextMeasurer()
    val labelStyle = speedDigits(12).copy(color = Color.White.copy(alpha = 0.75f))
    val label = speedLabel(speedAt(position))
    val latestMove by rememberUpdatedState(move)
    val latestCommit by rememberUpdatedState(commit)
    Canvas(
        Modifier
            .fillMaxWidth()
            .height(58.dp)
            .semantics {
                contentDescription = "Speed"
                stateDescription = label
                progressBarRangeInfo = ProgressBarRangeInfo(position.toFloat(), 0f..1f)
                setProgress { target ->
                    val step = 0.2 / 7
                    val next = position + if (target > position) step else -step
                    move(next.coerceIn(0.0, 1.0))
                    commit()
                    true
                }
            }
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val inset = speedInset.toPx()
                    val width = size.width - 2 * inset
                    val snap = 8.dp.toPx()
                    val slop = viewConfiguration.touchSlop
                    fun follow(x: Float) {
                        if (width <= 0f) return
                        val fraction = ((x - inset) / width).coerceIn(0f, 1f).toDouble()
                        latestMove(speedSnapped(fraction, width, snap))
                    }
                    // Whose the touch is: not known until it has moved or lifted.
                    var ours = false
                    while (true) {
                        val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                        if (!ours) {
                            // Something else took it, as the panel's scroll does.
                            if (change.isConsumed) break
                            when (touchGoes(change.position - down.position, slop, change.pressed)) {
                                TouchGoes.UNDECIDED -> continue
                                TouchGoes.AWAY -> break
                                TouchGoes.HERE -> ours = true
                            }
                        }
                        change.consume()
                        follow(change.position.x)
                        if (!change.pressed) break
                    }
                    if (ours) latestCommit()
                }
            },
    ) {
        val inset = speedInset.toPx()
        val width = size.width - 2 * inset
        val minors = 35
        for (index in 0..minors) {
            val major = index % 7 == 0
            val x = inset + width * index / minors
            drawLine(
                color = Color.White.copy(alpha = if (major) 0.8f else 0.35f),
                start = Offset(x, (if (major) 6 else 10).dp.toPx()),
                end = Offset(x, (if (major) 26 else 22).dp.toPx()),
                strokeWidth = 1.5.dp.toPx(),
            )
        }
        for ((index, mark) in speedMarks.withIndex()) {
            val x = inset + width * index / (speedMarks.size - 1)
            val text = measurer.measure(speedLabel(mark), labelStyle)
            drawText(
                text,
                topLeft = Offset(x - text.size.width / 2f, size.height - 8.dp.toPx() - text.size.height / 2f),
            )
        }
        val thumb = Offset(inset + width * position.toFloat(), 4.dp.toPx() + 12.dp.toPx())
        drawCircle(Palette.tools, radius = 12.dp.toPx(), center = thumb)
        drawCircle(
            Palette.accent,
            radius = 12.dp.toPx() - 1.5.dp.toPx(),
            center = thumb,
            style = Stroke(width = 3.dp.toPx()),
        )
    }
}

/** Whose a touch on a control inside a panel that scrolls up and down is. */
internal enum class TouchGoes {
    /** It has neither moved far enough nor lifted. */
    UNDECIDED,

    /** The control's: a tap, or a drag along it. */
    HERE,

    /** The panel's: a drag up or down. */
    AWAY,
}

/**
 * Whose a touch that has moved by `moved` since it landed is, on a control
 * dragged sideways: `slop` is how far a finger may move and still be a tap.
 */
internal fun touchGoes(moved: Offset, slop: Float, pressed: Boolean): TouchGoes {
    val along = abs(moved.x)
    val across = abs(moved.y)
    return when {
        along <= slop && across <= slop -> if (pressed) TouchGoes.UNDECIDED else TouchGoes.HERE
        along >= across -> TouchGoes.HERE
        else -> TouchGoes.AWAY
    }
}

/** A position within 8 points of a mark lands on the mark. */
private fun speedSnapped(position: Double, width: Float, snap: Float): Double {
    val gaps = (speedMarks.size - 1).toDouble()
    val nearest = Math.round(position * gaps) / gaps
    return if (abs(nearest - position) * width < snap) nearest else position
}

/** The curve presets; they never change. */
private val curvePresets by lazy { speedCurvePresets() }

/** The curve's yellow, the dark-mode system yellow the iPhone draws it in. */
private val curveYellow = Color(0xFFFFD60A)

/** The presets, Custom, and the graph to shape the curve on. */
@Composable
private fun CurvePage(model: EditorModel, clip: Clip, speed: ClipSpeed) {
    // The curve while a finger moves a point; null shows the stored one.
    var dragged by remember { mutableStateOf<List<CurvePoint>?>(null) }
    // The point the finger holds or last held.
    var held by remember { mutableStateOf<Int?>(null) }
    // The curve this page last sent; any other one (an undo) lets go of
    // the held point, which may now name another.
    var sent by remember { mutableStateOf<List<CurvePoint>?>(null) }
    LaunchedEffect(speed.curve) { if (speed.curve != sent) held = null }

    val curve = dragged ?: speed.curve
    val heldIndex = held?.takeIf { it in curve.indices }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        LengthLine(
            speed.sourceUs,
            model.speedLength(clip.id, curve) ?: speed.lengthUs,
            heldIndex?.let { speedLabel(curve[it].y) },
        )
        Row(
            Modifier
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            CurveTile("None", null, speed.curve.isEmpty()) {
                held = null
                model.setSpeedCurve(clip.id, emptyList())
            }
            for (preset in curvePresets) {
                CurveTile(preset.label, preset.points, speed.preset == preset.id) {
                    held = null
                    model.setSpeedPreset(clip.id, preset.id)
                }
            }
            CurveTile("Custom", evenSpeedCurve(), speed.curve.isNotEmpty() && speed.preset.isEmpty()) {
                if (speed.curve.isNotEmpty() && speed.preset.isEmpty()) return@CurveTile
                held = null
                model.setSpeedCurve(clip.id, speed.curve.ifEmpty { evenSpeedCurve() })
            }
        }
        if (curve.isEmpty()) {
            Box(Modifier.fillMaxWidth().heightIn(min = 120.dp), contentAlignment = Alignment.Center) {
                Text(
                    "Pick a curve to speed the clip up and slow it down as it plays.",
                    fontSize = 12.sp,
                    textAlign = TextAlign.Center,
                    color = Color.White.copy(alpha = 0.55f),
                )
            }
        } else {
            CurveGraph(
                curve = curve,
                held = heldIndex,
                take = { index, points ->
                    held = index
                    dragged = points
                },
                shape = { dragged = it },
                end = {
                    dragged?.let { shaped ->
                        dragged = null
                        sent = shaped
                        model.setSpeedCurve(clip.id, shaped)
                    }
                },
                tap = { x ->
                    val added = addCurvePoint(speed.curve, x) ?: return@CurveGraph
                    held = added.indexOfFirst { abs(it.x - x) < 1e-9 }.takeIf { it >= 0 }
                    sent = added
                    model.setSpeedCurve(clip.id, added)
                },
            )
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Reset",
                    fontSize = 12.sp,
                    color = Palette.accent,
                    modifier = Modifier
                        .clickable {
                            held = null
                            model.setSpeedCurve(clip.id, evenSpeedCurve())
                        }
                        .semantics { role = Role.Button }
                        .padding(vertical = 4.dp),
                )
                Spacer(Modifier.weight(1f))
                if (heldIndex != null && heldIndex > 0 && heldIndex < curve.size - 1) {
                    Text(
                        "Delete point",
                        fontSize = 12.sp,
                        color = Palette.accent,
                        modifier = Modifier
                            .clickable {
                                removeCurvePoint(curve, heldIndex.toUInt())?.let { left ->
                                    held = null
                                    model.setSpeedCurve(clip.id, left)
                                }
                            }
                            .semantics { role = Role.Button }
                            .padding(vertical = 4.dp),
                    )
                } else {
                    Text(
                        "Tap to add a point, drag one to shape it.",
                        fontSize = 12.sp,
                        color = Color.White.copy(alpha = 0.55f),
                    )
                }
            }
        }
    }
}

@Composable
private fun CurveTile(label: String, points: List<CurvePoint>?, chosen: Boolean, pick: () -> Unit) {
    Column(
        Modifier
            .width(60.dp)
            .clickable(onClick = pick)
            .semantics {
                contentDescription = label
                selected = chosen
            },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        val shape = RoundedCornerShape(8.dp)
        Box(
            Modifier
                .size(width = 56.dp, height = 44.dp)
                .background(Palette.raised, shape)
                .border(2.dp, if (chosen) Palette.accent else Color.Transparent, shape),
            contentAlignment = Alignment.Center,
        ) {
            if (points != null) {
                Canvas(Modifier.fillMaxSize()) {
                    val rect = Rect(6.dp.toPx(), 8.dp.toPx(), size.width - 6.dp.toPx(), size.height - 8.dp.toPx())
                    drawPath(curvePath(points, rect), curveYellow, style = Stroke(1.5.dp.toPx()))
                }
            } else {
                HugeIcon("unavailable", size = 18.dp, tint = Color.White.copy(alpha = 0.6f))
            }
        }
        Text(label, fontSize = 11.sp, maxLines = 1, color = Color.White)
    }
}

private fun curvePlace(point: CurvePoint, rect: Rect): Offset = Offset(
    rect.left + point.x.toFloat() * rect.width,
    rect.bottom - curveHeight(point.y).toFloat() * rect.height,
)

/** The curve's line, from Rust: an S between points, level at each. */
private fun curvePath(points: List<CurvePoint>, rect: Rect): Path = Path().apply {
    curveLine(points).forEachIndexed { index, step ->
        val x = rect.left + step.x.toFloat() * rect.width
        val y = rect.bottom - step.y.toFloat() * rect.height
        if (index == 0) moveTo(x, y) else lineTo(x, y)
    }
}

/**
 * The curve on guides at 10×, 1× and 0.1×. A finger landing on a point,
 * within reach of it both ways, takes it and drags it; a tap above or
 * below a point chooses it, and a tap off the points adds one. Any other
 * drag is left to the panel, which scrolls where the screen is short: the
 * graph is as wide as the panel, and when it took every touch a swipe over
 * it scrolled nothing and dragged whichever point was above or below.
 */
@Composable
private fun CurveGraph(
    curve: List<CurvePoint>,
    held: Int?,
    take: (Int, List<CurvePoint>) -> Unit,
    shape: (List<CurvePoint>) -> Unit,
    end: () -> Unit,
    tap: (Double) -> Unit,
) {
    val measurer = rememberTextMeasurer()
    val guideStyle = TextStyle(fontSize = 11.sp, color = Color.White.copy(alpha = 0.5f))
    val latestCurve by rememberUpdatedState(curve)
    val latestTake by rememberUpdatedState(take)
    val latestShape by rememberUpdatedState(shape)
    val latestEnd by rememberUpdatedState(end)
    val latestTap by rememberUpdatedState(tap)
    Canvas(
        Modifier
            .fillMaxWidth()
            .height(130.dp)
            .background(Palette.white(0.08), RoundedCornerShape(8.dp))
            .semantics { contentDescription = "Speed curve" }
            .pointerInput(Unit) {
                awaitEachGesture {
                    val pad = 10.dp.toPx()
                    val rect = Rect(pad, pad, size.width - pad, size.height - pad)
                    fun share(x: Float) = ((x - rect.left) / rect.width).coerceIn(0f, 1f).toDouble()
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val start = down.position
                    val reach = 22.dp.toPx()
                    var holding: Int? = null
                    var shaped: List<CurvePoint>? = null
                    // The point above, below or under the finger.
                    val column = curvePointNear(latestCurve, share(start.x), (reach / rect.width).toDouble())?.toInt()
                    val near = column?.takeIf { index ->
                        latestCurve.getOrNull(index)?.let { abs(curvePlace(it, rect).y - start.y) <= reach } == true
                    }
                    if (near != null) {
                        down.consume()
                        holding = near
                        shaped = latestCurve
                        latestTake(near, latestCurve)
                    }
                    var last = start
                    // The touch went on to something else, as the panel's scroll.
                    var taken = false
                    while (true) {
                        val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                        val index = holding
                        if (index == null) {
                            // Off the points nothing is taken, so a drag scrolls the panel.
                            if (change.isConsumed) taken = true
                            last = change.position
                            if (!change.pressed) break
                            continue
                        }
                        change.consume()
                        if (!change.pressed) break
                        last = change.position
                        val now = shaped ?: continue
                        val up = (rect.bottom - last.y) / rect.height
                        dragCurvePoint(now, index.toUInt(), share(last.x), curveSpeedOfHeight(up.toDouble()))?.let {
                            shaped = it
                            latestShape(it)
                        }
                    }
                    if (holding != null) {
                        latestEnd()
                    } else if (!taken) {
                        val moved = abs(last.x - start.x) + abs(last.y - start.y)
                        if (moved < 6.dp.toPx()) {
                            if (column != null) {
                                latestTake(column, latestCurve)
                                latestEnd()
                            } else {
                                latestTap(share(last.x))
                            }
                        }
                    }
                }
            },
    ) {
        val pad = 10.dp.toPx()
        val rect = Rect(pad, pad, size.width - pad, size.height - pad)
        for ((guideSpeed, label) in listOf(10.0 to "10×", 1.0 to "1×", 0.1 to "0.1×")) {
            val y = rect.bottom - curveHeight(guideSpeed).toFloat() * rect.height
            drawLine(
                Color.White.copy(alpha = if (guideSpeed == 1.0) 0.35f else 0.15f),
                Offset(rect.left, y),
                Offset(rect.right, y),
                strokeWidth = 1.dp.toPx(),
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 4.dp.toPx())),
            )
            val text = measurer.measure(label, guideStyle)
            val middle = y + (if (guideSpeed == 10.0) 8 else -8).dp.toPx()
            drawText(
                text,
                topLeft = Offset(rect.left + 14.dp.toPx() - text.size.width / 2f, middle - text.size.height / 2f),
            )
        }
        drawPath(curvePath(curve, rect), curveYellow, style = Stroke(2.dp.toPx()))
        curve.forEachIndexed { index, point -> drawDot(curvePlace(point, rect), index == held) }
    }
}

private fun DrawScope.drawDot(at: Offset, held: Boolean) {
    drawCircle(if (held) Color.White else Color.Black, radius = 6.dp.toPx(), center = at)
    drawCircle(Color.White, radius = 6.dp.toPx(), center = at, style = Stroke(2.dp.toPx()))
}

private fun speedSeconds(micros: Long): String = String.format(Locale.ROOT, "%.1fs", micros / 1_000_000.0)

/** `2×`, or `0.5×`: whole speeds without a point, others as C's `%g` writes them. */
private fun speedLabel(speed: Double): String {
    val text = if (speed == Math.rint(speed)) {
        speed.toLong().toString()
    } else {
        BigDecimal(speed).round(MathContext(6)).stripTrailingZeros().toPlainString()
    }
    return "$text×"
}

/** A size in points with figures of one width, as `monospacedDigit()` gives. */
private fun speedDigits(size: Int, weight: FontWeight? = null) =
    TextStyle(fontSize = size.sp, fontWeight = weight, fontFeatureSettings = "tnum")
