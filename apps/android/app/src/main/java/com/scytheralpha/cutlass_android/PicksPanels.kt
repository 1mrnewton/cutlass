package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.BodyPart
import uniffi.cutlass_ffi_bindings.PickRowInfo
import uniffi.cutlass_ffi_bindings.PickTarget
import uniffi.cutlass_ffi_bindings.RemoveBgMode

/** A row of choices, one picked, as Stabilize lays them out. */
@Composable
private fun <T> Choices(choices: List<Pair<T, String>>, chosen: T?, pick: (T) -> Unit) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for ((value, name) in choices) {
            val on = chosen == value
            val shape = RoundedCornerShape(8.dp)
            Box(
                Modifier
                    .weight(1f)
                    .heightIn(min = 34.dp)
                    .background(if (on) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), shape)
                    .border(1.dp, if (on) Palette.accent else Color.Transparent, shape)
                    .clickable { if (!on) pick(value) }
                    .semantics {
                        role = Role.Button
                        selected = on
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text(name, fontSize = 13.sp, fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal, maxLines = 1)
            }
        }
    }
}

@Composable
private fun Action(name: String, enabled: Boolean = true, strong: Boolean = false, color: Color = Color.White, act: () -> Unit) {
    Text(
        name,
        fontSize = 13.sp,
        fontWeight = if (strong) FontWeight.SemiBold else FontWeight.Normal,
        color = if (enabled) color else color.copy(alpha = 0.35f),
        modifier = Modifier
            .clickable(enabled = enabled, onClick = act)
            .semantics { role = Role.Button }
            .padding(horizontal = 8.dp, vertical = 6.dp),
    )
}

@Composable
private fun Hint(text: String) {
    Text(text, fontSize = 12.sp, color = Color.White.copy(alpha = 0.6f), modifier = Modifier.fillMaxWidth())
}

/** A slider row as Chroma key lays them out; the change is sent when the finger lifts. */
@Composable
private fun PickSlider(name: String, current: Double, send: (Double) -> Unit) {
    var value by remember(current) { mutableFloatStateOf(current.toFloat()) }
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(name, fontSize = 13.sp, modifier = Modifier.width(68.dp))
        Slider(
            value = value,
            onValueChange = { value = it },
            onValueChangeFinished = { send(value.toDouble()) },
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Palette.white(0.3),
            ),
            modifier = Modifier
                .weight(1f)
                .semantics { contentDescription = name },
        )
        Text("${(value * 100).roundToInt()}", fontSize = 13.sp, modifier = Modifier.width(32.dp), textAlign = TextAlign.End)
    }
}

/** A picking job under way in a panel: its share and a Stop. The screen stays on meanwhile. */
@Composable
internal fun PicksProgress(model: EditorModel, work: PicksWork) {
    val view = LocalView.current
    DisposableEffect(view) {
        view.keepScreenOn = true
        onDispose { view.keepScreenOn = false }
    }
    Column(
        Modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val percent = work.fraction?.let { " ${(it * 100).roundToInt()}%" } ?: "…"
        Text(
            (if (work.tool == "Download") "Downloading the models" else "${work.tool}: ${work.stage}") + percent,
            style = TextStyle(fontSize = 13.sp, fontFeatureSettings = "tnum"),
        )
        LinearProgressIndicator(
            progress = { (work.fraction ?: 0.0).toFloat() },
            color = Palette.accent,
            trackColor = Palette.white(0.3),
            strokeCap = StrokeCap.Round,
            gapSize = 0.dp,
            drawStopIndicator = {},
            modifier = Modifier.fillMaxWidth(),
        )
        Action("Stop", strong = true, color = Color(0xFFFF453A)) { model.stopPicks() }
    }
}

private fun seconds(us: Long) = String.format(Locale.ROOT, "%.1fs", us / 1e6)

/** Select by taps or paint, keep or take out, the brush, and Undo, Clear and Apply. */
@Composable
private fun PickingTools(model: EditorModel, clip: String, target: PickTarget) {
    val state = model.picks
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Box(Modifier.weight(1f)) {
                Choices(listOf(PickFinger.SELECT to "Select", PickFinger.PAINT to "Paint"), state.finger) { state.finger = it }
            }
            Box(Modifier.weight(1f)) {
                Choices(listOf(true to (if (target == PickTarget.KEEP) "Keep" else "Take out"), false to "Erase"), state.keep) {
                    state.keep = it
                }
            }
        }
        if (state.finger == PickFinger.PAINT) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.weight(1f)) { PickSlider("Brush", state.brush) { state.brush = it } }
                Action(if (state.smart) "Smart on" else "Smart off") { state.smart = !state.smart }
            }
        }
        Hint(
            when {
                state.selecting -> "Selecting…"
                state.finger == PickFinger.PAINT ->
                    if (state.strokes.isEmpty()) "Paint over it on the preview" else "${state.strokes.size} strokes"
                state.taps.isEmpty() -> "Tap what to ${if (target == PickTarget.KEEP) "keep" else "take out"}"
                else -> "${state.taps.size} taps" + (state.lastSelectMs?.let { " · $it ms" } ?: "")
            },
        )
        Row(verticalAlignment = Alignment.CenterVertically) {
            Action("Undo", enabled = state.hasPicks) { model.undoPickMark(clip) }
            Action("Clear", enabled = state.hasPicks) { model.clearPickMarks(clip) }
            Spacer(Modifier.weight(1f))
            Action("Cancel") {
                model.clearPickMarks(clip)
                state.finger = null
            }
            Action("Apply", enabled = state.hasPicks && !state.selecting, strong = true) { model.applyPicks(clip, target) }
        }
    }
}

/** The picks a clip has, each on its frame: tap to go there, × to take it out. */
@Composable
private fun RowScope.PickRows(model: EditorModel, clip: String, target: PickTarget, rows: List<PickRowInfo>) {
    Row(
        Modifier
            .weight(1f)
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        for (row in rows) {
            Row(
                Modifier
                    .height(28.dp)
                    .background(Color.White.copy(alpha = 0.08f), CircleShape)
                    .padding(horizontal = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Action(row.atUs?.let(::seconds) ?: "off the clip", enabled = row.atUs != null) { row.atUs?.let(model::seek) }
                Action("×") { model.removePick(clip, target, row.frameUs) }
            }
        }
    }
}

/**
 * Remove BG: Auto removal cuts people out; Custom removal keeps what is
 * tapped or painted on a frame, followed through the clip.
 */
@Composable
fun RemoveBgPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val state = model.removeBgState(clip)
    val picks = model.picks
    val work = picks.work
    val close = {
        if (picks.hasPicks) model.clearPickMarks(clip)
        picks.reset()
        done()
    }
    LaunchedEffect(Unit) { model.timeFollowing() }
    PanelFrame(title = "Remove BG", close = close) {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            when {
                work != null && (work.clip == clip || work.tool == "Download") -> PicksProgress(model, work)
                state == null -> Hint("Only a video or a photo can have its background removed")
                else -> {
                    Choices(
                        // Custom follows a video only on a phone quick enough for it.
                        listOfNotNull(
                            RemoveBgMode.OFF to "Off",
                            RemoveBgMode.AUTO to "Auto",
                            (RemoveBgMode.CUSTOM to "Custom").takeIf { state.customOffered || state.mode == RemoveBgMode.CUSTOM },
                        ),
                        if (picks.finger != null) RemoveBgMode.CUSTOM else state.mode,
                    ) { mode ->
                        when (mode) {
                            RemoveBgMode.OFF -> model.clearRemoveBg(clip)
                            RemoveBgMode.AUTO -> model.setAutoRemoval(clip, true)
                            RemoveBgMode.CUSTOM -> model.startPicking(PickTarget.KEEP)
                        }
                    }
                    if (picks.finger != null) {
                        PickingTools(model, clip, PickTarget.KEEP)
                    } else if (state.mode == RemoveBgMode.CUSTOM) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            PickRows(model, clip, PickTarget.KEEP, state.picks)
                            Action("Add", strong = true) { model.startPicking(PickTarget.KEEP) }
                        }
                    }
                    if (state.mode != RemoveBgMode.OFF && picks.finger == null) {
                        if (!state.made) {
                            Action("Cut the clip", strong = true) {
                                // Auto needs its own model, not the ones Custom selects and follows with.
                                if (state.mode == RemoveBgMode.AUTO) model.setAutoRemoval(clip, true) else model.makePicked(clip, PickTarget.KEEP)
                            }
                        }
                        PickSlider("Feather", state.feather) { model.setRemoveBgEdge(clip, it, state.cleanUp) }
                        PickSlider("Clean up", state.cleanUp) { model.setRemoveBgEdge(clip, state.feather, it) }
                    }
                }
            }
        }
    }
}

/**
 * AI remove: tap or paint what to take out on a frame; it is followed
 * through the clip and filled from the frames around it.
 */
@Composable
fun AiRemovePanel(model: EditorModel, clip: String, done: () -> Unit) {
    val state = model.aiRemoveState(clip)
    val picks = model.picks
    val work = picks.work
    val close = {
        if (picks.hasPicks) model.clearPickMarks(clip)
        picks.reset()
        done()
    }
    PanelFrame(title = "AI remove", close = close) {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            when {
                work != null && (work.clip == clip || work.tool == "Download") -> PicksProgress(model, work)
                state == null -> Hint("Only a video clip can have things taken out")
                picks.finger != null -> PickingTools(model, clip, PickTarget.REMOVE)
                else -> {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (state.picks.isEmpty()) {
                            Box(Modifier.weight(1f)) { Hint("Tap or paint what to take out") }
                        } else {
                            PickRows(model, clip, PickTarget.REMOVE, state.picks)
                        }
                        Action(if (state.picks.isEmpty()) "Pick" else "Add", strong = true) { model.startPicking(PickTarget.REMOVE) }
                    }
                    if (state.on) {
                        if (!state.made) Action("Fill the clip", strong = true) { model.makePicked(clip, PickTarget.REMOVE) }
                        PickSlider("Grow", state.grow) { model.setAiRemoveGrow(clip, it) }
                        Action("Turn off", color = Color(0xFFFF453A)) { model.clearAiRemove(clip) }
                    }
                }
            }
        }
    }
}

/** Tracking, on the item that moves: it follows a face, a body, a hand or a boxed region of the video under it. */
@Composable
fun TrackingPanel(model: EditorModel, item: String, done: () -> Unit) {
    val following = model.followState(item)
    val picks = model.picks
    val work = picks.work
    LaunchedEffect(item) { model.startTrackBox(item) }
    PanelFrame(title = "Tracking", close = {
        picks.reset()
        done()
    }) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            when {
                work != null && (work.clip == item || work.tool == "Download") -> PicksProgress(model, work)
                following != null -> {
                    Hint("This follows the video under it")
                    Row {
                        Action("Track again", strong = true) {
                            model.stopFollowing(item)
                            model.startTrackBox(item)
                        }
                        Spacer(Modifier.weight(1f))
                        Action("Stop following", strong = true, color = Color(0xFFFF453A)) { model.stopFollowing(item) }
                    }
                }
                else -> {
                    val chosen = when (picks.finger) {
                        PickFinger.TAP_BOX -> "tap"
                        PickFinger.BOX -> "box"
                        else -> null
                    }
                    Choices(
                        listOf("face" to "Face", "body" to "Body", "hand" to "Hand", "tap" to "Tap", "box" to "Box"),
                        chosen,
                    ) { choice ->
                        when (choice) {
                            "face" -> model.findTrackPart(item, BodyPart.FACE)
                            "body" -> model.findTrackPart(item, BodyPart.BODY)
                            "hand" -> model.findTrackPart(item, BodyPart.HAND)
                            "tap" -> model.withPickModels(uniffi.cutlass_ffi_bindings.PickFeature.TRACKING) {
                                picks.finger = PickFinger.TAP_BOX
                            }
                            else -> {
                                picks.finger = PickFinger.BOX
                                if (picks.box == null) model.startTrackBox(item)
                            }
                        }
                    }
                    Hint(
                        when {
                            picks.finding -> "Finding…"
                            picks.finger == PickFinger.TAP_BOX -> "Tap what to follow"
                            picks.finger == PickFinger.BOX -> "Drag a box around what to follow, then Track"
                            else -> "Pick what to follow"
                        },
                    )
                    Action("Track", enabled = picks.box != null && !picks.finding, strong = true) { model.trackItem(item) }
                }
            }
        }
    }
}
