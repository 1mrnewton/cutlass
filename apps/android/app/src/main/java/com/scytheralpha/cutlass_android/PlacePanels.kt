package com.scytheralpha.cutlass_android

import android.content.Context
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectDragGesturesAfterLongPress
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.runtime.key
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.zIndex
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.LayerCard
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.ClipPlace
import uniffi.cutlass_ffi_bindings.LayerStep
import uniffi.cutlass_ffi_bindings.PlaceChange
import uniffi.cutlass_ffi_bindings.maxMoveBlur
import uniffi.cutlass_ffi_bindings.placeScaleRange

/** Where `clip` sits at the playhead; null for a clip with no place on the canvas. */
fun EditorModel.place(clip: String): ClipPlace? {
    val at = playheadUs
    return reading("place:$clip", atPlayhead = true, fallback = null) { it.place(clip, at) }
}

fun EditorModel.setPlace(clip: String, change: PlaceChange) {
    pause()
    val at = playheadUs
    edit { it.setPlace(clip, at, change) }
}

/**
 * Put `clip` at a typed X or Y. The other one stays what the project has at
 * the playhead: the one on screen can be a moment old.
 */
fun EditorModel.setPosition(clip: String, x: Double? = null, y: Double? = null) {
    pause()
    val at = playheadUs
    edit {
        val now = it.place(clip, at)
        if (now != null) it.setPlace(clip, at, PlaceChange.Position(x ?: now.x, y ?: now.y))
    }
}

fun EditorModel.arrange(clip: String, step: LayerStep) {
    pause()
    edit { it.arrange(clip, step) }
}

/** Put [clip] at [place] among the clips it overlaps, 0 the front. */
fun EditorModel.arrangeTo(clip: String, place: Int) {
    pause()
    edit { it.arrangeTo(clip, place.coerceAtLeast(0).toUInt()) }
}

/** The Layers cards for [clip], front first, read again after an edit. */
fun EditorModel.layerStack(clip: String): List<LayerCard> =
    reading("layers:$clip", fallback = emptyList()) { it.layerStack(clip) }

/** The smallest and largest size a picture takes, as Rust has them. */
private val placeScales: List<Double> by lazy { placeScaleRange() }

/**
 * The Basic page: the clip's place in canvas pixels from the middle, its
 * size and its turn, each typed or dragged, and a Reset. A keyed clip is
 * keyed at the playhead, as a drag on the stage does. Each change is one
 * undo step.
 */
@Composable
fun BasicPanel(model: EditorModel, clip: String, close: () -> Unit) {
    val place = model.place(clip)
    // The slider values while a finger is on them.
    var scale by remember { mutableStateOf<Double?>(null) }
    var turn by remember { mutableStateOf<Double?>(null) }
    var blur by remember { mutableStateOf<Double?>(null) }
    val moveBlur = model.moveBlur(clip)

    PanelFrame(title = "Basic", close = close) {
        if (place == null) {
            Box(Modifier.height(64.dp), contentAlignment = Alignment.Center) {
                Text(
                    "Select a picture, title or sticker to place it",
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.6f),
                )
            }
            return@PanelFrame
        }
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                NumberField("X", place.x, Modifier.weight(1f)) { x ->
                    model.setPosition(clip, x = x)
                }
                NumberField("Y", place.y, Modifier.weight(1f)) { y ->
                    model.setPosition(clip, y = y)
                }
            }
            val shownScale = scale ?: place.scale
            PlaceRow("Scale", "${(shownScale * 100).roundToInt()}%") {
                PlaceSlider(
                    label = "Scale",
                    value = shownScale,
                    range = placeScales[0]..minOf(placeScales[1], 5.0),
                    move = { scale = it },
                    commit = {
                        scale?.let { value ->
                            scale = null
                            model.setPlace(clip, PlaceChange.Scale((value * 100).roundToInt() / 100.0))
                        }
                    },
                )
            }
            val shownTurn = turn ?: place.rotation
            PlaceRow("Rotate", "${shownTurn.roundToInt()}°") {
                PlaceSlider(
                    label = "Rotate",
                    value = shownTurn,
                    range = 0.0..359.0,
                    move = { turn = it },
                    commit = {
                        turn?.let { value ->
                            turn = null
                            model.setPlace(clip, PlaceChange.Rotation(value.roundToInt().toDouble()))
                        }
                    },
                )
            }
            // How much of its own travel smears the clip: 100% is a frame's, as on the desktop.
            if (moveBlur != null) {
                val shownBlur = blur ?: moveBlur
                PlaceRow("Move blur", "${(shownBlur * 100).roundToInt()}%") {
                    PlaceSlider(
                        label = "Move blur",
                        value = shownBlur,
                        range = 0.0..maxMoveBlur(),
                        move = { blur = it },
                        commit = {
                            blur?.let { value ->
                                blur = null
                                model.setMoveBlur(clip, (value * 100).roundToInt() / 100.0)
                            }
                        },
                    )
                }
            }
            Row(Modifier.fillMaxWidth()) {
                Spacer(Modifier.weight(1f))
                Text(
                    "Reset",
                    fontSize = 13.sp,
                    color = Palette.accent,
                    modifier = Modifier
                        .clickable(role = Role.Button) { model.setPlace(clip, PlaceChange.Reset) }
                        .padding(4.dp),
                )
            }
        }
    }
}

@Composable
private fun PlaceRow(label: String, shown: String, slider: @Composable RowScope.() -> Unit) {
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(label, fontSize = 13.sp, modifier = Modifier.width(64.dp))
        slider()
        Text(
            shown,
            fontSize = 13.sp,
            style = TextStyle(fontFeatureSettings = "tnum"),
            textAlign = TextAlign.End,
            modifier = Modifier.width(48.dp),
        )
    }
}

@Composable
private fun RowScope.PlaceSlider(
    label: String,
    value: Double,
    range: ClosedFloatingPointRange<Double>,
    move: (Double) -> Unit,
    commit: () -> Unit,
) {
    Slider(
        value = value.toFloat(),
        onValueChange = { move(it.toDouble()) },
        onValueChangeFinished = commit,
        valueRange = range.start.toFloat()..range.endInclusive.toFloat(),
        colors = SliderDefaults.colors(
            thumbColor = Palette.accent,
            activeTrackColor = Palette.accent,
            inactiveTrackColor = Palette.white(0.3),
        ),
        modifier = Modifier
            .weight(1f)
            .semantics { contentDescription = label },
    )
}

/** A number typed in a field, sent when the keyboard's Done is pressed or the field is left. */
@Composable
private fun NumberField(label: String, value: Double, modifier: Modifier, send: (Double) -> Unit) {
    val shown = value.roundToInt().toString()
    var text by remember { mutableStateOf(shown) }
    var focused by remember { mutableStateOf(false) }
    val focus = LocalFocusManager.current
    LaunchedEffect(shown) { if (!focused) text = shown }
    val commit = {
        val typed = text.trim().toDoubleOrNull()
        if (typed == null || typed == value.roundToInt().toDouble()) text = shown else send(typed)
    }
    Row(
        modifier
            .background(Palette.white(0.18), RoundedCornerShape(8.dp))
            .padding(horizontal = 10.dp, vertical = 7.dp)
            .semantics { stateDescription = shown },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(label, fontSize = 13.sp, color = Color.White.copy(alpha = 0.6f))
        BasicTextField(
            value = text,
            onValueChange = { text = it },
            singleLine = true,
            textStyle = TextStyle(color = Color.White, fontSize = 13.sp, fontFeatureSettings = "tnum"),
            cursorBrush = SolidColor(Palette.accent),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { focus.clearFocus() }),
            modifier = Modifier
                .weight(1f)
                .onFocusChanged {
                    if (focused && !it.isFocused) commit()
                    focused = it.isFocused
                }
                .semantics { contentDescription = label },
        )
    }
}

/**
 * Layers: the clip and the clips of its kind it overlaps, as cards, the
 * front at the left. Hold a card and drag it to a new place, or send the
 * clip to the front or the back. Each drop or tap is one undo step.
 */
@Composable
fun LayersPanel(model: EditorModel, clip: String, close: () -> Unit) {
    val cards = model.layerStack(clip)
    val context = LocalContext.current
    val hints = remember { context.getSharedPreferences("hints", Context.MODE_PRIVATE) }
    var hintShown by remember { mutableStateOf(hints.getBoolean("layers", false)) }
    // The card held, where it started, and how far the finger has gone, in dp.
    var held by remember { mutableStateOf<Triple<String, Int, Float>?>(null) }
    val haptics = LocalHapticFeedback.current
    val step = CARD + CARD_GAP
    fun landing(): Int? {
        val (_, from, dx) = held ?: return null
        return (from + (dx / step).roundToInt()).coerceIn(0, (cards.size - 1).coerceAtLeast(0))
    }
    PanelFrame(title = "Arrange layers", close = close) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            if (!hintShown && cards.size > 1) {
                Text("Hold a card and drag it", fontSize = 12.sp, color = Color.White.copy(alpha = 0.6f))
            }
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                LayerButton("Bring to front", "layerFront") { model.arrange(clip, LayerStep.FRONT) }
                Row(
                    Modifier
                        .weight(3f)
                        .horizontalScroll(rememberScrollState(), enabled = held == null)
                        .padding(vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(CARD_GAP.dp),
                ) {
                    cards.forEachIndexed { index, card ->
                        key(card.id) {
                            val isHeld = held?.first == card.id
                            val to = landing()
                            val from = held?.second
                            val shift = when {
                                isHeld || from == null || to == null -> 0f
                                from < to && index > from && index <= to -> -step
                                from > to && index < from && index >= to -> step
                                else -> 0f
                            }
                            val slide by animateFloatAsState(shift, tween(150), label = "card")
                            LayerCardView(
                                model,
                                card,
                                Modifier
                                    .zIndex(if (isHeld) 1f else 0f)
                                    .offset { IntOffset(((if (isHeld) held?.third ?: 0f else slide)).dp.roundToPx(), 0) }
                                    .graphicsLayer {
                                        val grow = if (isHeld) 1.08f else 1f
                                        scaleX = grow
                                        scaleY = grow
                                    }
                                    .pointerInput(card.id, index, cards.size) {
                                        detectDragGesturesAfterLongPress(
                                            onDragStart = { held = Triple(card.id, index, 0f) },
                                            onDragEnd = {
                                                val now = held
                                                val target = landing()
                                                held = null
                                                if (now != null && target != null && target != now.second) {
                                                    hintShown = true
                                                    hints.edit().putBoolean("layers", true).apply()
                                                    model.arrangeTo(now.first, target)
                                                }
                                            },
                                            onDragCancel = { held = null },
                                        ) { change, drag ->
                                            change.consume()
                                            val now = held ?: return@detectDragGesturesAfterLongPress
                                            val before = landing()
                                            held = now.copy(third = now.third + drag.x.toDp().value)
                                            if (before != landing()) haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        }
                                    }
                                    .semantics { contentDescription = "${card.name}, layer ${index + 1} of ${cards.size}" },
                            )
                        }
                    }
                }
                LayerButton("Send to back", "layerBack") { model.arrange(clip, LayerStep.BACK) }
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 64.dp)) {
                Text("Front", fontSize = 10.sp, color = Color.White.copy(alpha = 0.45f))
                Spacer(Modifier.weight(1f))
                Text("Back", fontSize = 10.sp, color = Color.White.copy(alpha = 0.45f))
            }
        }
    }
}

private const val CARD = 64f
private const val CARD_GAP = 8f

/**
 * One clip on the Layers sheet: its picture when the timeline has one, else
 * its kind's colour, its kind and its name; ringed when it is the clip the
 * sheet was opened for.
 */
@Composable
private fun LayerCardView(model: EditorModel, card: LayerCard, modifier: Modifier) {
    val picture = model.films[card.id]?.firstOrNull()?.let { model.thumbs[it.key] }
    val fill = when (card.kind) {
        LaneKind.VIDEO -> Color(30, 76, 81)
        LaneKind.TEXT -> Color(120, 84, 40)
        else -> Palette.white(0.3)
    }
    val kind = when (card.kind) {
        LaneKind.VIDEO -> "Video"
        LaneKind.STICKER -> "Sticker"
        LaneKind.TEXT -> "Text"
        else -> "Clip"
    }
    Column(modifier.width(CARD.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Box(
            Modifier
                .size(CARD.dp)
                .clip(RoundedCornerShape(6.dp))
                .background(fill)
                .then(if (card.selected) Modifier.border(2.dp, Color.White, RoundedCornerShape(6.dp)) else Modifier),
        ) {
            if (picture != null) {
                Image(picture, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.matchParentSize())
            } else {
                Text(card.name, fontSize = 10.sp, maxLines = 3, color = Color.White, modifier = Modifier.padding(5.dp))
            }
            Text(
                kind,
                fontSize = 8.sp,
                color = Color.White,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(3.dp)
                    .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(3.dp))
                    .padding(horizontal = 4.dp, vertical = 1.dp),
            )
        }
        Text(card.name, fontSize = 9.sp, maxLines = 1, color = Color.White.copy(alpha = 0.75f))
    }
}

@Composable
private fun RowScope.LayerButton(label: String, icon: String, tap: () -> Unit) {
    Column(
        Modifier
            .weight(1f)
            .heightIn(min = 64.dp)
            .background(Palette.white(0.15), RoundedCornerShape(6.dp))
            .clickable(onClick = tap)
            .semantics { contentDescription = label },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterVertically),
    ) {
        HugeIcon(icon, size = 22.dp)
        Text(label, fontSize = 10.sp, maxLines = 1, softWrap = false, color = Color.White)
    }
}
