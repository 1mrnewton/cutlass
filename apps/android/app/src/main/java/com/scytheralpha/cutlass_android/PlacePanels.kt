package com.scytheralpha.cutlass_android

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

fun EditorModel.arrange(clip: String, step: LayerStep) {
    pause()
    edit { it.arrange(clip, step) }
}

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
                    model.setPlace(clip, PlaceChange.Position(x, place.y))
                }
                NumberField("Y", place.y, Modifier.weight(1f)) { y ->
                    model.setPlace(clip, PlaceChange.Position(place.x, y))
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
 * Layers: move the clip up or down among the clips of its kind it
 * overlaps, a step or all the way. Each is one undo step.
 */
@Composable
fun LayersPanel(model: EditorModel, clip: String, close: () -> Unit) {
    PanelFrame(title = "Layers", close = close) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            LayerButton("Bring to front", "layerFront") { model.arrange(clip, LayerStep.FRONT) }
            LayerButton("Forward", "layerForward") { model.arrange(clip, LayerStep.FORWARD) }
            LayerButton("Backward", "layerBackward") { model.arrange(clip, LayerStep.BACKWARD) }
            LayerButton("Send to back", "layerBack") { model.arrange(clip, LayerStep.BACK) }
        }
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
