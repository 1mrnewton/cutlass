package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.material3.LocalContentColor
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.ClipRetouch
import uniffi.cutlass_ffi_bindings.FaceSearch
import uniffi.cutlass_ffi_bindings.JobProgress
import uniffi.cutlass_ffi_bindings.PickFeature
import uniffi.cutlass_ffi_bindings.SkinSliderInfo
import uniffi.cutlass_ffi_bindings.noFaceMessage
import uniffi.cutlass_ffi_bindings.pickModelsReady

private val retouchScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

/**
 * The clip's Retouch at the playhead: its skin sliders with their
 * keyframes, and where its face search stands. Null for a clip that is not
 * a video or a photo, and until the first read lands.
 */
fun EditorModel.retouch(clip: String): ClipRetouch? {
    val at = playheadUs
    return reading("retouch:$clip", atPlayhead = true, fallback = null) { it.retouch(clip, at) }
}

/** Set a skin slider, 0 to 1. Rust keys a keyed slider at the playhead. */
fun EditorModel.setSkin(clip: String, key: String, value: Double) {
    val at = playheadUs
    edit { it.setSkin(clip, key, value, at) }
}

/** The slider's keyframe button: key it at the playhead, or take the keyframe there off. */
fun EditorModel.toggleSkinKey(clip: String, key: String) {
    val at = playheadUs
    edit { it.toggleSkinKey(clip, key, at) }
}

/** Take every skin slider and its keyframes off the clip. */
fun EditorModel.resetSkin(clip: String) {
    edit { it.resetSkin(clip) }
}

/**
 * Find the clip's faces off the main thread, with the job's share and a
 * Stop showing in the panel. The face detector downloads first, once the
 * user agrees to it.
 */
fun EditorModel.findFaces(clip: String) {
    runPicks("Retouch", clip, PickFeature.RETOUCH, stage = "Finding faces") { editor, progress ->
        editor.findFaces(clip, progress)
    }
}

/**
 * Find the faces of clips retouched somewhere else, on a computer or by the
 * assistant, one clip after another in the background. Does nothing while
 * the face detector is not on this phone.
 */
fun EditorModel.findMissingFaces() {
    val editor = offMain ?: return
    if (!pickModelsReady(Places.root, PickFeature.RETOUCH)) return
    val model = this
    // The sweep ends when the editor screen leaves.
    val quiet = object : JobProgress {
        override fun fraction(done: Float): Boolean = !model.closed
    }
    retouchScope.launch {
        val found = withContext(Dispatchers.Default) {
            var found = false
            // A search that fails ends the sweep: it is not tried again
            // until the project opens next.
            while (!model.closed && runCatching { editor.findFaces(null, quiet) }.getOrDefault(false)) found = true
            found
        }
        if (found) reload()
    }
}

/** A slider value as the panel shows it: hundredths. */
private fun amount(value: Double): String = (value * 100).roundToInt().toString()

/**
 * Retouch: the eight skin sliders, one chip each with the chosen slider
 * below, its keyframe button and a Reset. The clip's faces are found
 * first, which shows here with a Stop; a clip with no face says so instead
 * of offering sliders that would do nothing.
 */
@Composable
fun RetouchPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val retouch = model.retouch(clip)
    var key by remember { mutableStateOf("skin_smooth") }
    val current = retouch?.sliders?.firstOrNull { it.key == key }
    var value by remember { mutableDoubleStateOf(0.0) }
    // The search was started from this panel once: a stopped one waits for
    // the button.
    var searched by remember { mutableStateOf(false) }
    // A keyed slider moves with the playhead, and the first read lands
    // after the panel opens.
    LaunchedEffect(current?.value) { current?.let { value = it.value } }
    val work = model.picks.work
    // With the detector here the search starts by itself, once.
    LaunchedEffect(retouch?.faces) {
        if (retouch?.faces == FaceSearch.NOT_LOOKED && !searched && model.picks.work == null) {
            searched = true
            model.findFaces(clip)
        }
    }
    PanelFrame("Retouch", done) {
        when {
            work != null && (work.clip == clip || work.tool == "Download") -> PicksProgress(model, work)
            retouch == null -> Box(Modifier.height(44.dp))
            else -> when (retouch.faces) {
                FaceSearch.FACES -> RetouchSliders(model, clip, retouch, current, value, { key = it }, { value = it })
                FaceSearch.NO_FACE -> {
                    RetouchNote(noFaceMessage())
                    if (retouch.sliders.any { it.value > 0 || it.keyed }) {
                        RetouchAction("Reset", color = Color(0xFFFF453A)) { model.resetSkin(clip) }
                    }
                }
                FaceSearch.NOT_LOOKED -> {
                    RetouchNote("Retouch finds the faces in this clip first.")
                    RetouchAction("Find faces", color = Palette.accent) { model.findFaces(clip) }
                }
                FaceSearch.NO_DETECTOR -> {
                    RetouchNote("Retouch needs the face detector, a small download.")
                    RetouchAction("Download", color = Palette.accent) { model.findFaces(clip) }
                }
            }
        }
    }
}

@Composable
private fun RetouchNote(text: String) {
    Text(
        text,
        fontSize = 13.sp,
        color = Color.White.copy(alpha = 0.6f),
        textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth(),
    )
}

@Composable
private fun RetouchAction(name: String, enabled: Boolean = true, color: Color = Color.White, act: () -> Unit) {
    Text(
        name,
        fontSize = 13.sp,
        fontWeight = FontWeight.SemiBold,
        color = if (enabled) color else color.copy(alpha = 0.35f),
        modifier = Modifier
            .clickable(enabled = enabled, onClick = act)
            .semantics { role = Role.Button }
            .padding(horizontal = 8.dp, vertical = 6.dp),
    )
}

/** One chip per slider, and the chosen slider below with its keyframe button and Reset. */
@Composable
private fun RetouchSliders(
    model: EditorModel,
    clip: String,
    retouch: ClipRetouch,
    current: SkinSliderInfo?,
    value: Double,
    choose: (String) -> Unit,
    change: (Double) -> Unit,
) {
    LazyRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        items(retouch.sliders, key = { it.key }) { slider ->
            val on = slider.key == current?.key
            Column(
                Modifier
                    .width(72.dp)
                    .clickable(role = Role.Button) {
                        choose(slider.key)
                        change(slider.value)
                    }
                    .semantics {
                        contentDescription = slider.label
                        selected = on
                        if (slider.keyed) stateDescription = "Keyframed"
                    },
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Box(
                        Modifier
                            .size(40.dp)
                            .background(if (on) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), CircleShape)
                            .border(1.5.dp, if (on) Palette.accent else Color.Transparent, CircleShape),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(amount(slider.value), fontSize = 11.sp)
                    }
                    if (slider.keyed) {
                        // The timeline's keyframe mark.
                        Box(
                            Modifier
                                .align(Alignment.TopEnd)
                                .size(8.dp)
                                .rotate(45f)
                                .background(Color(1f, 0.3f, 0.45f))
                                .border(1.5.dp, Color.White),
                        )
                    }
                }
                Text(slider.label, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
    }
    if (current != null) {
        val shown = amount(value)
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Box(contentAlignment = Alignment.Center) {
                CompositionLocalProvider(
                    LocalContentColor provides if (current.keyed) Palette.accent else Color.White,
                ) {
                    IconButton(
                        "keyframe",
                        if (current.keyHere) "Remove ${current.label} keyframe" else "Add ${current.label} keyframe",
                    ) { model.toggleSkinKey(clip, current.key) }
                }
                Text(
                    if (current.keyHere) "−" else "+",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color.White,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .offset(x = 5.dp, y = (-5).dp),
                )
            }
            Slider(
                value = value.toFloat(),
                onValueChange = { change(it.toDouble()) },
                onValueChangeFinished = { model.setSkin(clip, current.key, value) },
                valueRange = 0f..1f,
                colors = SliderDefaults.colors(
                    thumbColor = Palette.accent,
                    activeTrackColor = Palette.accent,
                    inactiveTrackColor = Palette.white(0.3),
                ),
                modifier = Modifier
                    .weight(1f)
                    .semantics {
                        contentDescription = current.label
                        stateDescription = shown
                    },
            )
            Text(shown, fontSize = 13.sp, textAlign = TextAlign.End, modifier = Modifier.width(32.dp))
            RetouchAction("Reset", enabled = retouch.sliders.any { it.value > 0 || it.keyed }) {
                model.resetSkin(clip)
            }
        }
    }
}
