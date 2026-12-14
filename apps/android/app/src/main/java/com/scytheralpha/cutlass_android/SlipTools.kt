package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.SlipLook
import uniffi.cutlass_ffi_bindings.Tile

/** Where a slip leaves a clip's media, and its tiles then. */
data class SlipLookShown(val id: String, val look: SlipLook)

internal data class SlipAsk(val id: String, val movedUs: Long)

/** The clip the Slip page has open: a drag on it slides its media. */
var EditorModel.slipClip: String?
    get() = timeline.slipClip
    set(value) {
        timeline.slipClip = value
    }

val EditorModel.slipLook: SlipLookShown? get() = timeline.slipLook

/**
 * Read where moving the media of `clip` `movedUs` of timeline right would
 * leave it, and its tiles then, so the frames follow the finger. Nothing is
 * recorded. One read is out at a time; the latest ask is read next.
 */
fun EditorModel.slipPreview(clip: String, movedUs: Long) {
    timeline.slipAsk = SlipAsk(clip, movedUs)
    readSlipLook()
}

/** Slip let go: forget the look. */
fun EditorModel.endSlipPreview() {
    timeline.slipAsk = null
    timeline.slipLook = null
}

/** Slide the media of `clip` `movedUs` of timeline right, its linked sound with it, as one undo step. */
fun EditorModel.slip(clip: String, movedUs: Long, landed: () -> Unit = {}) {
    // A refused slip lets go of the drag too, in the step that redraws the rows.
    edit(read = landed) { it.slip(clip, movedUs) }
}

private fun EditorModel.readSlipLook() {
    val state = timeline
    val ask = state.slipAsk ?: return
    val editor = offMain ?: return
    if (state.slipReading || lastHalfWidth <= 0) return
    state.slipReading = true
    val size = pixelSize
    val at = playheadUs
    val reach = (lastHalfWidth / size).toLong() * 3
    state.scope.launch {
        val read = withContext(Dispatchers.Default) {
            runCatching {
                editor.slipLook(ask.id, ask.movedUs, (at - reach).coerceAtLeast(0), at + reach, size, EditorModel.FILM_HEIGHT)
            }.getOrNull()
        }
        state.slipReading = false
        val now = state.slipAsk
        if (now == null || now.id != ask.id) return@launch
        if (read != null && size == pixelSize) {
            state.slipLook = SlipLookShown(ask.id, read)
            fetchSlipThumbs(read.tiles)
        }
        if (now != ask) {
            readSlipLook()
        } else if (read?.tiles?.any { !it.ready } == true) {
            // Pictures still decoding: ask again shortly.
            delay(150)
            if (state.slipAsk == ask) readSlipLook()
        }
    }
}

private fun EditorModel.fetchSlipThumbs(tiles: List<Tile>) {
    fetchThumbs(tiles, timeline.fetching, tiles.map { it.key })
}

/** Frames of its own travel that smear the picture; null for a clip with no picture that moves. */
fun EditorModel.moveBlur(clip: String): Double? =
    reading("moveBlur:$clip", fallback = null) { it.moveBlur(clip) }

fun EditorModel.setMoveBlur(clip: String, frames: Double) = edit { it.setMoveBlur(clip, frames) }

/** Whether the compound clip is drawn frameless; null for another clip. */
fun EditorModel.frameless(clip: String): Boolean? =
    reading("frameless:$clip", fallback = null) { it.frameless(clip) }

fun EditorModel.setFrameless(clip: String, on: Boolean) = edit { it.setFrameless(clip, on) }

/** `micros` as m:ss.t, for the source a slip shows. */
fun slipClock(micros: Long): String {
    val tenths = micros.coerceAtLeast(0) / 100_000
    return String.format(Locale.ROOT, "%d:%02d.%d", tenths / 600, tenths / 10 % 60, tenths % 10)
}

/** The stretch of the media a slip look shows, and of how much media. */
fun slipRange(look: SlipLook): String {
    val of = if (look.mediaUs > 0) " of ${slipClock(look.mediaUs)}" else ""
    return "${slipClock(look.startUs)} – ${slipClock(look.startUs + look.lengthUs)}$of"
}

/**
 * Slip: while it is open, a drag on the selected clip slides its footage
 * under it; the clip keeps its place and length. Each drag is one undo
 * step. It shows the stretch of the media the clip plays.
 */
@Composable
fun SlipPanel(model: EditorModel, clip: String, close: () -> Unit) {
    DisposableEffect(clip) {
        model.pause()
        model.slipClip = clip
        // Read the stretch now, so the page shows it before a drag.
        model.slipPreview(clip, 0)
        onDispose {
            if (model.slipClip == clip) model.slipClip = null
            model.endSlipPreview()
        }
    }
    val look = model.slipLook?.takeIf { it.id == clip }?.look
    PanelFrame(title = "Slip", close = close) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                "Drag the clip to slide its footage. It keeps its place and length.",
                fontSize = 13.sp,
                color = Color.White.copy(alpha = 0.7f),
            )
            if (look != null) {
                Text(
                    slipRange(look),
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    modifier = Modifier.semantics { contentDescription = "Plays ${slipRange(look)}" },
                )
            }
        }
    }
}

/**
 * Frameless: a compound clip's clips drawn straight onto the canvas
 * through its pose, so one that reaches past its frame shows uncut.
 */
@Composable
fun FramelessPanel(model: EditorModel, clip: String, close: () -> Unit) {
    val on = model.frameless(clip)
    PanelFrame(title = "Frameless", close = close) {
        if (on == null) {
            Box(Modifier.height(64.dp), contentAlignment = Alignment.Center) {
                Text("Select a compound clip", fontSize = 13.sp, color = Color.White.copy(alpha = 0.6f))
            }
            return@PanelFrame
        }
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("Frameless", fontSize = 13.sp, modifier = Modifier.weight(1f))
                Switch(
                    checked = on,
                    onCheckedChange = { model.setFrameless(clip, it) },
                    colors = switchColors(),
                    modifier = Modifier.semantics { contentDescription = "Frameless" },
                )
            }
            Text(
                "Draw the clips inside straight onto the canvas, so one past the compound clip's frame shows uncut.",
                fontSize = 12.sp,
                color = Color.White.copy(alpha = 0.6f),
            )
        }
    }
}
