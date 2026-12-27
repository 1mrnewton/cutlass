package com.scytheralpha.cutlass_android

import androidx.compose.ui.geometry.Offset
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import uniffi.cutlass_ffi_bindings.Dropped
import uniffi.cutlass_ffi_bindings.HeldLook
import uniffi.cutlass_ffi_bindings.HeldPlace
import uniffi.cutlass_ffi_bindings.StripGrab

/**
 * A clip or edge held on the timeline strip, or let go and not yet read back from the project. Rust says how it
 * shows.
 */
data class HeldClip(
    val clip: String,
    val grab: StripGrab,
    val look: HeldLook,
    /** The finger lifted: it stays where it was left until it is read back, so it does not jump back. */
    val letGo: Boolean = false,
) {
    val moves: Boolean get() = grab == StripGrab.MOVE

    val reorders: Boolean get() = grab == StripGrab.REORDER

    /** Whether a trim takes the start edge. */
    val startEdge: Boolean get() = grab == StripGrab.TRIM_START

    /** How a moved clip shows; null for any other hold. */
    val moved: HeldPlace.Move? get() = look.place as? HeldPlace.Move

    /** How a trimmed clip shows, and what goes with its edge; null for any other hold. */
    val trimmed: HeldPlace.Trim? get() = look.place as? HeldPlace.Trim

    /** How main shows folded into squares while one of its clips is reordered; null for any other hold. */
    val squares: HeldPlace.Reorder? get() = look.place as? HeldPlace.Reorder
}

/** The clip or edge held on the strip. */
val EditorModel.held: HeldClip? get() = timeline.held

// Moving, trimming and reordering on the strip. The strip recognizes the touch; Rust snaps, slides time or the
// squares and says where a drop goes, and the edits here send that on.

/** A finger took hold of `clip`. Nothing is held when it has gone or its row is locked. */
internal fun EditorModel.hold(clip: String, grab: StripGrab) {
    endHold()
    val start = strip.begin(clip, grab, playheadUs) ?: return
    timeline.held = HeldClip(clip, grab, start.look)
    timeline.holdSnapUs = start.snapUs
    askSnap()
    // Squares taken near a side scroll before the finger moves.
    slideEdge(start.look.ticking)
}

/** The finger has gone by `travel` dp since it took the clip, and is `x` dp into the strip. */
internal fun EditorModel.dragHeld(travel: Offset, x: Float) {
    if (held?.letGo != false) return
    show(strip.drag(travel.x.toDouble(), travel.y.toDouble(), x.toDouble(), playheadUs))
}

/** Time moved, or the zoom changed, and the finger did not. */
internal fun EditorModel.lookHeld() {
    if (held != null) show(strip.look(playheadUs))
}

/** The finger lifted after going by `travel` dp: record what Rust says. */
internal fun EditorModel.dropHeld(travel: Offset) {
    val held = held?.takeIf { !it.letGo } ?: return
    val drag = held.look.drag
    // Not when the clip has been taken again since.
    val landed = { if (strip.landed(drag)) endHold() }
    val dropped = strip.dropHeld(travel.x.toDouble(), travel.y.toDouble(), playheadUs)
    timeline.held = held.copy(letGo = true)
    lookHeld()
    when (dropped) {
        is Dropped.Nothing -> endHold()
        is Dropped.Move -> moveClip(dropped.clipId, dropped.spot, dropped.startUs, dropped.snapUs, landed)
        is Dropped.Trim -> trim(dropped.clipId, dropped.startEdge, dropped.timeUs, dropped.snapUs, landed)
        is Dropped.Reorder -> reorder(dropped.clipId, dropped.place.toInt(), landed)
    }
}

/**
 * The system took the touch away: the clip goes back and nothing is recorded. One already let go still waits to be
 * read back.
 */
internal fun EditorModel.cancelHeld() {
    if (held?.letGo != false) return
    strip.cancel()
    endHold()
}

/** The lanes were read again. A clip still under the finger lost its snapping, which was read for the lanes before. */
internal fun EditorModel.heldLanesChanged() {
    if (held?.letGo != false) return
    lookHeld()
    askSnap()
}

/**
 * Ask for the held clip's snapping. Until it comes the clip follows the finger, and Rust drops an answer for an
 * earlier drag.
 */
private fun EditorModel.askSnap() {
    // A reorder snaps to nothing.
    val held = held?.takeIf { !it.reorders } ?: return
    val drag = held.look.drag
    dragSnap(held.clip, if (held.moves) null else held.startEdge, timeline.holdSnapUs) { snap ->
        // Rust keeps its own hold on the snapping it is given.
        snap.use { strip.giveSnap(drag, it, playheadUs) }?.let { show(it) }
    }
}

/** Show the held clip as Rust says: null when it has gone. */
private fun EditorModel.show(look: HeldLook?) {
    if (look == null) return endHold()
    val held = held ?: return
    if (held.look != look) timeline.held = held.copy(look = look)
    slideEdge(look.ticking)
    val place = look.place
    if (place is HeldPlace.Trim && !held.letGo) trimPreview(held.clip, held.startEdge, place.edgeUs)
}

/** Nothing is held any more: the clip rests in its row, and the rows kept for it follow the selection again. */
private fun EditorModel.endHold() {
    slideEdge(false)
    val held = held
    if (held != null) {
        timeline.held = null
        if (held.trimmed != null) endTrimPreview()
    }
    followSelection()
}

/**
 * While a held clip or edge is near a side of the strip, slide time or the squares under it, as fast as Rust says at
 * each frame.
 */
private fun EditorModel.slideEdge(on: Boolean) {
    val state = timeline
    if (!on) {
        state.edgeSliding?.cancel()
        state.edgeSliding = null
        return
    }
    if (state.edgeSliding != null) return
    stopCoast()
    state.edgeSliding = state.scope.launch {
        var last = System.nanoTime()
        while (isActive) {
            delay(16)
            val now = System.nanoTime()
            val tick = strip.tick((now - last) / 1e9, playheadUs)
            last = now
            val time = tick.seekUs
            // A seek shows the clip again itself.
            if (time != null) seek(time) else lookHeld()
            if (!tick.going) {
                state.edgeSliding = null
                break
            }
        }
    }
}
