package com.scytheralpha.cutlass_android

import java.io.File
import uniffi.cutlass_ffi_bindings.ClipBlend
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.ToolItem
import uniffi.cutlass_ffi_bindings.ToolKind

// The selected clip's tools that act at once, each one undo step, as the
// iPhone's clip tools do. A clip a tool does not suit shows Rust's reason.
// Every edit here reads the playhead and selection before it is sent and
// hears its answer through `then`, so it works the same once edits are
// queued off the main thread.

/**
 * One edit whose answer `then` hears on the main thread once the edit is
 * taken; a refused edit shows its reason and `then` never runs.
 *
 * Where `edit` takes `then` itself (edits queued off the main thread),
 * this is `edit(then = then, change = change)`.
 */
internal fun <T> EditorModel.editThen(change: (EditorInterface) -> T, then: (T) -> Unit) {
    edit(then = then, change = change)
}

/**
 * Run `work` on the main thread once every edit sent before it is done.
 * Where edits are queued off the main thread, this is `afterSent(work)`.
 */
internal fun EditorModel.afterEdits(work: () -> Unit) = afterSent(work)

/** Crop the selected video to its middle at `ratio`; empty shows it all. */
fun EditorModel.setCrop(ratio: String) {
    val clip = selectedClip ?: return
    edit { it.setCrop(clip, ratio) }
}

/** The selected clip's crop ratio, as last read: empty for the whole frame. */
val EditorModel.selectionCrop: String
    get() = selectedClip?.let { clipState(it)?.crop } ?: ""

/** Link the selected clip, or unlink it when it is linked. */
fun EditorModel.toggleLink() {
    val clip = selectedClip ?: return
    editThen({
        val linked = it.clipLinked(clip)
        it.toggleLink(clip)
        linked to it.clipLinked(clip)
    }) { (linked, now) -> if (now != linked) say(if (linked) "Unlinked" else "Linked") }
}

/**
 * The selection bar's tools, the link tool saying Unlink on a linked clip.
 * AI remove shows on a photo only: filling every frame of a video is too
 * heavy for a phone.
 */
fun EditorModel.selectionTools(tools: List<ToolItem>): List<ToolItem> {
    val photo = selectedClip?.let { clipState(it)?.canAiRemove } == true
    val shown = if (photo) tools else tools.filter { it.kind != ToolKind.AI_REMOVE }
    // The link is read again after every edit, so the label follows a link or an undo.
    if (shown.none { it.kind == ToolKind.UNLINK } || !selectionLinked) return shown
    return shown.map { if (it.kind == ToolKind.UNLINK) it.copy(label = "Unlink") else it }
}

/** Play the selected clip backward, or forward again, saying which. */
fun EditorModel.reverseSelected() {
    val clip = selectedClip ?: return
    pause()
    val at = playheadUs
    editThen({
        it.toggleReverse(clip)
        it.clipState(clip, at)?.reversed ?: false
    }) { backward -> say(if (backward) "The clip plays backward" else "The clip plays forward") }
}

/** Hold the frame under the playhead as a still there, and select it. */
fun EditorModel.freezeSelected() {
    val clip = selectedClip ?: return
    pause()
    val at = playheadUs
    editThen({ it.freeze(clip, at) }) { selectedClip = it }
}

/** Put a copy of the selected clip right after it, and select the copy. */
fun EditorModel.duplicateSelected() {
    val clip = selectedClip
    if (clip == null) {
        say("Select a clip to duplicate")
        return
    }
    editThen({ it.duplicate(clip) }) { selectedClip = it }
}

/**
 * Put the video's sound on its own clip, or give it back when it was
 * already taken out.
 */
fun EditorModel.extractOrRecoverAudio() {
    val clip = selectedClip ?: return
    val at = playheadUs
    editThen({
        val extracted = it.clipState(clip, at)?.extracted == true
        if (extracted) it.recoverAudio(clip) else it.extractAudio(clip)
        extracted
    }) { recovered -> if (recovered) say("The clip has its sound again") }
}

/** Bring in the sound of `scratch`, a picked video's own copy, at the end of the sound row, and select it. */
fun EditorModel.extractSound(scratch: File) {
    editThen({ it.append(it.movedIn(scratch, it::importSoundOf)) }) { selectedClip = it }
}

/** Play `scratch`, the picked file's own copy, in the selected clip in place of its media. */
fun EditorModel.replaceSelected(scratch: File) {
    val clip = selectedClip ?: return
    edit { it.movedIn(scratch) { path -> it.replaceFile(clip, path) } }
}

/** The picture's blend mode and switch; null for a clip that takes none. */
fun EditorModel.blend(clip: String): ClipBlend? = reading("blend:$clip", fallback = null) { it.blend(clip) }

fun EditorModel.setBlend(clip: String, index: Int) = edit { it.setBlend(clip, index.toUInt()) }

fun EditorModel.setBlendOn(clip: String, on: Boolean) = edit { it.setBlendOn(clip, on) }
