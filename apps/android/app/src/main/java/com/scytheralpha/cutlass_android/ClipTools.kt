package com.scytheralpha.cutlass_android

import uniffi.cutlass_ffi_bindings.ClipBlend
import uniffi.cutlass_ffi_bindings.Editor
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
internal fun <T> EditorModel.editThen(change: (Editor) -> T, then: (T) -> Unit) {
    var answer: Result<T>? = null
    edit { answer = Result.success(change(it)) }
    answer?.onSuccess(then)
}

/**
 * Run `work` on the main thread once every edit sent before it is done.
 * Where edits are queued off the main thread, this is `afterSent(work)`.
 */
internal fun EditorModel.afterEdits(work: () -> Unit) = work()

/** Crop the selected video to its middle at `ratio`; empty shows it all. */
fun EditorModel.setCrop(ratio: String) {
    val clip = selectedClip ?: return
    edit { it.setCrop(clip, ratio) }
}

/** The selected clip's crop ratio: empty for the whole frame. */
val EditorModel.selectionCrop: String
    get() = selectedClip?.let { clipState(it)?.crop } ?: ""

/** The selected clip is linked to the main clip under it. */
val EditorModel.selectionLinked: Boolean
    get() {
        val clip = selectedClip ?: return false
        return runCatching { editor?.clipLinked(clip) }.getOrNull() ?: false
    }

/** Link the selected clip, or unlink it when it is linked. */
fun EditorModel.toggleLink() {
    val clip = selectedClip ?: return
    val linked = selectionLinked
    editThen({
        it.toggleLink(clip)
        it.clipLinked(clip)
    }) { now -> if (now != linked) say(if (linked) "Unlinked" else "Linked") }
}

/** The selection bar's tools, the link tool saying Unlink on a linked clip. */
fun EditorModel.selectionTools(tools: List<ToolItem>): List<ToolItem> {
    // Read again after every edit, so the label follows a link or an undo.
    @Suppress("UNUSED_VARIABLE")
    val edited = edits
    if (tools.none { it.kind == ToolKind.UNLINK } || !selectionLinked) return tools
    return tools.map { if (it.kind == ToolKind.UNLINK) it.copy(label = "Unlink") else it }
}

/** Play the selected clip backward, or forward again, saying which. */
fun EditorModel.reverseSelected() {
    val clip = selectedClip ?: return
    pause()
    val backward = !(clipState(clip)?.reversed ?: false)
    edit { it.toggleReverse(clip) }
    say(if (backward) "The clip plays backward" else "The clip plays forward")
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
    if (clipState(clip)?.extracted == true) {
        edit { it.recoverAudio(clip) }
        say("The clip has its sound again")
    } else {
        edit { it.extractAudio(clip) }
    }
}

/** Bring in the sound of a picked video at the end of the sound row, and select it. */
fun EditorModel.extractSound(path: String) {
    editThen({ it.append(it.importSoundOf(path)) }) { selectedClip = it }
}

/** Play the picked file in the selected clip in place of its media. */
fun EditorModel.replaceSelected(path: String) {
    val clip = selectedClip ?: return
    edit { it.replaceFile(clip, path) }
}

/** The picture's blend mode and switch; null for a clip that takes none. */
fun EditorModel.blend(clip: String): ClipBlend? = runCatching { editor?.blend(clip) }.getOrNull()

fun EditorModel.setBlend(clip: String, index: Int) = edit { it.setBlend(clip, index.toUInt()) }

fun EditorModel.setBlendOn(clip: String, on: Boolean) = edit { it.setBlendOn(clip, on) }
