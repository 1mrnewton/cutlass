package com.scytheralpha.cutlass_android

import uniffi.cutlass_ffi_bindings.ClipBlend
import uniffi.cutlass_ffi_bindings.ToolItem
import uniffi.cutlass_ffi_bindings.ToolKind

// The selected clip's tools that act at once, each one undo step, as the
// iPhone's clip tools do. A clip a tool does not suit shows Rust's reason.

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
    var now = linked
    edit {
        it.toggleLink(clip)
        now = it.clipLinked(clip)
    }
    if (now != linked) say(if (linked) "Unlinked" else "Linked")
}

/** The selection bar's tools, the link tool saying Unlink on a linked clip. */
fun EditorModel.selectionTools(tools: List<ToolItem>): List<ToolItem> {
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
    var still: String? = null
    edit { still = it.freeze(clip, at) }
    still?.let { selectedClip = it }
}

/** Put a copy of the selected clip right after it, and select the copy. */
fun EditorModel.duplicateSelected() {
    val clip = selectedClip
    if (clip == null) {
        say("Select a clip to duplicate")
        return
    }
    var copy: String? = null
    edit { copy = it.duplicate(clip) }
    copy?.let { selectedClip = it }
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
    var added: String? = null
    edit { added = it.append(it.importSoundOf(path)) }
    added?.let { selectedClip = it }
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
