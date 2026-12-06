package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// Multi-select

/** Start Multi-select with the selected clip picked. */
fun EditorModel.startPicking() {
    picked = listOfNotNull(selectedClip)
    selectedClip = null
}

/** Add `clip` to the picked clips, or drop it when it is there. */
fun EditorModel.togglePicked(clip: String) {
    val list = picked ?: return
    picked = if (clip in list) list - clip else list + clip
}

fun EditorModel.deletePicked() {
    val list = picked
    if (list.isNullOrEmpty()) return say("Pick clips to delete")
    edit { it.removeClips(list) }
    picked = null
}

/** Copy the picked clips after the last of them, and pick the copies. */
fun EditorModel.duplicatePicked() {
    val list = picked
    if (list.isNullOrEmpty()) return say("Pick clips to duplicate")
    var copies: List<String>? = null
    edit { copies = it.duplicateClips(list) }
    copies?.let { picked = it }
}

// Compound clips

/** How many compound clips deep the editor is: 0 on the project. Read again after each edit. */
val EditorModel.compoundDepth: Int
    get() {
        edits
        return runCatching { editor?.compoundDepth()?.toInt() }.getOrNull() ?: 0
    }

/** Put the clips picked with Multi-select together as one compound clip, and select it. */
fun EditorModel.compoundPicked() {
    val list = picked
    if (list.isNullOrEmpty()) return say("Pick clips to put together")
    var made: String? = null
    edit { made = it.createCompound(list) }
    made?.let {
        picked = null
        selectedClip = it
        say("Compound clip made")
    }
}

/** Edit inside the selected compound clip. */
fun EditorModel.openCompound() {
    val clip = selectedClip ?: return
    pause()
    selectedClip = null
    edit(save = false) { it.openCompound(clip) }
    seek(0)
}

/** Go back out of the open compound clip, keeping what changed inside, and select it again. */
fun EditorModel.leaveCompound() {
    pause()
    selectedClip = null
    var back: String? = null
    var playhead: Long? = null
    edit {
        back = it.closeCompound()
        playhead = runCatching { it.playheadUs() }.getOrNull()
    }
    playhead?.let(::seek)
    back?.let { selectedClip = it }
}

/** Put the selected compound clip's clips back on the timeline. */
fun EditorModel.ungroupSelected() {
    val clip = selectedClip ?: return
    edit { it.ungroup(clip) }
    selectedClip = null
}

/** While a compound clip is open: a strip over the timeline saying so, with Back to the project. */
@Composable
fun CompoundStrip(model: EditorModel) {
    val depth = model.compoundDepth
    if (depth <= 0) return
    Row(
        Modifier
            .fillMaxWidth()
            .background(Palette.white(0.1))
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            Modifier
                .height(30.dp)
                .background(Palette.accent.copy(alpha = 0.2f), RoundedCornerShape(6.dp))
                .clickable { model.leaveCompound() }
                .padding(horizontal = 10.dp)
                .semantics(mergeDescendants = true) { contentDescription = "Back out of the compound clip" },
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            HugeIcon("leaveCompound", size = 18.dp, tint = Palette.text)
            Text("Back", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = Palette.text)
        }
        Text(
            if (depth == 1) "Editing inside a compound clip" else "Editing $depth compound clips deep",
            fontSize = 13.sp,
            color = Palette.muted,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
