package com.scytheralpha.cutlass_android

import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember

/** Whether text, stickers and effects move and delete with the main clip under them, read again after each edit. */
@Composable
fun EditorModel.rememberLinkage(): Boolean =
    remember(edits, exporting) { runCatching { editor?.linkageEnabled() }.getOrNull() ?: false }

/** Turn linkage on or off, saying what it means. */
fun EditorModel.toggleLinkage(on: Boolean) {
    edit { it.setLinkageEnabled(on) }
    say(
        if (on) {
            "Text, stickers and effects move with the main clip under them"
        } else {
            "Text, stickers and effects no longer move or delete with main clips"
        },
    )
}
