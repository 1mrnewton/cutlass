package com.scytheralpha.cutlass_android

import androidx.compose.runtime.Composable

/** Whether text, stickers and effects move and delete with the main clip under them, as the project read after each edit has it. */
@Composable
fun EditorModel.rememberLinkage(): Boolean = linkage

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
