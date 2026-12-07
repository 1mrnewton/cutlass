package com.scytheralpha.cutlass_android

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import uniffi.cutlass_ffi_bindings.clearUndoQuestion

/** Forget every undo and redo step, the saved ones too, as the desktop's Edit menu does. */
fun EditorModel.clearUndoHistory() {
    edit<Unit>(save = false, then = { say("Undo history cleared") }) { it.clearUndoHistory() }
}

/**
 * The Undo button; a long press offers Clear undo history, asked first
 * with the desktop's question.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun UndoButton(model: EditorModel) {
    var asking by remember { mutableStateOf(false) }
    Box(
        Modifier
            .combinedClickable(
                role = Role.Button,
                onClick = model::undo,
                onLongClickLabel = "Clear undo history",
                onLongClick = { asking = true },
            )
            .padding(2.dp)
            .semantics { contentDescription = "Undo" },
        contentAlignment = Alignment.Center,
    ) { HugeIcon("undo", size = 22.dp) }
    if (asking) {
        AlertDialog(
            onDismissRequest = { asking = false },
            containerColor = Palette.panel,
            titleContentColor = Palette.text,
            textContentColor = Palette.muted,
            title = { Text("Clear undo history?") },
            text = { Text(clearUndoQuestion()) },
            confirmButton = {
                TextButton(onClick = {
                    asking = false
                    model.clearUndoHistory()
                }) { Text("Clear", color = Palette.accent) }
            },
            dismissButton = {
                TextButton(onClick = { asking = false }) { Text("Cancel", color = Palette.text) }
            },
        )
    }
}
