package com.scytheralpha.cutlass_android

import android.util.Log
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/**
 * The last save of a closed project that failed, for the project list to
 * say: its editor is gone, and what was changed last is not on the disk.
 */
object LostSave {
    /** Set from the thread the project closed on; cleared once it is read. */
    var untold by mutableStateOf(false)

    fun tell(error: Throwable) {
        Log.w("cutlass", "last save: ${error.message}")
        untold = true
    }
}

/** Says a [LostSave] over the project list, until it is read. */
@Composable
fun LostSaveDialog() {
    if (!LostSave.untold) return
    val read = { LostSave.untold = false }
    AlertDialog(
        onDismissRequest = read,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text("Last changes not saved") },
        text = { Text("The project you closed is as it was when it last saved. Check that this phone has free space.") },
        confirmButton = { TextButton(onClick = read) { Text("OK", color = Palette.text) } },
    )
}
