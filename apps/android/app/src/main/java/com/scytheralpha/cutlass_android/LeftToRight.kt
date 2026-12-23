package com.scytheralpha.cutlass_android

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.unit.LayoutDirection

/**
 * Lay `content` out left to right whatever way the phone's language reads.
 *
 * For what is placed by time or by the canvas: time runs to the right on
 * the timeline, and a point on the preview is where the picture has it.
 * Under a right-to-left language Compose mirrors every `Modifier.offset`
 * and every row, but not drawing, `graphicsLayer` or where a finger is
 * read, so a part that mixes them comes apart: clips leave their ruler and
 * handles leave their item. Words inside still read their own way.
 */
@Composable
fun LeftToRight(content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Ltr, content = content)
}
