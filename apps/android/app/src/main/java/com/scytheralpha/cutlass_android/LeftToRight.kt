package com.scytheralpha.cutlass_android

import androidx.compose.material3.LocalTextStyle
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.LayoutDirection

/**
 * The way the phone's language reads, kept for what is inside
 * [LeftToRight]; null outside it, where the layout's own way is that way.
 */
private val LocalReads = compositionLocalOf<LayoutDirection?> { null }

/**
 * Lay `content` out left to right whatever way the phone's language reads.
 *
 * For what is placed by time or by the canvas: time runs to the right on
 * the timeline, and a point on the preview is where the picture has it.
 * Under a right-to-left language Compose mirrors every `Modifier.offset`
 * and every row, but not drawing, `graphicsLayer` or where a finger is
 * read, so a part that mixes them comes apart: clips leave their ruler and
 * handles leave their item.
 *
 * Words are not laid out left to right with the rest. A text whose style
 * names no direction takes the layout's, whatever it says, so under this
 * alone an Arabic line would be set as a left-to-right sentence: aligned
 * left, its full stop at the wrong end, and a number or a Latin word
 * inside it out of order. So each text here reads the way its own first
 * letter does: Material's texts through [LocalTextStyle], and a field,
 * whose style is its own, through [typedDirection].
 *
 * A sheet or dialog opened from inside is a window of its own but takes
 * both from here: it too is laid out left to right, with its words read
 * their own way.
 */
@Composable
fun LeftToRight(content: @Composable () -> Unit) {
    val reads = LocalReads.current ?: LocalLayoutDirection.current
    CompositionLocalProvider(
        LocalReads provides reads,
        LocalLayoutDirection provides LayoutDirection.Ltr,
        LocalTextStyle provides LocalTextStyle.current.copy(textDirection = TextDirection.Content),
        content = content,
    )
}

/**
 * The direction of a field a person types words into: the way its first
 * letter reads, and while it is empty or holds no letter, the way the
 * phone's language reads, so the cursor waits on the side the words will
 * start from.
 */
@Composable
fun typedDirection(): TextDirection =
    when (LocalReads.current ?: LocalLayoutDirection.current) {
        LayoutDirection.Rtl -> TextDirection.ContentOrRtl
        LayoutDirection.Ltr -> TextDirection.ContentOrLtr
    }
