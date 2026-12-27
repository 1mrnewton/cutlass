package com.scytheralpha.cutlass_android

import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit

/**
 * `size` as large as the person's text size makes it, but no taller than
 * `most`: for words in a box that has no room to grow.
 */
@Composable
internal fun atMost(size: TextUnit, most: Dp): TextUnit =
    with(LocalDensity.current) { if (size.toDp() <= most) size else most.toSp() }

/** How many times its size text is shown at, never less than one: what a box of words widens by. */
@Composable
internal fun textGrowth(): Float = LocalDensity.current.fontScale.coerceAtLeast(1f)

/**
 * How many of `count` choices go side by side in `room` pixels when the
 * widest takes `widest`: all of them when they fit, else rows as even as
 * can be.
 */
internal fun choicesAcross(count: Int, widest: Int, room: Int): Int {
    if (count <= 1) return 1
    val most = (count downTo 1).firstOrNull { widest.toLong() * it <= room } ?: 1
    val rows = (count + most - 1) / most
    return (count + rows - 1) / rows
}
