package com.scytheralpha.cutlass_android

import java.util.Locale

/** The colors the panels offer as swatches, as a screen reader says them: by digit, `#46A758` says nothing. */
private val colorNames = mapOf(
    // The colors for text, shapes and the background, from Rust.
    "#000000" to "Black",
    "#FFFFFF" to "White",
    "#808080" to "Grey",
    "#E5484D" to "Red",
    "#F76B15" to "Orange",
    "#FFC53D" to "Yellow",
    "#46A758" to "Green",
    "#12A594" to "Teal",
    "#0090FF" to "Blue",
    "#6E56CF" to "Purple",
    "#D6409F" to "Pink",
    "#8D6E63" to "Brown",
    // The colors of screens to key out.
    "#00FF00" to "Bright green",
    "#00B140" to "Green",
    "#0047BB" to "Dark blue",
    "#0000FF" to "Blue",
)

/** What a swatch of `#rrggbb` is called; one with no name here keeps its digits. */
internal fun colorName(hex: String): String = colorNames[hex.uppercase(Locale.ROOT)] ?: hex
