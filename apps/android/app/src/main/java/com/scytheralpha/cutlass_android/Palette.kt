package com.scytheralpha.cutlass_android

import androidx.compose.ui.graphics.Color
import uniffi.cutlass_ffi_bindings.themeColors

/**
 * The app's colors, by what they are for. The values live in the shared Rust
 * crate `cutlass-theme`, which every platform reads: change them there.
 */
object Palette {
    private val shared = themeColors()

    /** The button a screen is for, such as Export, and ink over it. */
    val button = solid(shared.button)
    val buttonInk = solid(shared.buttonInk)

    /** Sliders, the selected control, and other live accents, and ink over them. */
    val accent = solid(shared.accent)
    val accentInk = solid(shared.accentInk)

    val panel = solid(shared.panel)
    val bar = solid(shared.bar)
    val text = solid(shared.text)
    val muted = solid(shared.muted)

    /** The editor's own greys, from SwiftUI's `Color(white:)`. */
    val editor = white(0.06)
    val strip = white(0.09)
    val tools = white(0.11)
    val raised = white(0.17)

    fun white(level: Double): Color = Color(level.toFloat(), level.toFloat(), level.toFloat())

    /** An opaque color from `0xRRGGBB`. */
    private fun solid(hex: UInt): Color = Color(0xFF000000L or hex.toLong())
}
