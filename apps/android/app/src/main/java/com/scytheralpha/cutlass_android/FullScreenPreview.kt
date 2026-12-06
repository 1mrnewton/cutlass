package com.scytheralpha.cutlass_android

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import uniffi.cutlass_ffi_bindings.clock

/**
 * The preview filling the screen: the picture on black, a tap shows or
 * hides the controls, which are close, play, the clock and a bar to drag
 * the playhead along. Playing and seeking are the editor's own, so the
 * playhead is where it was left when this closes. It has a surface of its
 * own, which Rust shows on while it is open.
 */
@Composable
fun FullScreenPreview(model: EditorModel, close: () -> Unit) {
    val leave = {
        model.pause()
        close()
    }
    Dialog(
        onDismissRequest = leave,
        properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
    ) {
        // The status and navigation bars hide, as on iOS; a swipe shows them for a while.
        val view = LocalView.current
        val window = (view.parent as? DialogWindowProvider)?.window
        DisposableEffect(window) {
            if (window != null) {
                WindowCompat.getInsetsController(window, view).apply {
                    systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                    hide(WindowInsetsCompat.Type.systemBars())
                }
            }
            onDispose {}
        }
        var controls by remember { mutableStateOf(true) }
        Box(
            Modifier
                .fillMaxSize()
                .background(Color.Black)
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {
                    controls = !controls
                },
            contentAlignment = Alignment.Center,
        ) {
            PreviewSurface(model, Modifier.aspectRatio(model.canvasAspect), full = true)
            AnimatedVisibility(
                visible = controls,
                enter = fadeIn(tween(150)),
                exit = fadeOut(tween(150)),
            ) {
                CompositionLocalProvider(LocalContentColor provides Color.White) {
                    Column(
                        Modifier
                            .fillMaxSize()
                            .windowInsetsPadding(WindowInsets.safeDrawing)
                            .padding(horizontal = 12.dp),
                    ) {
                        Box(
                            Modifier
                                .size(44.dp)
                                .clickable(onClick = leave)
                                .semantics { contentDescription = "Exit full screen" },
                            contentAlignment = Alignment.Center,
                        ) { HugeIcon("close") }
                        Spacer(Modifier.weight(1f))
                        Bar(model)
                    }
                }
            }
        }
    }
}

/** Play, the clock, the bar to drag the playhead along, and the length. */
@Composable
private fun Bar(model: EditorModel) {
    // The bar's time while a finger is on it.
    var dragging by remember { mutableStateOf<Float?>(null) }
    val duration = model.durationUs.coerceAtLeast(1).toFloat()
    val digits = TextStyle(fontFeatureSettings = "tnum", fontSize = 12.sp, color = Color.White)
    Row(
        Modifier
            .fillMaxWidth()
            .padding(bottom = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        IconButton(
            if (model.isPlaying) "pause" else "play",
            if (model.isPlaying) "Pause" else "Play",
            size = 24,
        ) { model.togglePlay() }
        Text(clock(dragging?.toLong() ?: model.playheadUs), style = digits)
        Slider(
            value = (dragging ?: model.playheadUs.toFloat()).coerceIn(0f, duration),
            onValueChange = { value ->
                if (dragging == null) model.pause()
                dragging = value
                model.seek(value.toLong())
            },
            onValueChangeFinished = { dragging = null },
            valueRange = 0f..duration,
            colors = SliderDefaults.colors(
                thumbColor = Color.White,
                activeTrackColor = Color.White,
                inactiveTrackColor = Color.White.copy(alpha = 0.3f),
            ),
            modifier = Modifier
                .weight(1f)
                .semantics { contentDescription = "Playhead" },
        )
        Text(clock(model.durationUs), style = digits)
    }
}
