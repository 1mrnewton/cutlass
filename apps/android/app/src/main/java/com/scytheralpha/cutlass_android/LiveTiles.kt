package com.scytheralpha.cutlass_android

import android.graphics.Bitmap
import android.os.SystemClock
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import java.nio.ByteBuffer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.drawTiles
import uniffi.cutlass_ffi_bindings.tileSide

/**
 * The tiles a picker shows playing, drawn live by Rust on the GPU: an
 * effect over its scene, or a transition between two, as on the iPhone.
 * One clock per picker asks for every tile on screen at once at the
 * preview rate, off the main thread, and a tile shows its newest picture.
 * A tile with none yet is grey, as a video's was before its first frame.
 * `draw` answers each tile's RGBA after playing for some microseconds.
 */
@Stable
class LiveTiles(private val draw: (List<String>, Long) -> List<ByteArray>) {
    /** Each tile's newest picture, by id. */
    val pictures = mutableStateMapOf<String, ImageBitmap>()

    /** The tiles on screen, in the order they came; main thread only. */
    private val shown = mutableStateListOf<String>()
    private val started = SystemClock.uptimeMillis()

    fun show(id: String) {
        if (id !in shown) shown += id
    }

    fun hide(id: String) {
        shown.remove(id)
        pictures.remove(id)
    }

    /** Draw the tiles shown, again and again, until the caller is cancelled. */
    suspend fun play() {
        snapshotFlow { shown.isNotEmpty() }.collectLatest { some ->
            while (some) {
                val ids = shown.toList()
                val elapsed = (SystemClock.uptimeMillis() - started) * 1000
                val drawn = withContext(Dispatchers.Default) {
                    draw(ids, elapsed).map(::picture)
                }
                for ((id, picture) in ids.zip(drawn)) {
                    if (picture != null && id in shown) pictures[id] = picture
                }
                delay(1000L / RATE)
            }
        }
    }

    private companion object {
        /** Steps a second, as the desktop's cards play. */
        const val RATE = 12

        /** A tile's RGBA as a picture; none for an empty one. */
        fun picture(bytes: ByteArray): ImageBitmap? {
            val side = tileSide().toInt()
            if (bytes.size != side * side * 4) return null
            // ARGB_8888 holds its pixels as RGBA bytes, as Rust draws them.
            val bitmap = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
            bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(bytes))
            return bitmap.asImageBitmap()
        }
    }
}

/**
 * Whether something is over the whole editor, such as the export sheet, so
 * its panels stay but nobody sees them.
 */
val LocalPanelsCovered = compositionLocalOf { false }

/** What draws the tiles: Rust, or a test's stand-in. */
internal val LocalTileDrawer = staticCompositionLocalOf<(List<String>, Long) -> List<ByteArray>> { ::drawTiles }

/**
 * A picker's tiles. They play while the picker can be seen: not under a
 * sheet or the full screen, where they stay as they are, and not while the
 * app is out of sight. Each round is GPU work an export wants too.
 */
@Composable
fun rememberLiveTiles(): LiveTiles {
    val draw = LocalTileDrawer.current
    val tiles = remember(draw) { LiveTiles(draw) }
    if (!LocalPanelsCovered.current) {
        val screen = LocalLifecycleOwner.current
        LaunchedEffect(tiles, screen) {
            screen.repeatOnLifecycle(Lifecycle.State.STARTED) { tiles.play() }
        }
    }
    return tiles
}

/** The tile `id` of `tiles`, playing while it is on screen. */
@Composable
fun LiveTile(id: String, tiles: LiveTiles, modifier: Modifier) {
    Box(modifier.background(Palette.white(0.18))) {
        tiles.pictures[id]?.let { picture ->
            Image(
                picture,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier.matchParentSize(),
            )
        }
    }
    DisposableEffect(id, tiles) {
        tiles.show(id)
        onDispose { tiles.hide(id) }
    }
}
