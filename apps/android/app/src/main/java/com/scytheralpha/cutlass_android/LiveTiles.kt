package com.scytheralpha.cutlass_android

import android.graphics.Bitmap
import android.os.SystemClock
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import java.nio.ByteBuffer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.drawTiles
import uniffi.cutlass_ffi_bindings.tileSide

/**
 * The tiles a picker shows playing, drawn live by Rust on the GPU: an
 * effect over its scene, or a transition between two, as on the iPhone.
 * One clock per picker asks for every tile on screen at once at the
 * preview rate, off the main thread, and a tile shows its newest picture.
 * A tile with none yet is grey, as a video's was before its first frame.
 */
@Stable
class LiveTiles(private val scope: CoroutineScope) {
    /** Each tile's newest picture, by id. */
    val pictures = mutableStateMapOf<String, ImageBitmap>()

    /** The tiles on screen, in the order they came; main thread only. */
    private val shown = mutableListOf<String>()
    private var clock: Job? = null
    private val started = SystemClock.uptimeMillis()

    fun show(id: String) {
        if (id in shown) return
        shown += id
        if (clock == null) start()
    }

    fun hide(id: String) {
        shown.remove(id)
        pictures.remove(id)
    }

    fun stop() {
        clock?.cancel()
        clock = null
    }

    private fun start() {
        clock = scope.launch {
            while (isActive && shown.isNotEmpty()) {
                val ids = shown.toList()
                val elapsed = (SystemClock.uptimeMillis() - started) * 1000
                val drawn = withContext(Dispatchers.Default) {
                    drawTiles(ids, elapsed).map(::picture)
                }
                for ((id, picture) in ids.zip(drawn)) {
                    if (picture != null && id in shown) pictures[id] = picture
                }
                delay(1000L / RATE)
            }
            clock = null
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

/** A picker's tiles, stopped when the picker goes. */
@Composable
fun rememberLiveTiles(): LiveTiles {
    val scope = rememberCoroutineScope()
    val tiles = remember { LiveTiles(scope) }
    DisposableEffect(tiles) { onDispose { tiles.stop() } }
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
