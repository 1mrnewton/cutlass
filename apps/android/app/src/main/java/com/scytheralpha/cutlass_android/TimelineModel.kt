package com.scytheralpha.cutlass_android

import android.graphics.BitmapFactory
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.Cut
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.Tile

/**
 * What the timeline keeps beside the model: the cuts between main clips,
 * the cover picture, the frames of a trim being dragged, and the slide of
 * time under a held clip or edge. The model holds one; the strip and its
 * sheets read it through the extensions below.
 */
class TimelineState(internal val scope: CoroutineScope) {
    /** The cuts between touching main clips, with their transitions. */
    var cuts by mutableStateOf(emptyList<Cut>())
        internal set

    /** The cut whose transition the panel edits, by the clip before it. */
    var selectedCut by mutableStateOf<String?>(null)

    /** The project's cover picture, read again after each edit. */
    var coverImage by mutableStateOf<ImageBitmap?>(null)
        internal set

    /** While an edge is dragged: the clip's tiles as the trim would leave it, and where that edge lands. */
    var trimFilm by mutableStateOf<TrimFilmShown?>(null)
        internal set

    internal var readEdit = -1
    internal var coverRead: Pair<String, Long>? = null
    internal var trimAsk: TrimAsk? = null
    internal var trimReading = false
    internal var edgeSpeed = 0.0
    internal var edgeSliding: Job? = null
    internal val fetching = mutableSetOf<String>()
}

/** The frames of a clip as a trim being dragged would leave it. */
data class TrimFilmShown(val id: String, val edgeUs: Long, val tiles: List<Tile>)

internal data class TrimAsk(val id: String, val startEdge: Boolean, val timeUs: Long)

val EditorModel.cuts: List<Cut> get() = timeline.cuts

var EditorModel.selectedCut: String?
    get() = timeline.selectedCut
    set(value) {
        timeline.selectedCut = value
    }

val EditorModel.coverImage: ImageBitmap? get() = timeline.coverImage

val EditorModel.trimFilm: TrimFilmShown? get() = timeline.trimFilm

/**
 * Read the cuts and the cover after an edit; the strip calls it each time
 * the edit count moves. The cover is decoded only when it is a new file or
 * was written again.
 */
fun EditorModel.readTimeline() {
    val editor = editor ?: return
    if (timeline.readEdit == edits) return
    timeline.readEdit = edits
    val cuts = runCatching { editor.cuts() }.getOrDefault(emptyList())
    if (timeline.cuts != cuts) timeline.cuts = cuts
    val selected = timeline.selectedCut
    if (selected != null && cuts.none { it.outgoingId == selected }) timeline.selectedCut = null
    val path = runCatching { editor.coverFile() }.getOrNull()
    if (path == null) {
        timeline.coverRead = null
        timeline.coverImage = null
        return
    }
    val read = path to File(path).lastModified()
    if (timeline.coverRead == read && timeline.coverImage != null) return
    timeline.coverRead = read
    timeline.scope.launch {
        val image = withContext(Dispatchers.IO) {
            runCatching { BitmapFactory.decodeFile(path)?.asImageBitmap() }.getOrNull()
        }
        if (timeline.coverRead == read) timeline.coverImage = image
    }
}

/** Mute or unmute every clip on a row. */
fun EditorModel.setMuted(lane: Lane, muted: Boolean) = edit { it.setRowMuted(lane.id, muted) }

/**
 * While a dragged clip or edge is held near a side of the strip, slide
 * time under it at `speed` dp a second, later in time when positive. 0
 * stops. A new speed takes over the running slide.
 */
fun EditorModel.edgeSlide(speed: Double) {
    val state = timeline
    state.edgeSpeed = speed
    if (speed == 0.0) {
        state.edgeSliding?.cancel()
        state.edgeSliding = null
        return
    }
    if (state.edgeSliding != null) return
    stopCoast()
    state.edgeSliding = state.scope.launch {
        var last = System.nanoTime()
        while (isActive) {
            delay(16)
            val now = System.nanoTime()
            val seconds = (now - last) / 1e9
            last = now
            seek(playheadUs + (state.edgeSpeed * seconds / pixelSize).toLong())
        }
    }
}

/**
 * While an edge of `clip` is dragged to `timeUs`, read the clip's tiles as
 * the trim would leave it, so the frames follow the finger. One read is out
 * at a time; the latest ask is read next.
 */
fun EditorModel.trimPreview(clip: String, startEdge: Boolean, timeUs: Long) {
    timeline.trimAsk = TrimAsk(clip, startEdge, timeUs)
    readTrimFilm()
}

/** The edge was let go and its clip read back. */
fun EditorModel.endTrimPreview() {
    timeline.trimAsk = null
    timeline.trimFilm = null
}

private fun EditorModel.readTrimFilm() {
    val state = timeline
    val ask = state.trimAsk ?: return
    val editor = editor ?: return
    if (state.trimReading || lastHalfWidth <= 0) return
    state.trimReading = true
    val size = pixelSize
    val at = playheadUs
    val reach = (lastHalfWidth / size).toLong() * 3
    state.scope.launch {
        val read = withContext(Dispatchers.Default) {
            runCatching {
                editor.trimFilm(
                    ask.id, ask.startEdge, ask.timeUs, at,
                    (at - reach).coerceAtLeast(0), at + reach, size, EditorModel.FILM_HEIGHT,
                )
            }.getOrNull()
        }
        state.trimReading = false
        val now = state.trimAsk
        if (now == null || now.id != ask.id) return@launch
        if (read != null && size == pixelSize) {
            state.trimFilm = TrimFilmShown(ask.id, read.edgeUs, read.tiles)
            fetchTrimThumbs(read.tiles)
        }
        if (now != ask) {
            readTrimFilm()
        } else if (read?.tiles?.any { !it.ready } == true) {
            // Pictures still decoding: ask again shortly.
            delay(150)
            if (state.trimAsk == ask) readTrimFilm()
        }
    }
}

/** Fetch the stored pictures of a trim's tiles not yet held. */
private fun EditorModel.fetchTrimThumbs(tiles: List<Tile>) {
    val editor = editor ?: return
    val state = timeline
    for (tile in tiles) {
        val key = tile.key
        if (!tile.ready || thumbs[key] != null || key in state.fetching) continue
        state.fetching += key
        state.scope.launch {
            val image = withContext(Dispatchers.Default) {
                runCatching { editor.thumb(key)?.bitmap() }.getOrNull()
            }
            state.fetching -= key
            if (image != null) thumbs[key] = image
        }
    }
}
