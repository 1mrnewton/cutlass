package com.scytheralpha.cutlass_android

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.os.SystemClock
import android.util.Log
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.Frame
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.PlaceChange
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.renameProject

/**
 * Move blur, slip and frameless compounds tried on the phone without a hand
 * on it, for bench and debug builds only, as the iPhone's `GapsBench.swift`.
 *
 * Launched with the extra `cutlassGapsA <steps>`, the app makes the project
 * "Gaps test A" afresh from `gaps-blue.png`, `gaps-red.png` and
 * `gaps-clip.mp4` in the app's external `gaps` folder and, for each step
 * named (joined by commas), runs the feature through the calls its page
 * makes, then reads back what landed:
 *
 * - `blur`: a red picture keyed to travel 400 canvas pixels a second over
 *   blue; the edge's soft pixels in the preview and in an export, with Move
 *   blur at 0, 2 and 4 frames.
 * - `slip`: the video trimmed to 1 s to 3 s with its sound taken off; a
 *   look at a slip, the slip, the sound following, undo, and a photo's
 *   refusal.
 * - `frameless`: a compound clip whose red picture is moved half past its
 *   frame and the compound halved; the colour past its frame with Frameless
 *   off and on.
 *
 * Every line goes to the `cutlass-gaps-a` log tag. The app is left open on
 * the project.
 */
object GapsBench {
    private const val TAG = "cutlass-gaps-a"
    private const val PROJECT = "Gaps test A"

    private var steps: List<String>? = null
    private var media: File? = null

    val on: Boolean get() = steps != null

    fun read(context: Context, intent: Intent?) {
        if (!BuildConfig.BENCH || intent == null) return
        steps = intent.getStringExtra("cutlassGapsA")?.split(',')?.map { it.trim() } ?: return
        media = context.getExternalFilesDir("gaps")
        say("asked: steps=$steps media=$media")
    }

    /** The test project's path, made afresh; null when no run was asked for. */
    fun openPath(): String? {
        if (!on) return null
        for (found in listProjects(Places.root).filter { it.name == PROJECT }) {
            runCatching { deleteProject(Places.root, found.path) }
        }
        return runCatching {
            val path = createProject(Places.root)
            renameProject(Places.root, path, PROJECT)
            path
        }.onFailure { say("could not make $PROJECT: $it") }.getOrNull()
    }

    private fun say(line: String) {
        Log.i(TAG, line)
    }

    suspend fun run(model: EditorModel) {
        val steps = steps ?: return
        val media = media ?: return say("no media folder")
        while (model.isOpening) delay(50)
        delay(500)
        val editor = model.offMain ?: return say("no editor")
        val exported = File(media, "gaps-blur.mp4")
        val sharp = File(media, "gaps-sharp.mp4")
        val lines = withContext(Dispatchers.Default) {
            val lines = mutableListOf<String>()
            runCatching {
                if ("blur" in steps) blur(editor, media, exported, sharp, lines::add)
                if ("slip" in steps) slip(editor, media, lines::add)
                if ("frameless" in steps) frameless(editor, media, lines::add)
                editor.save()
            }.onFailure { lines += "FAILED $it" }
            if ("blur" in steps) {
                lines += "export blur 2: ${exportedSoftPixels(exported, 1.0)}"
                lines += "export blur 0: ${exportedSoftPixels(sharp, 1.0)}"
            }
            lines
        }
        for (line in lines) say(line)
        model.reload()
        say("DONE")
    }

    // Move blur

    /** Pixels along the middle row that are neither the red picture nor the blue under it. */
    private fun softPixels(red: (Int) -> Int, width: Int): Int = (0 until width).count { red(it) in 41..214 }

    private fun softPixels(frame: Frame): Int {
        val width = frame.width.toInt()
        val row = frame.height.toInt() / 2
        return softPixels({ x -> frame.rgba[(row * width + x) * 4].toInt() and 0xFF }, width)
    }

    private fun exportedSoftPixels(file: File, seconds: Double): String {
        val reader = MediaMetadataRetriever()
        return try {
            reader.setDataSource(file.path)
            val image: Bitmap = reader.getFrameAtTime((seconds * 1_000_000).toLong(), MediaMetadataRetriever.OPTION_CLOSEST)
                ?: return "no frame"
            val row = image.height / 2
            "${softPixels({ x -> (image.getPixel(x, row) shr 16) and 0xFF }, image.width)} soft pixels of ${image.width}x${image.height}"
        } catch (error: Exception) {
            "no frame: $error"
        } finally {
            reader.release()
        }
    }

    private val quiet = object : ExportProgress {
        override fun progress(done: ULong, total: ULong) = true
    }

    private fun blur(editor: EditorInterface, media: File, exported: File, sharp: File, report: (String) -> Unit) {
        editor.append(editor.`import`(File(media, "gaps-blue.png").path))
        val red = editor.addOverlay(editor.`import`(File(media, "gaps-red.png").path), 0)
        editor.setPlace(red, 0, PlaceChange.Scale(0.5))
        editor.toggleKeyframe(red, 500_000)
        editor.setPlace(red, 500_000, PlaceChange.Position(-200.0, 0.0))
        editor.toggleKeyframe(red, 1_500_000)
        editor.setPlace(red, 1_500_000, PlaceChange.Position(200.0, 0.0))
        val x = { time: Long -> editor.place(red, time)?.x?.toInt() }
        report("red keyed: x ${x(500_000)} at 0.5 s, ${x(1_000_000)} at 1 s, ${x(1_500_000)} at 1.5 s")
        for (frames in listOf(0.0, 2.0, 4.0)) {
            editor.setMoveBlur(red, frames)
            val read = editor.moveBlur(red)
            val started = SystemClock.elapsedRealtime()
            val frame = editor.frame(1_000_000)
            val took = SystemClock.elapsedRealtime() - started
            report("preview blur $frames (read $read): ${softPixels(frame)} soft pixels of ${frame.width}x${frame.height}, frame in $took ms")
        }
        report("preview blur 4 standing still at 2.5 s: ${softPixels(editor.frame(2_500_000))} soft pixels")
        runCatching { editor.setMoveBlur(red, 4.5) }
            .onSuccess { report("blur 4.5 was taken: WRONG") }
            .onFailure { report("blur 4.5 refused: ${it.message}") }
        editor.setMoveBlur(red, 2.0)
        exported.delete()
        val started = SystemClock.elapsedRealtime()
        val done = editor.export(exported.path, 720u, quiet)
        report("exported ${done.width}x${done.height}, ${done.frames} frames in ${SystemClock.elapsedRealtime() - started} ms")
        editor.undo()
        report("undo: blur ${editor.moveBlur(red)}")
        editor.setMoveBlur(red, 0.0)
        report("preview blur 0 again: ${softPixels(editor.frame(1_000_000))} soft pixels")
        sharp.delete()
        editor.export(sharp.path, 720u, quiet)
        editor.setMoveBlur(red, 2.0)
    }

    // Slip

    private fun slip(editor: EditorInterface, media: File, report: (String) -> Unit) {
        val start = editor.snapshot().durationUs
        val clip = editor.append(editor.`import`(File(media, "gaps-clip.mp4").path))
        // Trim it to 1 s to 3 s of the file.
        editor.trim(clip, true, start + 1_000_000, 0, 0)
        val placed = editor.snapshot().lanes.flatMap { it.clips }.firstOrNull { it.id == clip }
            ?: return report("slip: the clip is gone")
        editor.trim(clip, false, placed.startUs + 2_000_000, 0, 0)
        editor.extractAudio(clip)
        val sound = editor.snapshot().lanes.filter { it.kind == LaneKind.AUDIO }.flatMap { it.clips }.lastOrNull()?.id
        val look = { id: String, moved: Long -> editor.slipLook(id, moved, 0, 20_000_000, 0.0001, 52.0) }
        val soundAt = { sound?.let { runCatching { look(it, 0).startUs.toString() }.getOrElse { "?" } } ?: "none" }
        val before = editor.snapshot().lanes.flatMap { it.clips }.firstOrNull { it.id == clip }
        val first = look(clip, 0)
        report("slip: clip ${first.startUs} for ${first.lengthUs} of ${first.mediaUs}, at ${before?.startUs} for ${before?.durationUs}; sound ${soundAt()}")
        // Dragging left half a second shows later footage.
        val started = SystemClock.elapsedRealtime()
        val ahead = look(clip, -500_000)
        report("slip look -0.5 s: start ${ahead.startUs}, ${ahead.tiles.size} tiles, in ${SystemClock.elapsedRealtime() - started} ms")
        val landed = editor.slip(clip, -500_000)
        val after = editor.snapshot().lanes.flatMap { it.clips }.firstOrNull { it.id == clip }
        report("slip -0.5 s: start $landed, clip at ${after?.startUs} for ${after?.durationUs}; sound ${soundAt()}")
        report("slip far right: start ${editor.slip(clip, 9_000_000)}; far left: start ${editor.slip(clip, -9_000_000)}")
        repeat(3) { editor.undo() }
        report("undo three: clip ${look(clip, 0).startUs}; sound ${soundAt()}")
        val photo = editor.snapshot().lanes.firstOrNull { it.main }?.clips?.firstOrNull()?.id.orEmpty()
        report("photo can slip: ${editor.canSlip(photo)}")
        runCatching { editor.slip(photo, 100_000) }
            .onSuccess { report("photo slipped: WRONG") }
            .onFailure { report("photo slip refused: ${it.message}") }
        editor.slip(clip, -500_000)
    }

    // Frameless

    /** The colour of the canvas at a share of its width, on the middle row. */
    private fun colour(frame: Frame, share: Double): String {
        val width = frame.width.toInt()
        val x = minOf((width * share).toInt(), width - 1)
        val at = ((frame.height.toInt() / 2) * width + x) * 4
        val r = frame.rgba[at].toInt() and 0xFF
        val g = frame.rgba[at + 1].toInt() and 0xFF
        val b = frame.rgba[at + 2].toInt() and 0xFF
        val name = if (r > 180 && b < 80) "red" else if (b > 180 && r < 80) "blue" else "other"
        return "$name ($r,$g,$b)"
    }

    private fun frameless(editor: EditorInterface, media: File, report: (String) -> Unit) {
        val start = editor.snapshot().durationUs + 1_000_000
        // A blue ground and a red picture over it, from `start`.
        editor.append(editor.`import`(File(media, "gaps-blue.png").path))
        val red = editor.addOverlay(editor.`import`(File(media, "gaps-red.png").path), start)
        val compound = editor.createCompound(listOf(red))
        editor.openCompound(compound)
        val inside = editor.snapshot().lanes.flatMap { it.clips }.firstOrNull()?.id.orEmpty()
        // Half its width right: its right half past the compound's frame.
        val was = editor.place(inside, 0)
        editor.setPlace(inside, 0, PlaceChange.Position(320.0, 0.0))
        report("inside: $was then ${editor.place(inside, 0)}")
        editor.closeCompound()
        editor.setPlace(compound, start, PlaceChange.Scale(0.5))
        val time = start + 500_000
        report("frameless read: ${editor.frameless(compound)}")
        for (on in listOf(false, true, false)) {
            editor.setFrameless(compound, on)
            val frame = editor.frame(time)
            report("frameless $on: at 70% ${colour(frame, 0.7)}, at 87% ${colour(frame, 0.87)}, at 20% ${colour(frame, 0.2)}")
        }
        editor.undo()
        report("undo: frameless ${editor.frameless(compound)}")
        val photo = editor.snapshot().lanes.firstOrNull { it.main }?.clips?.firstOrNull()?.id.orEmpty()
        runCatching { editor.setFrameless(photo, true) }
            .onSuccess { report("photo went frameless: WRONG") }
            .onFailure { report("photo frameless refused: ${it.message}") }
    }
}
