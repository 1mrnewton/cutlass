package com.scytheralpha.cutlass_android

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The clip bar's one-tap edits on the phone, through the model the screens
 * use: a still mirrors, turns, crops and fades; a movie MediaCodec wrote
 * gives up its sound, takes a beat and freezes a frame; a picture goes on
 * an overlay row and back to main.
 */
@RunWith(AndroidJUnit4::class)
class ClipEditsTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context

    private suspend fun until(what: String, ready: () -> Boolean) {
        withTimeout(60_000) {
            while (!ready()) delay(50)
        }
        assertTrue(what, ready())
    }

    private suspend fun opened(scope: CoroutineScope): EditorModel {
        val model = EditorModel(createProject(Places.root), scope)
        until("the project opens") { !model.isOpening }
        return model
    }

    private fun EditorModel.clipsOn(kind: LaneKind, main: Boolean) =
        lanes.filter { it.kind == kind && it.main == main }.flatMap { it.clips }

    @Test
    fun the_clip_bar_edits_a_still_a_movie_and_an_overlay() = runBlocking {
        Places.set(target)
        val scratch = File(target.cacheDir, "edits-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        try {
            withContext(Dispatchers.Main) {
                val model = opened(scope)
                model.importFile(still.path)
                model.settled()
                val picture = model.selectedClip
                assertNotNull(model.notice?.text ?: "", picture)
                picture!!
                val can = model.clipState(picture)!!
                assertTrue(can.picture && can.canCrop && can.plays)
                assertFalse("a still is not moving", can.canFreeze || can.canExtract)

                model.toggleMirror(picture)
                model.settled()
                assertTrue(model.clipState(picture)!!.mirrored)
                model.turn(picture)
                model.settled()
                model.toggleCrop(picture)
                model.settled()
                assertTrue(model.clipState(picture)!!.crop.isNotEmpty())
                model.setFade(picture, 300_000, 500_000)
                model.settled()
                assertEquals(300_000L, model.fade(picture).inUs)
                assertEquals(500_000L, model.fade(picture).outUs)
                repeat(4) { model.undo() }
                model.settled()
                assertFalse(model.clipState(picture)!!.mirrored)
                assertFalse(model.clipState(picture)!!.crop.isNotEmpty())
                assertEquals(0L, model.fade(picture).inUs)

                model.setOpacity(picture, 0.4)
                model.settled()
                assertEquals(0.4, model.opacity(picture), 1e-6)
                model.undo()
                model.settled()
                assertEquals(1.0, model.opacity(picture), 1e-6)

                val mainBeforeCopy = model.lanes.first { it.main }.clips.size
                model.duplicate(picture)
                model.settled()
                val copy = model.selectedClip!!
                assertNotEquals(picture, copy)
                assertEquals(mainBeforeCopy + 1, model.lanes.first { it.main }.clips.size)
                model.undo()
                model.settled()
                model.selectedClip = picture

                model.clearNotice()
                model.settled()
                model.extractAudio(picture)
                model.settled()
                assertNotNull("a still has no sound to extract", model.notice)

                // A movie with a sound track, written by the phone's encoder.
                model.shorten(1_000_000)
                val editor = model.beginExport()!!
                val movie = File(scratch, "edits.mp4")
                withContext(Dispatchers.Default) {
                    editor.export(
                        movie.path,
                        720u,
                        object : ExportProgress {
                            override fun progress(done: ULong, total: ULong) = true
                        },
                    )
                }
                model.endExport()
                model.settled()

                val again = opened(scope)
                again.importFile(movie.path)
                again.settled()
                val video = again.selectedClip!!
                assertTrue(again.clipState(video)!!.canFreeze)

                again.extractAudio(video)
                again.settled()
                val sound = again.clipsOn(LaneKind.AUDIO, main = false).singleOrNull()
                assertNotNull(again.notice?.text ?: "", sound)
                assertEquals(sound!!.id, again.selectedClip)
                assertTrue(again.clipState(sound.id)!!.canBeat)

                again.seek(again.durationUs / 2)
                again.settled()
                again.toggleBeat(sound.id)
                again.settled()
                assertEquals(1, again.beats[sound.id]?.size)
                again.toggleBeat(sound.id)
                again.settled()
                assertNull(again.beats[sound.id])

                val mainBefore = again.clipsOn(LaneKind.VIDEO, main = true).size
                again.freeze(video)
                again.settled()
                assertEquals("Frame held", again.notice?.text)
                assertTrue(again.clipsOn(LaneKind.VIDEO, main = true).size > mainBefore)
                again.undo()
                again.settled()
                assertEquals(mainBefore, again.clipsOn(LaneKind.VIDEO, main = true).size)

                again.seek(0)
                again.settled()
                again.importOverlay(still.path)
                again.settled()
                val overlay = again.selectedClip!!
                assertTrue(again.clipsOn(LaneKind.VIDEO, main = false).any { it.id == overlay })
                again.toMain(overlay)
                again.settled()
                assertTrue(again.clipsOn(LaneKind.VIDEO, main = true).any { it.id == overlay })
            }
        } finally {
            scope.cancel()
            scratch.deleteRecursively()
        }
    }
}
