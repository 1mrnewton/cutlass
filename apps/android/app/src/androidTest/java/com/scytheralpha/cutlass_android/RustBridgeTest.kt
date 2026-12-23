package com.scytheralpha.cutlass_android

import android.annotation.SuppressLint
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.EditorException
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.RowGroup
import uniffi.cutlass_ffi_bindings.StripGrab
import uniffi.cutlass_ffi_bindings.StripTouch
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.ToolKind
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.toolBar

/** The app's calls into the Rust library, on the phone. */
@RunWith(AndroidJUnit4::class)
class RustBridgeTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    private fun scratch(): File =
        File(context.cacheDir, "bridge-${System.nanoTime()}").apply { mkdirs() }

    @Test
    fun a_new_project_is_listed_and_opens_empty() {
        val root = scratch()
        val bundle = File(root, "bundle").apply { mkdirs() }
        val path = createProject(root.path)
        val listed = listProjects(root.path)
        assertTrue(listed.any { it.path == path })
        val editor = Editor.open(root.path, bundle.path, path)
        assertEquals(0L, editor.durationUs())
        assertTrue(editor.lanes().all { it.clips.isEmpty() })
        root.deleteRecursively()
    }

    @Test
    fun a_file_that_is_not_media_is_refused() {
        val root = scratch()
        val bundle = File(root, "bundle").apply { mkdirs() }
        val editor = Editor.open(root.path, bundle.path, createProject(root.path))
        val junk = File(root, "junk.mp4").apply { writeText("not a movie") }
        var refused = false
        try {
            editor.import(junk.path)
        } catch (_: EditorException) {
            refused = true
        }
        assertTrue(refused)
        assertEquals(0L, editor.durationUs())
        root.deleteRecursively()
    }

    @SuppressLint("DiscouragedApi")
    @Test
    fun every_tool_on_every_bar_has_its_hugeicon() {
        val resources = context.resources
        for (bar in ToolBar.entries) {
            for (tool in toolBar(bar)) {
                val id = resources.getIdentifier(assetName(tool.kind.icon), "drawable", context.packageName)
                assertNotEquals("${tool.kind} has no drawable", 0, id)
            }
        }
        for (kind in ToolKind.entries) {
            val id = resources.getIdentifier(assetName(kind.icon), "drawable", context.packageName)
            assertNotEquals("$kind has no drawable", 0, id)
        }
    }

    /**
     * What the strip's calls cost through JNA, in the log under `strip-time`: a finger move, with the snap and the
     * landing, and the rows of a long project after an edit. Machines differ, so no time is asserted.
     */
    @Test
    fun a_held_clip_follows_a_finger_and_the_time_it_takes_is_logged() {
        val root = scratch()
        val bundle = File(root, "bundle").apply { mkdirs() }
        val still = File(root, "pattern.png")
        InstrumentationRegistry.getInstrumentation().context.assets.open("pattern.png").use { input ->
            still.outputStream().use { input.copyTo(it) }
        }
        val editor = Editor.open(root.path, bundle.path, createProject(root.path))
        val media = editor.import(still.path)
        repeat(20) { editor.append(media) }
        repeat(20) { editor.addOverlay(media, it * 4_000_000L) }
        val lanes = editor.lanes()
        val held = lanes.first { it.group == RowGroup.OVERLAYS }.clips.first()

        val strip = StripTouch()
        strip.setView(390.0, 300.0, 60.0 / 1_000_000)
        strip.setLanes(lanes, RowGroup.OVERLAYS)
        val start = strip.begin(held.id, StripGrab.MOVE, 0)!!
        assertNotNull(strip.giveSnap(start.look.drag, editor.dragSnap(held.id, null, start.snapUs), 0))
        logTime("drag") { step ->
            val look = strip.drag(step * 0.7, (step % 3) * 48.0, 200.0, 0)
            assertEquals(start.look.drag, look?.drag)
        }
        strip.cancel()

        val long = longProject(lanes.first { it.main }, held)
        logTime("setLanes, 1,000 clips", rounds = 60) { strip.setLanes(long, null) }
        root.deleteRecursively()
    }

    /** Four rows of 250 clips, `main` the last of them. */
    private fun longProject(main: Lane, clip: Clip): List<Lane> = List(4) { row ->
        val clips = List(250) { clip.copy(id = "$row-$it", startUs = it * 4_000_000L, durationUs = 3_000_000L) }
        val own = row == 3
        main.copy(id = "lane-$row", main = own, group = if (own) null else RowGroup.OVERLAYS, clips = clips)
    }

    /** Run `call` and log its median and its 95th in a hundred, in microseconds, once it has warmed up. */
    private fun logTime(what: String, rounds: Int = 2_000, call: (Int) -> Unit) {
        repeat(rounds / 4) { call(it) }
        val times = LongArray(rounds) { step ->
            val began = System.nanoTime()
            call(step)
            System.nanoTime() - began
        }
        times.sort()
        Log.i("strip-time", "$what: median ${times[rounds / 2] / 1_000} us, 95th ${times[rounds * 95 / 100] / 1_000} us")
    }
}
