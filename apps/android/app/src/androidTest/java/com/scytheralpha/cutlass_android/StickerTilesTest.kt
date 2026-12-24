package com.scytheralpha.cutlass_android

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.stickerChoicesIn

/**
 * The Stickers panel's tiles are drawn whatever becomes of the panel that
 * asked for them. One closed while its tiles were being drawn left them
 * blank in every project until the app was started again.
 */
@RunWith(AndroidJUnit4::class)
class StickerTilesTest {
    @get:Rule
    val compose = createComposeRule()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val held = CountDownLatch(1)
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        Places.set(InstrumentationRegistry.getInstrumentation().targetContext)
        project = createProject(Places.root)
        compose.runOnUiThread {
            // Another test may have drawn some.
            StickerPosters.images.clear()
            model = EditorModel(project, scope)
        }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        held.countDown()
        compose.runOnUiThread {
            StickerPosters.images.remove("test")
            model.close()
        }
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** Keep every thread tiles are drawn on busy until [held] opens. */
    private fun holdDrawing() {
        val threads = maxOf(2, Runtime.getRuntime().availableProcessors())
        val busy = CountDownLatch(threads)
        repeat(threads) {
            scope.launch(Dispatchers.Default) {
                busy.countDown()
                held.await()
            }
        }
        assertTrue(busy.await(30, TimeUnit.SECONDS))
    }

    @Test
    fun a_panel_closed_while_its_tiles_are_drawn_shows_them_when_opened_again() {
        var open by mutableStateOf(false)
        compose.setContent { if (open) StickersPanel(model) { open = false } }
        compose.waitForIdle()
        holdDrawing()
        compose.runOnUiThread { open = true }
        compose.waitForIdle()
        assertEquals("a tile was drawn before the panel closed", 0, StickerPosters.images.size)
        compose.runOnUiThread { open = false }
        compose.waitForIdle()
        held.countDown()
        compose.waitForIdle()
        compose.runOnUiThread { open = true }
        compose.waitForIdle()
        val shown = stickerChoicesIn("", "").filter { sticker ->
            compose.onAllNodesWithContentDescription(sticker.name).fetchSemanticsNodes().isNotEmpty()
        }
        assertTrue("only ${shown.size} tiles are in the panel", shown.size >= 5)
        fun blank() = shown.filter { "sticker:${it.id}" !in StickerPosters.images }.map { it.name }
        runCatching { compose.waitUntil(30_000) { blank().isEmpty() } }
        assertEquals("tiles left blank", emptyList<String>(), blank())
    }

    @Test
    fun a_tile_that_did_not_draw_is_tried_again() {
        var tries = 0
        fun ask(answer: ImageBitmap?): ImageBitmap? {
            var tile: ImageBitmap? = null
            compose.runOnUiThread {
                tile = StickerPosters.tile("test") {
                    tries += 1
                    answer
                }
            }
            return tile
        }
        assertNull(ask(null))
        compose.waitUntil(30_000) { ask(null); tries >= 2 }
        val picture = ImageBitmap(1, 1)
        compose.waitUntil(30_000) { ask(picture) === picture }
        val drawn = tries
        assertEquals(picture, ask(null))
        assertEquals("a tile that is kept is not drawn again", drawn, tries)
    }
}
