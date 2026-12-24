package com.scytheralpha.cutlass_android

import android.net.Uri
import androidx.activity.ComponentActivity
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.StateRestorationTester
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.core.app.ActivityOptionsCompat
import androidx.core.content.FileProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.OwnStickerChoice
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.listProjects

/**
 * A file picked for a panel after Android ended the app behind the system
 * picker. The editor comes back with nothing selected and no panel open,
 * so a picker kept by the Template or Stickers panel was not there to hear
 * the file, and it was dropped without a word.
 *
 * The app's own editor screen is driven, made anew from its saved state as
 * Android does. The system picker is a stand-in that keeps what was asked
 * for, and the test hands it the file.
 */
@RunWith(AndroidJUnit4::class)
class PickAfterRestartTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    /** The system pickers: what was launched waits for the test's answer. */
    private class Pickers : ActivityResultRegistry() {
        val launched: MutableList<Int> = Collections.synchronizedList(mutableListOf())

        override fun <I, O> onLaunch(
            requestCode: Int,
            contract: ActivityResultContract<I, O>,
            input: I,
            options: ActivityOptionsCompat?,
        ) {
            launched += requestCode
        }
    }

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val pickers = Pickers()
    private val owner = object : ActivityResultRegistryOwner {
        override val activityResultRegistry: ActivityResultRegistry = pickers
    }
    private val screen by lazy { StateRestorationTester(compose) }
    private lateinit var made: TemplateFixture
    private lateinit var model: EditorModel
    private lateinit var photo: File

    @Before
    fun open() {
        made = TemplateFixture.make()
        // Where the app's own provider hands files out, with their names and kinds.
        photo = File(File(target.cacheDir, "exports").apply { mkdirs() }, "restart-${System.nanoTime()}.png")
        instrumentation.context.assets.open("pattern.png").use { input -> photo.outputStream().use { input.copyTo(it) } }
        val summary: ProjectSummary = listProjects(Places.root).first { it.path == made.project }
        screen.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides owner) {
                EditorScreen(summary, { scope -> EditorModel(made.project, scope).also { model = it } }) {}
            }
        }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        // An empty screen, so the editor leaves and its project closes.
        runCatching { compose.runOnUiThread { compose.activity.setContentView(android.view.View(compose.activity)) } }
        compose.waitForIdle()
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        closed.await(60, TimeUnit.SECONDS)
        photo.delete()
        if (::made.isInitialized) made.delete()
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private fun until(what: String, met: () -> Boolean) {
        runCatching { compose.waitUntil(30_000) { met() } }
        assertTrue(what, met())
    }

    private fun <T> asked(read: (EditorInterface) -> T): T {
        var heard: Result<T>? = null
        compose.runOnUiThread { model.ask(read) { heard = it } }
        compose.waitUntil(30_000) { heard != null }
        return heard!!.getOrThrow()
    }

    private fun shows(text: String) = compose.onAllNodes(hasText(text)).fetchSemanticsNodes().isNotEmpty()

    private fun described(text: String) = compose.onAllNodes(hasContentDescription(text)).fetchSemanticsNodes().isNotEmpty()

    /** The editor made anew from what it saved, as when Android ended the app behind the picker. */
    private fun restart() {
        val before = model
        screen.emulateSavedInstanceStateRestore()
        until("the editor is made anew") { model !== before }
        assertEquals("the clip is still selected", null, model.selectedClip)
    }

    @Test
    fun a_photo_picked_for_a_templates_place_is_put_in_after_a_restart() {
        val clip = model.lanes.flatMap { it.clips }.map { it.id }.firstOrNull { id -> asked { it.templateView(id) } != null }
        assertNotNull("the project made from the template has no template clip", clip)
        assertFalse(asked { it.templateView(clip!!) }!!.places.first().filled)
        compose.runOnUiThread { model.selectedClip = clip }
        until("Template is on the clip's bar") { shows("Template") }
        compose.onNodeWithText("Template").performScrollTo().performClick()
        until("the panel shows its place") { described("Place 1, to be replaced") }
        compose.onNodeWithContentDescription("Place 1, to be replaced").performClick()
        until("the picker opens") { pickers.launched.size == 1 }

        restart()
        assertFalse("the panel is open again", described("Place 1, to be replaced"))
        compose.runOnUiThread { pickers.dispatchResult<Uri?>(pickers.launched[0], Uri.fromFile(photo)) }
        until("the project opens") { !model.isOpening }
        until("the pick is taken in") { !model.isImporting }
        settle()
        assertTrue("the picked photo is not in its place", asked { it.templateView(clip!!) }!!.places.first().filled)
        assertEquals(null, model.notice)
    }

    @Test
    fun a_sticker_file_picked_is_kept_after_a_restart() {
        fun mine(): List<OwnStickerChoice> = asked { it.ownStickers() }
        val before = mine().map { it.fileName }.toSet()
        until("Stickers is on the bar") { shows("Stickers") }
        compose.onNodeWithText("Stickers").performScrollTo().performClick()
        until("the panel opens") { shows("Yours") }
        compose.onNodeWithText("Yours").performClick()
        until("Import is offered") { described("Import a sticker") }
        compose.onNodeWithContentDescription("Import a sticker").performClick()
        until("the picker opens") { pickers.launched.size == 1 }

        restart()
        assertFalse("the panel is open again", described("Import a sticker"))
        // A sticker's kind is told by the name its provider gives it.
        val offered = FileProvider.getUriForFile(target, target.packageName + ".files", photo)
        compose.runOnUiThread { pickers.dispatchResult(pickers.launched[0], listOf(offered)) }
        until("the project opens") { !model.isOpening }
        until("the pick is taken in") { !model.isImporting }
        settle()
        val added = mine().filter { it.fileName !in before }
        for (sticker in added) asked { it.removeOwnSticker(sticker.fileName) }
        assertEquals("the picked sticker was not kept: ${model.notice?.text}", 1, added.size)
        assertEquals("Added 1 sticker to Yours", model.notice?.text)
    }
}
