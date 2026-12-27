package com.scytheralpha.cutlass_android

import android.Manifest
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.createProject

/**
 * A shared movie can still be read once the export sheet has closed: the app
 * it went to may upload it in the background, or send it with a mail later.
 */
@RunWith(AndroidJUnit4::class)
class ExportShareTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val scratch = File(target.cacheDir, "share-${System.nanoTime()}")
    private val links = mutableListOf<Uri>()

    /** The app's context, which keeps what is shared and shows no chooser. */
    private inner class Sharing(base: Context) : ContextWrapper(base) {
        override fun startActivity(intent: Intent) {
            @Suppress("DEPRECATION")
            val send = intent.getParcelableExtra<Intent>(Intent.EXTRA_INTENT)!!
            assertTrue(send.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION != 0)
            @Suppress("DEPRECATION")
            links += send.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)!!
        }
    }

    private object NoSounds : ExportSounds {
        override fun due(editor: Editor): UInt = 0u
        override fun ready(root: String) = true
        override fun question() = ""
        override fun download(root: String, progress: AiProgress) = Unit
        override fun clean(editor: Editor, progress: AiProgress) = Unit
    }

    @Before
    fun prepare() {
        Places.set(target)
        if (Build.VERSION.SDK_INT >= 33) {
            instrumentation.uiAutomation.grantRuntimePermission(target.packageName, Manifest.permission.POST_NOTIFICATIONS)
        }
        scratch.mkdirs()
    }

    @After
    fun close() {
        ExportService.end(target)
        scope.cancel()
        scratch.deleteRecursively()
        ExportFolders.shared(target.cacheDir).deleteRecursively()
        for (link in links.toSet()) runCatching { target.contentResolver.delete(link, null, null) }
    }

    /** A project with one photo, so there is something to export. */
    private fun project(): EditorModel {
        val still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.notice?.text ?: "no clip", model.hasClips)
        runBlocking(Dispatchers.Main) { model.shorten() }
        return model
    }

    /** Export, tap Share twice and Done, and read the shared movie only then. */
    private fun sharedIsReadAfterTheSheet(
        says: String,
        save: suspend (Context, File, suspend () -> Boolean) -> ExportSheetSave,
    ) {
        val model = project()
        var open by mutableStateOf(true)
        var movie = ByteArray(0)
        compose.setContent {
            CompositionLocalProvider(LocalContext provides Sharing(LocalContext.current)) {
                if (open) {
                    ExportSheet(model, "Shared film", NoSounds, { context, file, ask ->
                        movie = file.readBytes()
                        save(context, file, ask)
                    }) { open = false }
                }
            }
        }
        compose.onNode(hasText("Export") and hasClickAction()).performScrollTo().performClick()
        compose.waitUntil(120_000) { compose.onAllNodesWithText(says).fetchSemanticsNodes().isNotEmpty() }
        repeat(2) { compose.onNode(hasText("Share") and hasClickAction()).performScrollTo().performClick() }
        compose.waitUntil(10_000) { links.size == 2 }
        compose.onNode(hasText("Done") and hasClickAction()).performScrollTo().performClick()
        compose.waitUntil(10_000) { !open }
        compose.waitForIdle()

        assertTrue("a movie was written", movie.size > 1_000)
        assertEquals(links[0], links[1])
        val read = target.contentResolver.openInputStream(links[0])!!.use { it.readBytes() }
        assertArrayEquals(movie, read)
        assertTrue("one movie is kept", ExportFolders.writing(target.cacheDir).list().orEmpty().isEmpty())
        compose.runOnUiThread { model.close() }
    }

    @Test
    fun a_saved_movie_is_shared_from_movies() =
        sharedIsReadAfterTheSheet("Saved to Movies", ::saveExportToMovies)

    /** Room for no second movie, as on a nearly full phone. */
    @Test
    fun a_movie_is_saved_with_no_room_for_a_second_one() =
        sharedIsReadAfterTheSheet("Saved to Movies") { context, file, _ ->
            saveExportToMediaStore(context, file, room = 0).also { assertEquals("moved, not copied", 0L, file.length()) }
        }

    @Test
    fun a_movie_that_cannot_be_kept_is_not_offered() {
        val model = project()
        compose.setContent {
            ExportSheet(model, "Lost film", NoSounds, { _, file, _ ->
                file.delete()
                ExportSheetSave.Failed
            }) {}
        }
        compose.onNode(hasText("Export") and hasClickAction()).performScrollTo().performClick()
        compose.waitUntil(120_000) { compose.onAllNodesWithText("Try again").fetchSemanticsNodes().isNotEmpty() }
        assertTrue(compose.onAllNodesWithText("Share").fetchSemanticsNodes().isEmpty())
        compose.runOnUiThread { model.close() }
    }

    @Test
    fun a_movie_that_was_not_saved_is_kept_for_the_app_it_went_to() =
        sharedIsReadAfterTheSheet("The movie could not be saved. Share it instead.") { _, _, _ -> ExportSheetSave.Failed }

    /** Android 9 shares a saved movie by its file. */
    @Test
    fun a_file_in_movies_has_a_link() {
        @Suppress("DEPRECATION")
        val movies = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES)
        val link = fileLink(target, File(movies, "Cutlass/Film.mp4"))
        assertEquals("content://${target.packageName}.files/movies/Film.mp4", link.toString())
    }
}
