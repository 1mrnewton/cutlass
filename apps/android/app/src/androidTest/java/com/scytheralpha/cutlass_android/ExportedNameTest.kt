package com.scytheralpha.cutlass_android

import android.net.Uri
import android.provider.MediaStore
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
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** A movie is written by Rust and kept in Movies under its project's name, in any script and however long. */
@RunWith(AndroidJUnit4::class)
class ExportedNameTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val folder = File(target.cacheDir, "exports/name-${System.nanoTime()}")
    private val entries = mutableListOf<Uri>()

    /** Export a photo from a project called `name`, save it to Movies, and give the name it has there. */
    private suspend fun exported(editor: Editor, name: String): String {
        val movie = exportFileNamed(folder, name)
        val quiet = object : ExportProgress {
            override fun progress(done: ULong, total: ULong) = true
        }
        val saved = withContext(Dispatchers.Default) {
            editor.export(movie.path, 720u, quiet)
            saveExportToMediaStore(target, movie)
        }
        assertTrue("Movies did not take $name", saved is ExportSheetSave.Saved)
        val entry = (saved as ExportSheetSave.Saved).link
        entries += entry
        return target.contentResolver.query(entry, arrayOf(MediaStore.Video.Media.DISPLAY_NAME), null, null, null)!!
            .use { row -> row.moveToFirst().let { row.getString(0) } }
    }

    @Test
    fun movies_has_the_name_as_it_is_written() = runBlocking {
        Places.set(target)
        val still = File(target.cacheDir, "name-${System.nanoTime()}.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val project = createProject(Places.root)
        try {
            withContext(Dispatchers.Main) {
                val model = EditorModel(project, scope)
                withTimeout(60_000) { while (model.isOpening) delay(20) }
                model.importFile(still.path)
                model.settled()
                model.shorten()
                val editor = model.beginExport()!!
                val mark = System.nanoTime()
                for (name in listOf("मेरी फिल्म $mark", "งานวันเกิดแม่ $mark", "என் படம் & v1.5 $mark")) {
                    assertEquals("$name.mp4", exported(editor, name))
                }
                // Too long for a file, twice: Movies adds a number to the second.
                val long = "$mark " + "งานวันเกิดแม่".repeat(40)
                val first = exported(editor, long).removeSuffix(".mp4")
                assertTrue("$first is not how the project's name begins", long.startsWith(first))
                assertTrue("only ${first.length} letters were kept", first.toByteArray().size > 180)
                val second = exported(editor, long)
                assertTrue("$second does not begin with the name", second.startsWith(first))
                model.endExport()
                model.close()
            }
        } finally {
            scope.cancel()
            still.delete()
            folder.deleteRecursively()
            for (entry in entries) runCatching { target.contentResolver.delete(entry, null, null) }
            runCatching { deleteProject(Places.root, project) }
        }
    }
}
