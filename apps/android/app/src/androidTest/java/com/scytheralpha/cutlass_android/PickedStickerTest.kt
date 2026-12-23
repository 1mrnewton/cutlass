package com.scytheralpha.cutlass_android

import android.content.ContentProvider
import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.ProviderInfo
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.OwnStickerChoice
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** A picked sticker whose provider names it without an extension, or not at all, is kept as one of yours. */
@RunWith(AndroidJUnit4::class)
@SdkSuppress(minSdkVersion = 29)
class PickedStickerTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var still: File
    private lateinit var project: String
    private lateinit var model: EditorModel

    /** Hands out `file` as a PNG called `name`. */
    private class Shelf(private val file: File, private val name: String?) : ContentProvider() {
        override fun onCreate() = true
        override fun getType(uri: Uri) = "image/png"
        override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor =
            ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)

        override fun query(uri: Uri, columns: Array<String>?, where: String?, args: Array<String>?, order: String?): Cursor =
            MatrixCursor(arrayOf(OpenableColumns.DISPLAY_NAME)).apply { addRow(arrayOf(name)) }

        override fun insert(uri: Uri, values: ContentValues?): Uri? = null
        override fun delete(uri: Uri, where: String?, args: Array<String>?) = 0
        override fun update(uri: Uri, values: ContentValues?, where: String?, args: Array<String>?) = 0
    }

    private fun offering(name: String?): Context {
        val shelf = Shelf(still, name).apply { attachInfo(target, ProviderInfo().apply { authority = "shelf" }) }
        val resolver = ContentResolver.wrap(shelf)
        return object : ContextWrapper(target) {
            override fun getContentResolver() = resolver
        }
    }

    @Before
    fun prepare() {
        Places.set(target)
        still = File(target.cacheDir, "sticker-${System.nanoTime()}.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        still.delete()
        runCatching { deleteProject(Places.root, project) }
    }

    private fun kept(ask: ((List<OwnStickerChoice>) -> Unit) -> Unit): List<OwnStickerChoice> {
        var heard: List<OwnStickerChoice>? = null
        compose.runOnUiThread { ask { heard = it } }
        compose.waitUntil(30_000) { heard != null }
        return heard!!
    }

    private fun keeps(name: String?) {
        val before = kept { model.ownStickers(it) }.map { it.fileName }.toSet()
        val after = kept { model.importOwnStickers(offering(name), scope, listOf(Uri.parse("content://shelf/1")), it) }
        val added = after.filter { it.fileName !in before }
        for (sticker in added) kept { model.removeOwnSticker(sticker.fileName, it) }
        assertEquals("Added 1 sticker to Yours", model.notice?.text)
        assertEquals(1, added.size)
    }

    @Test
    fun a_png_its_provider_names_without_an_extension_is_kept() = keeps("logo")

    @Test
    fun a_png_its_provider_gives_no_name_is_kept() = keeps(null)

    @Test
    fun a_png_whose_name_has_a_dot_but_no_extension_is_kept() = keeps("logo v1.2")

    @Test
    fun a_png_named_by_a_date_is_kept() = keeps("Screenshot 2026.12.23")

    @Test
    fun a_png_named_by_a_dot_alone_is_kept() = keeps(".")
}
