package com.scytheralpha.cutlass_android

import android.net.Uri
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.core.app.ActivityOptionsCompat
import androidx.core.content.FileProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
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
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** Replace changes the clip it was asked for, whatever is tapped while the picked file is copied. */
@RunWith(AndroidJUnit4::class)
class ReplaceClipTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var folder: File
    private lateinit var project: String
    private lateinit var model: EditorModel

    /** The system's picker, which answers when the test does. */
    private class Picker : ActivityResultRegistry(), ActivityResultRegistryOwner {
        var asked: Int? = null
        override val activityResultRegistry: ActivityResultRegistry get() = this
        override fun <I, O> onLaunch(
            requestCode: Int,
            contract: ActivityResultContract<I, O>,
            input: I,
            options: ActivityOptionsCompat?,
        ) {
            asked = requestCode
        }
    }

    @Before
    fun prepare() {
        Places.set(target)
        folder = File(target.cacheDir, "exports/replace-${System.nanoTime()}").apply { mkdirs() }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        folder.deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    private fun picture(name: String): File = File(folder, name).also { file ->
        instrumentation.context.assets.open("pattern.png").use { input -> file.outputStream().use { input.copyTo(it) } }
    }

    private fun settle() {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
    }

    private fun names(): List<String> = model.lanes.first { it.main }.clips.map { it.name }

    @Test
    fun a_clip_tapped_during_the_copy_keeps_its_own_media() {
        for (name in listOf("first.png", "second.png")) {
            val file = picture(name)
            compose.runOnUiThread { model.importFile(file.path) }
            settle()
        }
        val (first, second) = model.lanes.first { it.main }.clips.map { it.id }
        val before = names()
        val picker = Picker()
        lateinit var open: (Pick) -> Unit
        compose.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides picker) {
                open = rememberClipPickers(model)
            }
        }
        val picked = FileProvider.getUriForFile(target, "${target.packageName}.files", picture("third.png"))

        compose.runOnUiThread {
            model.selectedClip = first
            open(Pick.REPLACE)
            picker.dispatchResult<Uri?>(picker.asked!!, picked)
            // The copy ends on this thread, so it cannot have yet.
            model.selectedClip = second
        }
        compose.waitUntil(30_000) { !model.isImporting }
        settle()

        assertEquals(model.notice?.text, listOf("third.png", before[1]), names())
    }
}
