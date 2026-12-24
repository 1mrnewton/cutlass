package com.scytheralpha.cutlass_android

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.Assert.assertTrue
import uniffi.cutlass_ffi_bindings.TemplateMarkKind
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.deleteTemplate
import uniffi.cutlass_ffi_bindings.saveAsTemplate
import uniffi.cutlass_ffi_bindings.useTemplate

/**
 * A project made from a template of one photo to replace and two texts,
 * "First words" and "Second words", for a test that opens it in the
 * editor screen. [delete] takes the template and both projects away.
 */
internal class TemplateFixture private constructor(val project: String, private val template: String, private val source: String) {
    fun delete() {
        runCatching { deleteTemplate(Places.root, template) }
        runCatching { deleteProject(Places.root, project) }
        runCatching { deleteProject(Places.root, source) }
    }

    companion object {
        const val FIRST = "First words"
        const val SECOND = "Second words"

        fun make(): TemplateFixture {
            val instrumentation = InstrumentationRegistry.getInstrumentation()
            val target = instrumentation.targetContext
            Places.set(target)
            val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
            val source = createProject(Places.root)
            lateinit var model: EditorModel
            instrumentation.runOnMainSync { model = EditorModel(source, scope) }
            fun <T> onMain(read: () -> T): T {
                var value: T? = null
                instrumentation.runOnMainSync { value = read() }
                @Suppress("UNCHECKED_CAST")
                return value as T
            }
            fun until(what: String, met: () -> Boolean) {
                val end = System.nanoTime() + 60_000_000_000L
                while (!onMain(met)) {
                    assertTrue(what, System.nanoTime() < end)
                    Thread.sleep(50)
                }
            }
            fun settle() = repeat(3) {
                val sent = CountDownLatch(1)
                instrumentation.runOnMainSync { model.afterSent { sent.countDown() } }
                assertTrue(sent.await(60, TimeUnit.SECONDS))
            }
            until("the source project opens") { !model.isOpening }
            val photo = File(target.cacheDir, "template-fixture-${System.nanoTime()}.png")
            instrumentation.context.assets.open("pattern.png").use { input -> photo.outputStream().use { input.copyTo(it) } }
            instrumentation.runOnMainSync { model.importFile(photo.path) }
            settle()
            photo.delete()
            val photoClip = onMain { model.lanes.first { it.main }.clips.first().id }
            val texts = listOf(FIRST, SECOND).map { words ->
                var added: String? = null
                instrumentation.runOnMainSync { model.edit(then = { added = it }) { it.addText(words, "", 0L) } }
                until("the text is added") { added != null }
                added!!
            }
            instrumentation.runOnMainSync {
                model.setTemplateMark(photoClip, TemplateMarkKind.SLOT)
                texts.forEach { model.setTemplateMark(it, TemplateMarkKind.TEXT) }
            }
            settle()
            instrumentation.runOnMainSync { model.close() }
            val closed = CountDownLatch(1)
            EditorDoor.shared.leave { closed.countDown() }
            assertTrue(closed.await(60, TimeUnit.SECONDS))
            scope.cancel()
            val template = saveAsTemplate(Places.root, source, "Fixture ${System.nanoTime()}", "Mine")
            return TemplateFixture(useTemplate(Places.root, template), template, source)
        }
    }
}
