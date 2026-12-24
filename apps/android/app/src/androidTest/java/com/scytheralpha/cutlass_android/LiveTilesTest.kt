package com.scytheralpha.cutlass_android

import androidx.activity.ComponentActivity
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.lifecycle.Lifecycle
import androidx.test.espresso.Espresso
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/** The effects' tiles are drawn while they can be seen, and only then. */
@RunWith(AndroidJUnit4::class)
class LiveTilesTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String

    /** Rounds of tiles asked for. */
    private val rounds = AtomicInteger(0)

    @Before
    fun prepare() {
        Places.set(target)
        val still = File(File(target.cacheDir, "tiles-${System.nanoTime()}").apply { mkdirs() }, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.notice?.text ?: "no clip", model.hasClips)
        compose.runOnUiThread { model.close() }
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
        still.parentFile?.deleteRecursively()
    }

    @After
    fun close() {
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** Rounds asked for in the next two seconds, once the one under way is done. */
    private fun roundsNow(): Int {
        pass(500)
        val before = rounds.get()
        pass(2_000)
        return rounds.get() - before
    }

    /** Let `ms` go by, on the screen's clock and on the wall's. */
    private fun pass(ms: Long) {
        repeat((ms / 50).toInt()) {
            compose.mainClock.advanceTimeBy(50)
            Thread.sleep(10)
        }
    }

    private fun tap(name: String) {
        val button = (hasText(name) or hasContentDescription(name)) and hasClickAction()
        compose.waitUntil(60_000) { compose.onAllNodes(button).fetchSemanticsNodes().isNotEmpty() }
        val node = compose.onAllNodes(button).onFirst()
        runCatching { node.performScrollTo() }
        node.performClick()
    }

    @Test
    fun tiles_are_drawn_only_while_they_can_be_seen() {
        val summary = listProjects(Places.root).first { it.path == project }
        compose.setContent {
            CompositionLocalProvider(
                LocalTileDrawer provides { ids, _ ->
                    rounds.incrementAndGet()
                    ids.map { ByteArray(0) }
                },
            ) { EditorScreen(summary) {} }
        }
        compose.waitUntil(60_000) {
            compose.onAllNodes(hasContentDescription("Mute clip audio")).fetchSemanticsNodes().isNotEmpty()
        }
        tap("Effects")
        tap("Video effects")
        compose.waitUntil(30_000) { rounds.get() > 0 }
        assertTrue("they play", roundsNow() > 5)

        tap("Export")
        assertEquals("drawn under the export sheet", 0, roundsNow())
        Espresso.pressBack()
        assertTrue("they go on after the sheet", roundsNow() > 5)

        tap("Full screen")
        assertEquals("drawn under the full screen", 0, roundsNow())
        tap("Exit full screen")
        assertTrue("they go on after the full screen", roundsNow() > 5)

        compose.activityRule.scenario.moveToState(Lifecycle.State.CREATED)
        assertEquals("drawn out of sight", 0, roundsNow())
        compose.activityRule.scenario.moveToState(Lifecycle.State.RESUMED)
        assertTrue("they go on when it is back", roundsNow() > 5)
    }
}
