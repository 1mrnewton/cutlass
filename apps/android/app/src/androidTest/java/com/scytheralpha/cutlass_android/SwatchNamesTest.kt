package com.scytheralpha.cutlass_android

import androidx.compose.runtime.Composable
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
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

/** A screen reader says a swatch's color, not the digits it is written in. */
@RunWith(AndroidJUnit4::class)
class SwatchNamesTest {
    @get:Rule
    val compose = createComposeRule()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun open() {
        Places.set(InstrumentationRegistry.getInstrumentation().targetContext)
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(30_000) { !model.isOpening }
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** What the tiles between None and the last of `names` are called, in order. */
    private fun assertTiles(names: List<String>, panel: @Composable () -> Unit) {
        compose.setContent(panel)
        compose.waitForIdle()
        val said = compose.onAllNodes(SemanticsMatcher.keyIsDefined(SemanticsProperties.ContentDescription))
            .fetchSemanticsNodes()
            .flatMap { it.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty() }
        assertEquals(emptyList<String>(), said.filter { it.startsWith("#") })
        assertEquals(names, said.filter { it in names })
    }

    private val palette = listOf(
        "Black", "White", "Grey", "Red", "Orange", "Yellow",
        "Green", "Teal", "Blue", "Purple", "Pink", "Brown",
    )

    @Test
    fun chroma_key() = assertTiles(
        listOf("Bright green", "Green", "Dark blue", "Blue", "White", "Black"),
    ) { ChromaPanel(model, "clip") {} }

    @Test
    fun background() = assertTiles(palette) { BackgroundPanel(model) {} }

    @Test
    fun draw() = assertTiles(palette) { DrawPanel(model) {} }

    @Test
    fun text() = assertTiles(palette) { for (color in shapeColors) ColorTile(color, chosen = false) {} }
}
