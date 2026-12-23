package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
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
import uniffi.cutlass_ffi_bindings.ExportQuality
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The export sheet where it cannot be as tall as its rows: a phone held
 * sideways, and the largest text. Every row, the Export button last, can
 * be scrolled to and used.
 */
@RunWith(AndroidJUnit4::class)
class ExportSheetTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    @Before
    fun prepare() {
        Places.set(target)
    }

    @After
    fun close() {
        scope.cancel()
    }

    /** The sheet's choices in a space `height` dp tall, with text `fontScale` times its size. */
    private fun exportIsReached(width: Int, height: Int, fontScale: Float) {
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        var started = 0
        compose.setContent {
            val density = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(density.density, fontScale)) {
                Box(Modifier.width(width.dp).height(height.dp)) {
                    ExportSheetBody(busy = false, close = {}) {
                        ExportSheetChoosing(
                            model,
                            sides = listOf(720u, 1080u, 2160u),
                            side = 1080u,
                            chooseSide = {},
                            rates = listOf(24u, 30u, 60u),
                            rate = 0u,
                            chooseRate = {},
                            quality = ExportQuality.RECOMMENDED,
                            chooseQuality = {},
                            start = { started += 1 },
                        )
                    }
                }
            }
        }
        compose.waitForIdle()
        // The rows are taller than the space: the last ones start out of sight.
        compose.onNodeWithText("Resolution").assertIsDisplayed()
        for (row in listOf("Limiter", "Loudness")) {
            compose.onNodeWithText(row).performScrollTo().assertIsDisplayed()
        }
        val export = compose.onNode(hasText("Export") and hasClickAction())
        export.performScrollTo().assertIsDisplayed()
        export.performClick()
        compose.waitForIdle()
        assertEquals("the Export button was not reached", 1, started)
        compose.runOnUiThread { model.close() }
    }

    @Test
    fun export_is_reached_with_the_phone_sideways() = exportIsReached(width = 640, height = 300, fontScale = 1f)

    @Test
    fun export_is_reached_with_the_largest_text() = exportIsReached(width = 360, height = 640, fontScale = 2f)
}
