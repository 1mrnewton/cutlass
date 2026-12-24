package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Test

class HoldsTest {
    private val said = ArrayList<String>()
    private val holds = Holds<String> { key, on -> said += "$key ${if (on) "on" else "off"}" }

    @Test
    fun the_switch_stays_on_until_the_last_holder_lets_go() {
        // The panel holds, the banner that takes over holds, then the panel is let go late.
        holds.hold("window")
        holds.hold("window")
        holds.release("window")
        assertEquals(listOf("window on"), said)
        holds.release("window")
        assertEquals(listOf("window on", "window off"), said)
        // And on again for the next job.
        holds.hold("window")
        assertEquals(listOf("window on", "window off", "window on"), said)
    }

    @Test
    fun each_window_is_counted_on_its_own_and_a_release_too_many_does_nothing() {
        holds.hold("editor")
        holds.hold("sheet")
        holds.release("sheet")
        holds.release("sheet")
        assertEquals(listOf("editor on", "sheet on", "sheet off"), said)
        holds.release("editor")
        holds.release("editor")
        assertEquals(listOf("editor on", "sheet on", "sheet off", "editor off"), said)
    }
}
