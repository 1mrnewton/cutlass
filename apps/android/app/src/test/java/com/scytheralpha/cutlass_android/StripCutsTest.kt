package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.Cut

class StripCutsTest {
    private val count = 1_000

    /** Main's clips, counting each one looked at. */
    private val clips = object : AbstractList<Clip>() {
        var looks = 0
        private val all = List(count) { Clip("clip$it", "", it * 10L, 10, 1.0, 1.0, emptyList()) }
        override val size get() = all.size
        override fun get(index: Int): Clip {
            looks++
            return all[index]
        }
    }
    private val cuts = List(count - 1) { Cut("clip$it", (it + 1) * 10L, null, "", 0, 0, 0) }

    private fun hidden(selected: String?): List<Long> {
        clips.looks = 0
        val shown = shownCuts(cuts, clips, selected).toSet()
        assertTrue("${clips.looks} looks at $count clips", clips.looks <= count)
        return cuts.filter { it !in shown }.map { it.atUs }
    }

    @Test
    fun only_the_buttons_on_the_selected_clips_edges_hide() {
        assertEquals(listOf(10L), hidden("clip0"))
        assertEquals(listOf(50L, 60L), hidden("clip5"))
        assertEquals(listOf(9_990L), hidden("clip999"))
    }

    @Test
    fun a_clip_on_another_row_or_none_hides_no_button() {
        assertEquals(emptyList<Long>(), hidden("overlay"))
        assertEquals(emptyList<Long>(), hidden(null))
    }
}
