package com.scytheralpha.cutlass_android

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which clips the strip composes: those within its own width more each side, in a strip 300 dp wide. */
class NearStripTest {
    private fun near(left: Float, width: Float, push: Float = 0f) = nearStrip(left, width, push, 300f)

    @Test
    fun a_clip_on_screen_or_a_strip_away_is_near() {
        assertTrue(near(0f, 10f))
        assertTrue(near(-300f, 10f))
        assertTrue(near(599f, 10f))
        assertTrue("a long clip around the whole strip", near(-5_000f, 10_000f))
    }

    @Test
    fun a_clip_past_what_is_drawn_is_not() {
        assertFalse(near(-400f, 60f))
        assertFalse(near(640f, 10f))
    }

    @Test
    fun a_clip_pushed_into_view_by_a_trim_is_near_and_so_is_one_pushed_out() {
        assertTrue(near(2_000f, 100f, push = -1_800f))
        assertTrue(near(200f, 100f, push = 5_000f))
        assertFalse(near(2_000f, 100f, push = -100f))
    }
}
