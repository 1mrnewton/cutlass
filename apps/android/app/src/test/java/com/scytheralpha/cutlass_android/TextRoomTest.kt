package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Test

/** How many choices of a segmented picker go side by side. */
class TextRoomTest {
    @Test
    fun choices_share_one_row_while_the_widest_fits() {
        assertEquals(3, choicesAcross(3, 100, 300))
        assertEquals(5, choicesAcross(5, 60, 300))
        assertEquals(1, choicesAcross(1, 500, 300))
    }

    @Test
    fun choices_that_do_not_fit_go_in_even_rows() {
        assertEquals(2, choicesAcross(3, 101, 300))
        // Three and two, not four and one.
        assertEquals(3, choicesAcross(5, 70, 300))
        assertEquals(2, choicesAcross(4, 90, 300))
    }

    @Test
    fun a_choice_wider_than_the_room_has_a_row_of_its_own() {
        assertEquals(1, choicesAcross(3, 400, 300))
        assertEquals(1, choicesAcross(0, 0, 300))
    }
}
