package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** An exported movie is called what its project is, in any script, and any project's name fits a file. */
class ExportNameTest {
    @Test
    fun a_name_keeps_its_vowel_signs_and_tone_marks() {
        for (name in listOf("मेरी फिल्म", "งานวันเกิดแม่", "என் படம்", "বিয়ের ভিডিও", "Ɛyɛ dɛ", "क्\u200Dष", "👨\u200D👩\u200D👧 day")) {
            assertEquals(name, exportStem(name))
        }
    }

    @Test
    fun a_name_keeps_the_signs_a_file_may_hold() {
        assertEquals("Mum & Dad's day_1.5 (final) - #2", exportStem("Mum & Dad's day_1.5 (final) - #2"))
        assertEquals("My film-2", exportStem("My film-2"))
    }

    @Test
    fun what_a_file_name_may_not_hold_goes() {
        assertEquals("ab c1224", exportStem(" a/b\\ \"c\":*?<>|12/24\n\u0000\u2028 "))
        assertEquals("etcpasswd", exportStem("../../etc/passwd".replace("..", "")))
        assertEquals("hidden", exportStem("..hidden.. "))
        // Half of an emoji is no letter.
        assertEquals("cut", exportStem("cut\uD83D"))
        for (name in listOf("", "   ", "...", "///", "\uDC00")) assertEquals("Cutlass", exportStem(name))
    }

    @Test
    fun a_long_name_is_cut_between_letters_to_fit_a_file() {
        for (letter in listOf("a", "é", "映", "नि", "ก่", "👨\u200D👩\u200D👧", "e\u0301")) {
            val stem = exportStem(letter.repeat(400))
            val bytes = stem.toByteArray().size
            assertTrue("$letter: $bytes bytes", bytes <= 200)
            assertTrue("$letter: cut short at $bytes bytes", bytes > 200 - letter.toByteArray().size)
            assertEquals("$letter was cut in two", letter.repeat(stem.length / letter.length), stem)
        }
        // One letter with more marks than a file name holds is no name.
        assertEquals("Cutlass", exportStem("a" + "\u0301".repeat(300)))
    }

    @Test
    fun a_very_long_name_takes_no_time() {
        val began = System.nanoTime()
        assertEquals(200, exportStem("a".repeat(1_000_000)).length)
        assertTrue((System.nanoTime() - began) / 1e9 < 5)
    }
}
