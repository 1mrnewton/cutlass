package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NoticeTimeTest {
    @Test
    fun a_notice_stays_as_long_as_it_takes_to_read() {
        assertEquals(2_500, noticeMillis(""))
        assertEquals(2_500, noticeMillis("Marked 4 beats"))
        assertTrue(noticeMillis("a".repeat(80)) > 5_000)
        assertEquals(10_000, noticeMillis("a".repeat(5_000)))
    }
}
