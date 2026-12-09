package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Test

class StickerSetsTest {
    @Test
    fun a_set_size_reads_in_kilobytes_then_megabytes() {
        assertEquals("1 KB", stickerSetSize(1))
        assertEquals("999 KB", stickerSetSize(998_100))
        assertEquals("1.0 MB", stickerSetSize(1_000_000))
        assertEquals("2.9 MB", stickerSetSize(2_901_000))
    }

    @Test
    fun a_set_names_its_size_only_while_there_is_something_to_download() {
        assertEquals(
            "56 stickers · 972 KB · CC-BY-4.0 by Google",
            stickerSetMeta(56, 971_500, installed = false, update = false, license = "CC-BY-4.0", author = "Google"),
        )
        assertEquals(
            "56 stickers · CC-BY-4.0 by Google",
            stickerSetMeta(56, 971_500, installed = true, update = false, license = "CC-BY-4.0", author = "Google"),
        )
        assertEquals(
            "56 stickers · 972 KB · CC-BY-4.0",
            stickerSetMeta(56, 971_500, installed = true, update = true, license = "CC-BY-4.0", author = ""),
        )
        // A set the list no longer names is known only by its id.
        assertEquals("", stickerSetMeta(0, 0, installed = true, update = false, license = "", author = ""))
    }
}
