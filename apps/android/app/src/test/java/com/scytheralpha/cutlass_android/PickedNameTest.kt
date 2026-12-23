package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Test

class PickedNameTest {
    @Test
    fun a_name_with_an_extension_stays_as_it_is() {
        assertEquals("logo.webp", pickedName("logo.webp") { "png" })
        assertEquals("a_b.png", pickedName("a/b.png") { "png" })
    }

    @Test
    fun a_name_without_one_gets_the_extension_of_its_type() {
        assertEquals("logo.png", pickedName("logo") { "png" })
        assertEquals("logo.png", pickedName("logo.") { "png" })
        assertEquals("picked.png", pickedName(null) { "png" })
        assertEquals("picked.png", pickedName("") { "png" })
    }

    @Test
    fun an_unknown_type_leaves_the_name() {
        assertEquals("logo", pickedName("logo") { null })
        assertEquals("picked", pickedName(null) { null })
    }
}
