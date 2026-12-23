package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Test

class PickedNameTest {
    /** The endings Android has a type for, as far as these tests go. */
    private val known = setOf("png", "webp", "jpeg", "mov", "json")

    private fun named(name: String?, type: String? = "png") = pickedName(name, known::contains) { type }

    @Test
    fun a_name_with_an_extension_stays_as_it_is() {
        assertEquals("logo.webp", named("logo.webp"))
        assertEquals("a_b.png", named("a/b.png"))
        assertEquals("photo.jpeg", named("photo.jpeg", "jpg"))
        assertEquals("LOGO.PNG", named("LOGO.PNG"))
        assertEquals("logo v1.2.png", named("logo v1.2.png"))
    }

    @Test
    fun a_name_without_one_gets_the_extension_of_its_type() {
        assertEquals("logo.png", named("logo"))
        assertEquals("logo.png", named("logo."))
        assertEquals("picked.png", named(null))
        assertEquals("picked.png", named(""))
    }

    @Test
    fun a_dot_in_a_name_is_not_an_extension_unless_android_knows_it() {
        assertEquals("logo v1.2.png", named("logo v1.2"))
        assertEquals("Screenshot 2026.12.23.png", named("Screenshot 2026.12.23"))
        assertEquals("clip.insv.mov", named("clip.insv", "mov"))
    }

    @Test
    fun a_name_of_dots_or_of_an_extension_alone_gets_a_stem() {
        assertEquals("picked.png", named("."))
        assertEquals("picked.png", named(".."))
        assertEquals("picked.png", named(".png"))
        assertEquals("picked.2.png", named(".2"))
    }

    @Test
    fun an_unknown_type_leaves_the_name() {
        assertEquals("logo", named("logo", null))
        assertEquals("logo v1.2", named("logo v1.2", null))
        assertEquals("picked", named(null, null))
    }
}
