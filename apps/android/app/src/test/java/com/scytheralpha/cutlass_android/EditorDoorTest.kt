package com.scytheralpha.cutlass_android

import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class EditorDoorTest {
    @Test
    fun a_project_opens_only_after_the_one_left_before_it_has_closed() {
        val door = EditorDoor()
        val order = CopyOnWriteArrayList<String>()
        val closing = CountDownLatch(1)
        val release = CountDownLatch(1)
        door.leave {
            closing.countDown()
            release.await()
            order += "closed"
        }
        assertTrue(closing.await(5, TimeUnit.SECONDS))
        // Asked to open while the last project is still closing.
        val opened = Thread { runBlocking { withContext(door.opens) { order += "opened" } } }
        opened.start()
        Thread.sleep(50)
        assertEquals(emptyList<String>(), order.toList())
        release.countDown()
        opened.join(5_000)
        assertEquals(listOf("closed", "opened"), order.toList())
    }

    @Test
    fun a_close_that_fails_does_not_stop_the_door() {
        val door = EditorDoor()
        door.leave { error("the editor would not close") }
        assertEquals(7, runBlocking { withContext(door.opens) { 7 } })
    }

    @Test
    fun what_was_kept_is_handed_to_the_screen_that_leaves() {
        val held = Held<String>()
        assertTrue(held.keep("editor"))
        assertFalse(held.hasLeft)
        assertSame("editor", held.leave())
        assertTrue(held.hasLeft)
        // Handed over once only.
        assertNull(held.leave())
    }

    @Test
    fun a_project_that_opens_after_its_screen_left_is_not_kept() {
        val held = Held<String>()
        assertNull(held.leave())
        // The opener hears it must close the project itself.
        assertFalse(held.keep("editor"))
        assertNull(held.leave())
    }

    @Test
    fun a_project_one_editor_has_open_is_refused_to_a_second_until_the_first_closes() {
        val projects = EditorDoor().projects
        assertTrue(projects.take("/root/a"))
        assertFalse(projects.take("/root/a"))
        // Another project is not held back by it.
        assertTrue(projects.take("/root/b"))
        projects.leave("/root/a")
        assertTrue(projects.take("/root/a"))
        assertFalse(projects.take("/root/b"))
    }
}
