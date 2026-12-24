package com.scytheralpha.cutlass_android

import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class SaveGateTest {
    @Test
    fun a_job_saves_while_its_screen_is_there() {
        val gate = SaveGate()
        assertFalse(gate.isShut)
        assertEquals(3, gate.save { 3 })
    }

    @Test
    fun a_job_that_ends_after_its_screen_left_writes_nothing() {
        val gate = SaveGate()
        gate.shut()
        assertTrue(gate.isShut)
        var wrote = false
        assertThrows(SaveGate.Left::class.java) { gate.save { wrote = true } }
        assertFalse("the old project was written over the new one", wrote)
    }

    @Test
    fun a_save_being_written_ends_before_the_screen_has_left() {
        val gate = SaveGate()
        val order = CopyOnWriteArrayList<String>()
        val writing = CountDownLatch(1)
        val release = CountDownLatch(1)
        val job = Thread {
            gate.save {
                writing.countDown()
                release.await()
                order += "saved"
            }
        }
        job.start()
        assertTrue(writing.await(5, TimeUnit.SECONDS))
        val leaving = Thread {
            gate.shut()
            order += "left"
        }
        leaving.start()
        Thread.sleep(50)
        assertEquals(emptyList<String>(), order.toList())
        release.countDown()
        job.join(5_000)
        leaving.join(5_000)
        assertEquals(listOf("saved", "left"), order.toList())
    }

    @Test
    fun a_save_that_fails_leaves_the_gate_as_it_was() {
        val gate = SaveGate()
        assertThrows(IllegalArgumentException::class.java) { gate.save { throw IllegalArgumentException("disk full") } }
        assertEquals(1, gate.save { 1 })
    }
}
