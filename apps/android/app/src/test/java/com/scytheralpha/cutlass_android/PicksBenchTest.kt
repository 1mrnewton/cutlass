package com.scytheralpha.cutlass_android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * The picks harness takes its steps from an intent any app can send to the
 * launcher activity, so only a build with the bench mode on may hear them.
 */
class PicksBenchTest {
    @Test
    fun a_build_without_the_bench_mode_takes_no_steps_from_an_intent() {
        assertNull(PicksBench.asked("download,pull,auto", allowed = false))
        assertNull(PicksBench.asked(null, allowed = false))
    }

    @Test
    fun a_bench_build_reads_the_steps_named() {
        assertEquals(listOf("cpu", "download", "off"), PicksBench.asked(" cpu, download,,off ", allowed = true))
        assertNull(PicksBench.asked(null, allowed = true))
    }
}
