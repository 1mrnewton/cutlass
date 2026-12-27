package com.scytheralpha.cutlass_android

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ListJobsTest {
    /** Stands in for the main thread: one thread that asks for the jobs. */
    private val asking = Executors.newSingleThreadExecutor()
    private val worker = Executors.newSingleThreadExecutor()
    private val jobs = ListJobs(worker.asCoroutineDispatcher())

    /** The asking thread itself, reached only when it is free. */
    private fun askingThread(): Thread =
        asking.submit<Thread> { Thread.currentThread() }.get(5, TimeUnit.SECONDS)

    @Test
    fun a_slow_job_leaves_the_asking_thread_free_and_refuses_a_second() {
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        var ranOn: Thread? = null
        val scope = CoroutineScope(asking.asCoroutineDispatcher())
        val first = scope.async {
            jobs.run("Duplicating") {
                ranOn = Thread.currentThread()
                started.countDown()
                release.await()
                7
            }
        }
        assertTrue(started.await(5, TimeUnit.SECONDS))
        // The copy is still going, and the asking thread answers at once.
        assertNotSame(askingThread(), ranOn)
        assertEquals("Duplicating", jobs.doing)
        // A second tap starts nothing while the first copy runs.
        var second = false
        assertNull(runBlocking { jobs.run("Duplicating") { second = true } })
        assertTrue(!second)

        release.countDown()
        assertEquals(7, runBlocking { first.await() }?.getOrThrow())
        assertNull(jobs.doing)
        // The line is free again.
        assertEquals(9, runBlocking { jobs.run("Renaming") { 9 } }?.getOrThrow())
    }

    @Test
    fun a_refused_job_hands_back_its_error_and_frees_the_line() {
        val failed = runBlocking { jobs.run("Renaming") { error("the name is taken") } }
        assertEquals("the name is taken", failed?.exceptionOrNull()?.message)
        assertNull(jobs.doing)
        assertEquals(1, runBlocking { jobs.run("Renaming") { 1 } }?.getOrThrow())
    }

    @Test
    fun a_job_finishes_after_the_screen_that_asked_has_gone() {
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        val finished = CountDownLatch(1)
        val scope = CoroutineScope(asking.asCoroutineDispatcher())
        scope.async {
            jobs.run("Duplicating") {
                started.countDown()
                release.await()
                finished.countDown()
            }
        }
        assertTrue(started.await(5, TimeUnit.SECONDS))
        scope.cancel()
        // The screen has gone; the copy is still the one job running.
        assertEquals("Duplicating", jobs.doing)
        assertNull(runBlocking { jobs.run("Renaming") { 1 } })
        release.countDown()
        assertTrue(finished.await(5, TimeUnit.SECONDS))
        // The line frees once the copy has ended.
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (jobs.doing != null && System.nanoTime() < deadline) Thread.sleep(5)
        assertNull(jobs.doing)
    }
}
