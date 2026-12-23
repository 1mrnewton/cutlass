package com.scytheralpha.cutlass_android

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.os.ParcelFileDescriptor
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The export's foreground service: it holds the app up while an export
 * runs, its notification's Stop reaches the export, the processor is kept
 * awake, and all of it goes away when the export ends.
 */
@RunWith(AndroidJUnit4::class)
class ExportServiceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Suppress("DEPRECATION")
    private fun foreground(): Boolean =
        context.getSystemService(ActivityManager::class.java)
            .getRunningServices(Int.MAX_VALUE)
            .any { it.service.className == ExportService::class.java.name && it.foreground }

    private fun waitFor(what: String, check: () -> Boolean) {
        val deadline = System.currentTimeMillis() + 10_000
        while (!check() && System.currentTimeMillis() < deadline) Thread.sleep(50)
        assertTrue(what, check())
    }

    @Test
    fun stop_in_the_notification_reaches_the_export_and_the_end_lets_go() {
        val stopped = CountDownLatch(1)
        ExportService.begin(context, "Test") { stopped.countDown() }
        waitFor("the service runs in the foreground") { foreground() }
        ExportService.progress(context, 0.5)

        context.startService(Intent(context, ExportService::class.java).setAction(ExportService.STOP))
        assertTrue("Stop reached the export", stopped.await(10, TimeUnit.SECONDS))

        ExportService.end(context)
        waitFor("the service is gone") { !foreground() }
        assertFalse(foreground())
    }

    /** Whether the system holds the processor awake for the export. */
    private fun awake(): Boolean {
        val power = InstrumentationRegistry.getInstrumentation().uiAutomation
            .executeShellCommand("dumpsys power")
        val dump = ParcelFileDescriptor.AutoCloseInputStream(power).bufferedReader().readText()
        // The lock's line in "Wake Locks", with this process: the dump also keeps a log of old ones.
        return dump.lineSequence().any {
            it.trim().startsWith("PARTIAL_WAKE_LOCK") && "'cutlass:export'" in it && "pid=${Process.myPid()}" in it
        }
    }

    @Test
    fun an_export_keeps_the_processor_awake_until_it_ends() {
        assertFalse("nothing is held before the export", awake())
        ExportService.begin(context, "Test") {}
        waitFor("the processor is held awake") { awake() }
        // Another export right after takes the place of the first; it is not held twice.
        ExportService.begin(context, "Test") {}
        ExportService.end(context)
        waitFor("the processor may sleep again") { !awake() }
        waitFor("the service is gone") { !foreground() }
        // An end with nothing running is no error.
        ExportService.end(context)

        // Refused by Android, nothing is held: there is no service to show it by.
        ExportService.begin(context, "Test", start = { _, _ -> throw IllegalStateException("not allowed") }) {}
        assertFalse("a refused export holds nothing", awake())
        ExportService.end(context)
    }

    @Test
    fun a_start_android_refuses_is_answered_not_thrown() {
        // What Android 12 and later do when the app is not in front.
        val held = ExportService.begin(
            context,
            "Test",
            start = { _, _ -> throw IllegalStateException("startForegroundService() not allowed") },
        ) {}
        assertFalse("the refusal is told", held)
        ExportService.progress(context, 0.5)
        ExportService.end(context)
        waitFor("no service is left") { !foreground() }
    }

    @Test
    fun an_export_that_ends_before_the_service_started_does_not_end_the_app() {
        // On the main thread, so the service's own start cannot run between
        // the two: the end arrives while the start is still on its way.
        InstrumentationRegistry.getInstrumentation().runOnMainSync {
            ExportService.begin(context, "Test") {}
            ExportService.end(context)
        }
        // Android posts "did not then call Service.startForeground()" to an
        // app whose service was stopped first, which ends this process and
        // the test with it.
        Thread.sleep(3_000)
        assertFalse("the service is gone", foreground())

        // And the next export holds the app as before.
        ExportService.begin(context, "Test") {}
        waitFor("the service runs in the foreground") { foreground() }
        ExportService.end(context)
        waitFor("the service is gone") { !foreground() }
    }
}
