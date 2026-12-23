package com.scytheralpha.cutlass_android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat

/**
 * Keeps the app in the foreground while a movie exports, so leaving the
 * app does not let Android stop it, holds the processor awake, so a phone
 * whose screen has gone dark does not sleep in the middle of the movie, and
 * shows its progress with a Stop button in a notification.
 *
 * The export itself runs where the sheet started it. This service only
 * holds the process up and draws the notification; the sheet tells it the
 * progress and stops it when the export ends, however it ends.
 */
class ExportService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP) {
            onStop?.invoke()
            return START_NOT_STICKY
        }
        channel(this)
        try {
            hold()
        } catch (refused: RuntimeException) {
            // ForegroundServiceStartNotAllowedException: Android's time for
            // the service was used up and the app is not in front.
            Log.w(TAG, "the export runs without its foreground service: $refused")
            running = false
            letSleep()
        }
        asked = false
        // The export ended before this start arrived. Android ends an app
        // whose service is stopped between the ask and the call above, so
        // the stop waited for it.
        if (!running) {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
        return START_NOT_STICKY
    }

    /** Become a foreground service, of the type this Android has for the work. */
    private fun hold() {
        if (Build.VERSION.SDK_INT >= 35) {
            // Straight to the system: ServiceCompat keeps only the types it
            // knows, and as of core 1.19.0 media processing is not one. It
            // passes "none" instead, which Android 15 answers by ending the app.
            startForeground(
                NOTIFICATION,
                notification(this, share),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING,
            )
        } else {
            val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            } else {
                0
            }
            ServiceCompat.startForeground(this, NOTIFICATION, notification(this, share), type)
        }
    }

    /**
     * Android 15 and later give media processing six hours in a day out of
     * sight, then ask the service to go and end the app if it has not in a
     * few seconds. The export is not stopped: it goes on as one without a
     * service does, while the app is in front or Android lets it run, and a
     * notification asks for the app to be opened.
     */
    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "the time for exporting out of sight is used up")
        val exporting = running
        running = false
        letSleep()
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
        if (exporting) show(this, WAITING, waiting(this))
    }

    override fun onDestroy() {
        // Not while the next export's service is on its way in: an end and
        // a begin close together bring this call after the begin, and the
        // new service would take the export for over and stop itself.
        if (!asked) running = false
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "export"
        private const val NOTIFICATION = 1
        private const val WAITING = 2
        internal const val STOP = "com.scytheralpha.cutlass_android.STOP_EXPORT"

        private const val TAG = "cutlass-export"

        @Volatile private var running = false

        /** The service was asked for and its start has not arrived yet. */
        @Volatile private var asked = false
        @Volatile private var share = 0.0
        @Volatile private var title = ""
        @Volatile private var onStop: (() -> Unit)? = null

        /**
         * The longest one export keeps the phone awake: as long as Android 15
         * lets a media processing service run. An export that never ended
         * would otherwise hold it until the app is closed.
         */
        private const val AWAKE_MS = 6 * 60 * 60 * 1_000L

        /** Held from [begin] to [end]; both are called on the main thread. */
        private var awake: PowerManager.WakeLock? = null

        /**
         * Start holding the app up for an export of `name`. `stop` ends it
         * early. Call it while the app is in front, at the tap that starts
         * the export: Android 12 and later refuse the service to an app
         * that is not.
         *
         * False when Android refused: the export then runs without the
         * service and its notification, as it would before the refusal was
         * an error to the app. `start` is the system's call; a test passes
         * one that refuses.
         */
        fun begin(
            context: Context,
            name: String,
            start: (Context, Intent) -> Unit = ContextCompat::startForegroundService,
            stop: () -> Unit,
        ): Boolean {
            title = name
            share = 0.0
            onStop = stop
            running = true
            asked = true
            return try {
                start(context, Intent(context, ExportService::class.java))
                stayAwake(context)
                true
            } catch (refused: RuntimeException) {
                // ForegroundServiceStartNotAllowedException (the app is not
                // in front) or a SecurityException: neither may end the app.
                Log.w(TAG, "the export runs without its foreground service: $refused")
                asked = false
                running = false
                onStop = null
                false
            }
        }

        /**
         * Keep the processor running with the screen off. The service alone
         * does not: on battery the phone slept, and the export stood still
         * until it was woken.
         */
        private fun stayAwake(context: Context) {
            letSleep()
            awake = context.getSystemService(PowerManager::class.java)
                ?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "cutlass:export")
                ?.apply {
                    // One release lets go, and one that comes after the time is up is no error.
                    setReferenceCounted(false)
                    acquire(AWAKE_MS)
                }
        }

        private fun letSleep() {
            awake?.release()
            awake = null
        }

        /** Show `fraction` of the movie written. */
        fun progress(context: Context, fraction: Double) {
            share = fraction
            if (!running) return
            show(context, NOTIFICATION, notification(context, fraction))
        }

        private fun show(context: Context, id: Int, notification: Notification) {
            val manager = NotificationManagerCompat.from(context)
            if (manager.areNotificationsEnabled()) {
                runCatching { manager.notify(id, notification) }
            }
        }

        /** The export ended, written, stopped or failed: let the app go. */
        fun end(context: Context) {
            onStop = null
            running = false
            letSleep()
            NotificationManagerCompat.from(context).cancel(WAITING)
            // A service still on its way in stops itself once it has started.
            if (!asked) context.stopService(Intent(context, ExportService::class.java))
        }

        private fun channel(context: Context) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
            val manager = context.getSystemService(NotificationManager::class.java) ?: return
            manager.createNotificationChannel(
                NotificationChannel(CHANNEL, "Export", NotificationManager.IMPORTANCE_LOW).apply {
                    description = "Progress while a movie exports"
                },
            )
        }

        private fun openApp(context: Context) = PendingIntent.getActivity(
            context,
            0,
            Intent(context, MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT),
            PendingIntent.FLAG_IMMUTABLE,
        )

        /** Shown in place of the progress once Android's time for it is used up. */
        private fun waiting(context: Context) =
            NotificationCompat.Builder(context, CHANNEL)
                .setSmallIcon(R.drawable.icon_export)
                .setContentTitle("Exporting ${title.ifEmpty { "movie" }}")
                .setContentText("Open Cutlass to finish the export")
                .setAutoCancel(true)
                .setContentIntent(openApp(context))
                .build()

        private fun notification(context: Context, fraction: Double) =
            NotificationCompat.Builder(context, CHANNEL)
                .setSmallIcon(R.drawable.icon_export)
                .setContentTitle("Exporting ${title.ifEmpty { "movie" }}")
                .setContentText("${(fraction * 100).toInt()}%")
                .setProgress(100, (fraction * 100).toInt(), false)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setSilent(true)
                .setContentIntent(openApp(context))
                .addAction(
                    0,
                    "Stop",
                    PendingIntent.getService(
                        context,
                        1,
                        Intent(context, ExportService::class.java).setAction(STOP),
                        PendingIntent.FLAG_IMMUTABLE,
                    ),
                )
                .build()
    }
}
