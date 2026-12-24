package com.scytheralpha.cutlass_android

import java.io.File
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/**
 * The working files the app keeps in its cache folder: picked files on their
 * way into a project, and the movie being exported. Whoever makes one removes
 * it, but an app that is ended meanwhile cannot, and Android clears a cache
 * only when the phone is nearly full.
 */
internal object Scratch {
    private val swept = AtomicBoolean(false)

    /**
     * Remove what the app's last run left in `cache`, once a run and before
     * this run makes any of its own. They are found before this returns and
     * deleted on a thread of their own, as they can be gigabytes.
     */
    fun sweep(cache: File) {
        if (swept.getAndSet(true)) return
        val left = left(cache)
        if (left.isNotEmpty()) thread(name = "cutlass-sweep") { left.forEach { it.deleteRecursively() } }
    }

    /** How long an app given a movie has to read it. */
    private const val SHARED_MS = 24 * 60 * 60 * 1_000L

    /** What an earlier run left in `cache`. A movie shared less than a day before `now` is not left over. */
    fun left(cache: File, now: Long = System.currentTimeMillis()): List<File> {
        val shared = ExportFolders.shared(cache)
        val picks = cache.listFiles().orEmpty().filter { it.name == "cover-pick" || isPick(it.name) }
        val movies = shared.parentFile?.listFiles().orEmpty().filter { it != shared }
        return picks + movies + shared.listFiles().orEmpty().filter { now - it.lastModified() > SHARED_MS }
    }

    /** Whether `name` is a folder one picked file is copied into. */
    private fun isPick(name: String): Boolean = runCatching { UUID.fromString(name).toString() == name }.getOrDefault(false)
}
