package com.scytheralpha.cutlass_android

import android.os.Process
import android.system.Os
import android.util.Log
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.nio.file.Files
import uniffi.cutlass_ffi_bindings.EditorInterface

/**
 * A picked item is written to the phone once.
 *
 * The system picker hands over a stream, which is written to a scratch
 * file in the cache folder. Rust's `import` then copied that file into the
 * project's Resources folder, so a video of N bytes cost 2N bytes written
 * and needed 2N free. The scratch file is the app's own and on the same
 * volume as the project, so it is moved into the project instead, which
 * writes nothing, and Rust imports it where it lies.
 */

/** Bytes moved per read and write when a picked item is written out: 128 calls a GiB each way, where the 8 KiB default made 131,072. */
internal const val POUR_BUFFER = 1 shl 20

/** Write all of `source` to `sink`, or its first `most` bytes, [POUR_BUFFER] bytes at a time. Returns the bytes written. */
internal fun pour(source: InputStream, sink: OutputStream, most: Long = Long.MAX_VALUE): Long {
    if (most == Long.MAX_VALUE) return source.copyTo(sink, POUR_BUFFER)
    val buffer = ByteArray(minOf(POUR_BUFFER.toLong(), most.coerceAtLeast(1)).toInt())
    var written = 0L
    while (written < most) {
        val read = source.read(buffer, 0, minOf(buffer.size.toLong(), most - written).toInt())
        if (read < 0) break
        sink.write(buffer, 0, read)
        written += read
    }
    return written
}

/**
 * Import `scratch`, a file made only for this import, by moving it into the
 * project. Returns the new material's id, as `import` does, under the same
 * name in Resources that `import` would have given it.
 *
 * Where it cannot be moved (Rust refuses the name as a place, or the place
 * was taken in between), it is imported by copy as before and `scratch` is
 * left for the caller to remove. A refused import leaves no file in the
 * project either way.
 */
internal fun EditorInterface.importMoved(scratch: File): String {
    val place = runCatching { File(libraryDestination(scratch.name)) }.getOrNull()
    if (place != null && moved(scratch, place)) return importInPlace(place.path, "")
    return import(scratch.path)
}

/**
 * Hand `scratch`, a file made only for this call, to `use` from inside the
 * project: Rust then uses the file where it lies. It would otherwise copy it
 * on the one thread every call to the editor waits for, and with a large
 * video the screen froze when the app was left in the middle of the copy, as
 * letting go of the preview waits too. A file that cannot be moved is handed
 * over where it is and copied. A file `use` refuses is removed again.
 */
internal fun <T> EditorInterface.movedIn(scratch: File, use: (String) -> T): T {
    val place = runCatching { File(libraryDestination(scratch.name)) }.getOrNull()
    if (place == null || !moved(scratch, place)) return use(scratch.path)
    return try {
        use(place.path)
    } catch (error: Throwable) {
        place.delete()
        throw error
    }
}

/**
 * Move `file` to `place`, which must be free. False, with `file` still there, when it could not be.
 *
 * `own` then gives the file the app's own group. Android counts an app's
 * storage by group: a file made in the cache folder gets the app's cache
 * group and keeps it when it is moved, so every imported video went on
 * showing as Cache in the phone's storage page for as long as its project
 * was kept. A copy never had this, as it makes a new file in the project.
 */
internal fun moved(file: File, place: File, own: (File) -> Unit = ::ownGroup): Boolean {
    try {
        // No REPLACE_EXISTING: a place taken in between is not written over.
        Files.move(file.toPath(), place.toPath())
    } catch (_: IOException) {
        return false
    } catch (_: SecurityException) {
        return false
    }
    own(place)
    return true
}

/**
 * Give `file` the group every file the app makes outside its cache folder
 * has: the app's own, the same number as its user. The file is the app's,
 * so Android allows it. Where it does not, the file stays where it was
 * moved to and is still counted as cache, which loses nothing.
 */
private fun ownGroup(file: File) {
    try {
        Os.chown(file.path, -1, Process.myUid())
    } catch (error: Exception) {
        // ErrnoException on a phone; off a phone (the JVM tests) Android's calls are stubs.
        runCatching { Log.w("cutlass-import", "${file.name} keeps the cache folder's group: $error") }
    }
}
