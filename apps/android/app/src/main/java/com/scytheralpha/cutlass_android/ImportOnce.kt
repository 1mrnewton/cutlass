package com.scytheralpha.cutlass_android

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

/** Write all of `source` to `sink`, [POUR_BUFFER] bytes at a time. Returns the bytes written. */
internal fun pour(source: InputStream, sink: OutputStream): Long = source.copyTo(sink, POUR_BUFFER)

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

/** Move `file` to `place`, which must be free. False, with `file` still there, when it could not be. */
private fun moved(file: File, place: File): Boolean = try {
    // No REPLACE_EXISTING: a place taken in between is not written over.
    Files.move(file.toPath(), place.toPath())
    true
} catch (_: IOException) {
    false
} catch (_: SecurityException) {
    false
}
