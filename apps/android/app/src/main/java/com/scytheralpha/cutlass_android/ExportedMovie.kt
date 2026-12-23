package com.scytheralpha.cutlass_android

import android.Manifest
import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Where exported movies are in the app's cache folder. */
internal object ExportFolders {
    /** The movie being written, and until its sheet closes the finished one. */
    fun writing(cache: File): File = File(cache, "exports/new")

    /** Movies given to other apps, each in a folder made when it was. */
    fun shared(cache: File): File = File(cache, "exports/shared")
}

/** How saving to Movies went. */
internal sealed interface ExportSheetSave {
    /** In Movies, at a link other apps can be given. */
    data class Saved(val link: Uri) : ExportSheetSave

    data object Denied : ExportSheetSave

    data object Failed : ExportSheetSave
}

/**
 * Add the movie to Movies/Cutlass. When that fails `file` is there to be
 * shared, or gone if it could not be kept whole, as [putMovie] says. Android 10 and later take it through
 * MediaStore without asking; Android 9 asks for storage access first and
 * writes the folder itself.
 */
internal suspend fun saveExportToMovies(
    context: Context,
    file: File,
    askStorage: suspend () -> Boolean,
): ExportSheetSave {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        return withContext(Dispatchers.IO) { saveExportToMediaStore(context, file) }
    }
    val granted = ContextCompat.checkSelfPermission(
        context,
        Manifest.permission.WRITE_EXTERNAL_STORAGE,
    ) == PackageManager.PERMISSION_GRANTED || askStorage()
    if (!granted) return ExportSheetSave.Denied
    return withContext(Dispatchers.IO) { saveExportToMoviesFolder(context, file) }
}

/**
 * Put the movie into a pending MediaStore entry, on storage with `room`
 * bytes free, then publish it with `publish`.
 *
 * When it fails, `file` is whole for sharing, or gone. The entry is taken
 * away again unless it alone has the whole movie: a movie moved into it
 * and then not published is first put back into `file`.
 */
@RequiresApi(Build.VERSION_CODES.Q)
internal fun saveExportToMediaStore(
    context: Context,
    file: File,
    room: Long = Environment.getExternalStorageDirectory().usableSpace,
    publish: (Uri) -> Unit = { uri ->
        val published = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
        context.contentResolver.update(uri, published, null, null)
    },
): ExportSheetSave {
    val resolver = context.contentResolver
    val values = ContentValues().apply {
        put(MediaStore.Video.Media.DISPLAY_NAME, file.name)
        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
        put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Cutlass")
        put(MediaStore.Video.Media.IS_PENDING, 1)
    }
    val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
    val uri = try {
        resolver.insert(collection, values)
    } catch (error: Exception) {
        Log.e("cutlass", "movies refused the movie: ${error.message}")
        null
    } ?: return ExportSheetSave.Failed
    val size = file.length()
    // Whether the entry alone has the whole movie, so that it is not taken away.
    var onlyInMovies = false
    return try {
        val opened = resolver.openFileDescriptor(uri, "rw") ?: error("no file for $uri")
        opened.use {
            val sink = FileSink(it.fileDescriptor)
            val moved = putMovie(file, sink, room)
            try {
                publish(uri)
            } catch (error: Exception) {
                if (moved) onlyInMovies = takeMovieBack(file, sink, size) == TakenBack.IN_SINK
                throw error
            }
        }
        ExportSheetSave.Saved(uri)
    } catch (error: Exception) {
        Log.e("cutlass", "movies refused the movie: ${error.message}")
        if (!onlyInMovies) runCatching { resolver.delete(uri, null, null) }
        // A part of a movie does not play: nothing of it is left to share.
        if (file.length() != size) file.delete()
        ExportSheetSave.Failed
    }
}

/** Put the movie into the Movies/Cutlass folder under a free name and have it scanned. */
private fun saveExportToMoviesFolder(context: Context, file: File): ExportSheetSave = try {
    @Suppress("DEPRECATION")
    val movies = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES)
    val folder = File(movies, "Cutlass").apply { mkdirs() }
    var target = File(folder, file.name)
    var count = 2
    while (target.exists()) {
        target = File(folder, "${file.nameWithoutExtension} $count.${file.extension}")
        count += 1
    }
    try {
        RandomAccessFile(target, "rw").use { putMovie(file, FileSink(it.fd), folder.usableSpace) }
    } catch (error: IOException) {
        target.delete()
        throw error
    }
    MediaScannerConnection.scanFile(context, arrayOf(target.path), arrayOf("video/mp4"), null)
    ExportSheetSave.Saved(fileLink(context, target))
} catch (error: Exception) {
    Log.e("cutlass", "movies refused the movie: ${error.message}")
    ExportSheetSave.Failed
}

/**
 * The link to share a finished movie by. The app it goes to may read it long
 * after the sheet has closed, as a mail sent later or an upload in the
 * background does. A movie in Movies is shared from there. One that is not
 * is moved out of the way of the next export and kept for a day.
 */
internal fun linkToShare(context: Context, file: File, saved: ExportSheetSave): Uri =
    if (saved is ExportSheetSave.Saved) {
        saved.link
    } else {
        val kept = File(ExportFolders.shared(context.cacheDir), UUID.randomUUID().toString() + "/" + file.name)
        kept.parentFile?.mkdirs()
        if (!file.renameTo(kept)) error("The movie could not be shared")
        fileLink(context, kept)
    }

/** A link to a file in one of the folders `file_paths.xml` names. */
internal fun fileLink(context: Context, file: File): Uri =
    FileProvider.getUriForFile(context, context.packageName + ".files", file)

/** Offer the movie at `link` to other apps through the system share sheet. */
internal fun shareExportedMovie(context: Context, name: String, link: Uri) {
    val send = Intent(Intent.ACTION_SEND).apply {
        type = "video/mp4"
        putExtra(Intent.EXTRA_STREAM, link)
        clipData = ClipData.newRawUri(name, link)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(send, null))
}
