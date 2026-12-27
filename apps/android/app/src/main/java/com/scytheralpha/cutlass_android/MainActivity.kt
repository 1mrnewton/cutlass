package com.scytheralpha.cutlass_android

import android.app.ActivityManager
import android.app.Application
import android.content.Context
import android.os.Bundle
import android.util.Log
import android.graphics.Color as AndroidColor
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.releaseSelectModel
import uniffi.cutlass_ffi_bindings.releaseVoice
import uniffi.cutlass_ffi_bindings.setAiDevice
import uniffi.cutlass_ffi_bindings.start

/**
 * The two paths the app hands to Rust. Rust lays out everything under the
 * root: the projects, the cache, the downloads, the proxies, the logs.
 */
object Places {
    /** The one Cutlass folder, private to the app. */
    lateinit var root: String
        private set

    /**
     * The app's read-only resources, as a folder. An APK's assets are not
     * one, so this is an empty folder beside the root.
     */
    lateinit var bundle: String
        private set

    /** The app itself, for what the system hands out through a context, such as the phone's sound. */
    lateinit var app: Application
        private set

    /** Where the system keeps the faces text can be set in. */
    val fontFolders = listOf("/system/fonts")

    /**
     * The memory the system says this phone has, in bytes; 0 until it is
     * read. Rust decides with it what the phone can run.
     */
    var memory: ULong = 0uL
        private set

    fun set(context: Context) {
        app = context.applicationContext as Application
        val info = ActivityManager.MemoryInfo()
        context.getSystemService(ActivityManager::class.java)?.getMemoryInfo(info)
        memory = info.totalMem.coerceAtLeast(0L).toULong()
        val root = File(context.filesDir, "Cutlass").apply { mkdirs() }
        val bundle = File(context.noBackupFilesDir, "bundle").apply { mkdirs() }
        this.root = root.path
        this.bundle = bundle.path
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (isSecondWindow()) {
            // The window under this one comes back as it was left.
            finish()
            return
        }
        Places.set(this)
        Scratch.sweep(cacheDir)
        Bench.read(this, intent)
        PicksBench.read(this, intent)
        AIBench.read(this, intent)
        GapsBench.read(this, intent)
        try {
            start(Places.root)
            setAiDevice(aiDeviceName)
            GapsBenchB.read(this, intent)
            GapsBenchB.run()
            PreviewBench.run(intent)
        } catch (error: Exception) {
            Log.e("cutlass", error.message ?: "start failed")
        }
        // The app is always dark, so the bars draw light icons on it.
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
        )
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Palette.accent,
                    onPrimary = Palette.accentInk,
                    background = Palette.editor,
                    surface = Palette.panel,
                ),
            ) {
                AppScreen()
            }
        }
    }
}

/**
 * Whether Android put this window over another of the app's in the same
 * task. It does when the app is started by an intent unlike the one that
 * began the task: a store's Open button, then the app's icon. The window
 * underneath still has its project open, and the two would each save it
 * over the other's edits; this one leaves instead.
 *
 * The launch mode is left standard on purpose: singleTask also allows only
 * one window, but each tap on the icon would then close a photo or file
 * picker the app had open.
 */
private fun MainActivity.isSecondWindow(): Boolean {
    if (isTaskRoot) return false
    val tasks = runCatching { getSystemService(ActivityManager::class.java)?.appTasks }.getOrNull().orEmpty()
    return tasks.any { task ->
        val info = runCatching { task.taskInfo }.getOrNull() ?: return@any false
        info.persistentId == taskId && info.baseActivity?.className == MainActivity::class.java.name
    }
}

/**
 * The whole app: the project list, or one open project in the editor.
 * There is no stack to go back through; the editor's home button and the
 * system back gesture return here, and the list is read again.
 */
@Composable
fun AppScreen() = AppScreen { listProjects(Places.root) }

/** [AppScreen], finding a project it knows only the path of in what `read` lists. */
@Composable
internal fun AppScreen(read: () -> List<ProjectSummary>) {
    var openPath by rememberSaveable {
        mutableStateOf(PicksBench.openPath() ?: Bench.openPath() ?: AIBench.openPath() ?: GapsBench.openPath())
    }
    // The project as the list knew it when it was tapped. Reading it again
    // means reading every project, which kept the main thread from the fade
    // into the editor.
    var opened by remember { mutableStateOf<ProjectSummary?>(null) }
    // The two large models kept between uses; one being used is left. The
    // next use loads it again.
    val scope = rememberCoroutineScope()
    OnMemoryAsked {
        scope.launch(Dispatchers.IO) {
            releaseSelectModel()
            releaseVoice()
        }
    }
    AnimatedContent(
        targetState = openPath,
        transitionSpec = { fadeIn(tween(200)) togetherWith fadeOut(tween(200)) },
        label = "screen",
    ) { path ->
        if (path == null) {
            ProjectsScreen(
                onOpen = { summary: ProjectSummary ->
                    opened = summary
                    openPath = summary.path
                },
            )
            return@AnimatedContent
        }
        var project by remember { mutableStateOf(opened?.takeIf { it.path == path }) }
        BackHandler { openPath = null }
        val found = project
        if (found != null) {
            EditorScreen(project = found, home = { openPath = null })
        } else {
            // Android ended the app in the background and only the path was
            // kept: the projects are read off the main thread.
            Box(Modifier.fillMaxSize().background(Palette.editor))
            LaunchedEffect(Unit) {
                project = withContext(Dispatchers.IO) { read() }.firstOrNull { it.path == path }
                if (project == null) openPath = null
            }
        }
    }
}
