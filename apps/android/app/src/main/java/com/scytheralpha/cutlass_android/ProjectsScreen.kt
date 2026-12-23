package com.scytheralpha.cutlass_android

import android.graphics.BitmapFactory
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.TemplateSummary
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.deleteTemplate
import uniffi.cutlass_ffi_bindings.duplicateProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.listTemplates
import uniffi.cutlass_ffi_bindings.projectCard
import uniffi.cutlass_ffi_bindings.renameProject
import uniffi.cutlass_ffi_bindings.saveAsTemplate
import uniffi.cutlass_ffi_bindings.useTemplate

/** A project card's picture before it is drawn. */
private val lane = Color(0xFF242424)

/** The quiet glyph in a card whose picture is not drawn yet. */
private val faint = Color(0xFF737373)

/**
 * The launch screen: a new-project button, the saved templates, and the
 * saved projects, newest first, as on the desktop. A tap opens the project;
 * a long press or the more button offers rename, duplicate, save as
 * template and delete.
 */
@Composable
fun ProjectsScreen(onOpen: (ProjectSummary) -> Unit) {
    var projects by remember { mutableStateOf(emptyList<ProjectSummary>()) }
    var templates by remember { mutableStateOf(emptyList<TemplateSummary>()) }
    var failure by remember { mutableStateOf<String?>(null) }
    // The project being renamed, and the name typed so far.
    var renaming by remember { mutableStateOf<ProjectSummary?>(null) }
    var newName by remember { mutableStateOf("") }
    // The project waiting for its delete to be confirmed.
    var deleting by remember { mutableStateOf<ProjectSummary?>(null) }
    var showsAbout by remember { mutableStateOf(false) }
    // The project being saved as a template, and the name typed so far.
    var templating by remember { mutableStateOf<ProjectSummary?>(null) }
    var templateName by remember { mutableStateOf("") }
    // The template waiting for its delete to be confirmed.
    var deletingTemplate by remember { mutableStateOf<TemplateSummary?>(null) }

    // The slow work runs here, off the main thread and one job at a time:
    // a duplicate or a template copies the project's media, and the main
    // thread waiting for gigabytes of it is a frozen, "not responding" app.
    val jobs = ListJobs.shared
    val scope = rememberCoroutineScope()

    /** Read the lists again, off the main thread. */
    suspend fun reload() {
        val (readProjects, readTemplates) = withContext(Dispatchers.IO) {
            listProjects(Places.root) to listTemplates(Places.root)
        }
        projects = readProjects
        templates = readTemplates
    }

    /**
     * Run a project change in Rust, showing its refusal, then read the list
     * again. Read here and not left to the effect below: a quick job (a
     * delete, a rename) ends before the next frame, so no frame sees it
     * running and the effect, which hears only a change between frames,
     * never starts again.
     */
    fun change(label: String, body: () -> Unit) {
        scope.launch {
            val result = jobs.run(label, body) ?: return@launch
            failure = result.exceptionOrNull()?.let { it.message ?: it.toString() }
            reload()
        }
    }

    /** Make a project in Rust, then open it. */
    fun openMade(label: String, make: () -> String) {
        scope.launch {
            val result = jobs.run(label, make) ?: return@launch
            failure = result.exceptionOrNull()?.let { it.message ?: it.toString() }
            val path = result.getOrNull() ?: return@launch
            reload()
            projects.firstOrNull { it.path == path }?.let(onOpen)
        }
    }

    // At the start, and when a job a screen before this one started and
    // left running ends. This screen's own jobs read the list themselves.
    val doing = jobs.doing
    LaunchedEffect(doing) { if (doing == null) reload() }

    val actions = ProjectActions(
        rename = {
            newName = it.name
            renaming = it
        },
        duplicate = { project -> change("Duplicating") { duplicateProject(Places.root, project.path) } },
        saveTemplate = {
            templateName = it.name
            templating = it
        },
        delete = { deleting = it },
    )

    Column(
        Modifier
            .fillMaxSize()
            .background(Palette.panel)
            .windowInsetsPadding(WindowInsets.safeDrawing),
    ) {
        TitleBar(
            title = "Projects",
            trailing = {
                Box(
                    Modifier
                        .size(44.dp)
                        .clickable { showsAbout = true }
                        .semantics { contentDescription = "About" },
                    contentAlignment = Alignment.Center,
                ) { HugeIcon("settings", size = 20.dp, tint = Palette.text) }
            },
        )
        LazyVerticalGrid(
            columns = GridCells.Adaptive(160.dp),
            modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(16.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item(span = { GridItemSpan(maxLineSpan) }) {
                Column(
                    Modifier.padding(bottom = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(20.dp),
                ) {
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(Palette.button)
                            .clickable { openMade("Making the project") { createProject(Places.root) } },
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            "New project",
                            color = Palette.buttonInk,
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 17.sp,
                        )
                    }
                    failure?.let { Text(it, color = Color.Red, fontSize = 13.sp) }
                    if (templates.isNotEmpty()) {
                        SectionTitle("Templates")
                        LazyRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            items(templates, key = { it.path }) { template ->
                                TemplateCard(
                                    template,
                                    use = { openMade("Making the project") { useTemplate(Places.root, template.path) } },
                                    delete = { deletingTemplate = template },
                                )
                            }
                        }
                        SectionTitle("Projects")
                    }
                    if (projects.isEmpty()) {
                        Text("No projects yet.", color = Palette.muted, fontSize = 15.sp)
                    }
                }
            }
            items(projects, key = { it.path }) { project ->
                ProjectCard(project, open = { onOpen(project) }, actions = actions)
            }
        }
    }

    renaming?.let { project ->
        NameDialog(
            title = "Rename project",
            message = null,
            name = newName,
            setName = { newName = it },
            confirm = "Rename",
            done = { confirmed ->
                renaming = null
                if (confirmed) {
                    val name = newName
                    change("Renaming") { renameProject(Places.root, project.path, name) }
                }
            },
        )
    }
    templating?.let { project ->
        NameDialog(
            title = "Save as template",
            message = "Clips marked Replaceable become the places to fill.",
            name = templateName,
            setName = { templateName = it },
            confirm = "Save",
            done = { confirmed ->
                templating = null
                if (confirmed) {
                    val name = templateName
                    change("Saving the template") { saveAsTemplate(Places.root, project.path, name, "Mine") }
                }
            },
        )
    }
    deleting?.let { project ->
        DeleteDialog(
            title = "Delete ${project.name}?",
            message = "The project and its imported media are removed from this phone.",
            done = { confirmed ->
                deleting = null
                if (confirmed) change("Deleting") { deleteProject(Places.root, project.path) }
            },
        )
    }
    deletingTemplate?.let { template ->
        DeleteDialog(
            title = "Delete ${template.name}?",
            message = "Projects made from it keep their clips.",
            done = { confirmed ->
                deletingTemplate = null
                if (confirmed) change("Deleting") { deleteTemplate(Places.root, template.path) }
            },
        )
    }
    if (showsAbout) {
        AboutSheet(onDismiss = { showsAbout = false })
    }
    LostSaveDialog()
    doing?.let { Working(it) }
}

/**
 * Covers the list while a job runs: says what is being done, and takes
 * every touch, so nothing else starts until it ends.
 */
@Composable
private fun Working(label: String) {
    Box(
        Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.6f))
            .pointerInput(Unit) {
                awaitPointerEventScope {
                    while (true) awaitPointerEvent().changes.forEach { it.consume() }
                }
            }
            .semantics(mergeDescendants = true) { liveRegion = LiveRegionMode.Polite },
        contentAlignment = Alignment.Center,
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            CircularProgressIndicator(color = Palette.text, strokeWidth = 3.dp, modifier = Modifier.size(32.dp))
            Text("$label…", color = Palette.text, fontSize = 15.sp)
        }
    }
}

/** What a project's menu can do with it. */
private class ProjectActions(
    val rename: (ProjectSummary) -> Unit,
    val duplicate: (ProjectSummary) -> Unit,
    val saveTemplate: (ProjectSummary) -> Unit,
    val delete: (ProjectSummary) -> Unit,
)

@Composable
private fun SectionTitle(title: String) {
    Text(title, color = Palette.text, fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
}

/** One line of a project's or template's menu: its icon, then its name. */
@Composable
private fun MenuLine(label: String, icon: String, destructive: Boolean = false, onClick: () -> Unit) {
    val color = if (destructive) Color(0xFFFF453A) else Palette.text
    DropdownMenuItem(
        text = { Text(label, color = color) },
        leadingIcon = { HugeIcon(icon, size = 20.dp, tint = color) },
        onClick = onClick,
    )
}

/** A project's actions, in the order the menu lists them. */
@Composable
private fun ProjectMenu(
    project: ProjectSummary,
    expanded: Boolean,
    close: () -> Unit,
    actions: ProjectActions,
) {
    DropdownMenu(expanded = expanded, onDismissRequest = close, containerColor = Palette.bar) {
        MenuLine("Rename", "rename") { close(); actions.rename(project) }
        MenuLine("Duplicate", "duplicate") { close(); actions.duplicate(project) }
        MenuLine("Save as template", "templates") { close(); actions.saveTemplate(project) }
        MenuLine("Delete", "delete", destructive = true) { close(); actions.delete(project) }
    }
}

/** Ask for a name, prefilled. `done` hears whether it was confirmed. */
@Composable
private fun NameDialog(
    title: String,
    message: String?,
    name: String,
    setName: (String) -> Unit,
    confirm: String,
    done: (Boolean) -> Unit,
) {
    AlertDialog(
        onDismissRequest = { done(false) },
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text(title) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                message?.let { Text(it) }
                // The cursor starts after the name, ready to change it.
                var field by remember { mutableStateOf(TextFieldValue(name, TextRange(name.length))) }
                OutlinedTextField(
                    value = field,
                    onValueChange = {
                        field = it
                        setName(it.text)
                    },
                    singleLine = true,
                    placeholder = { Text("Name") },
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = Palette.text,
                        unfocusedTextColor = Palette.text,
                        focusedBorderColor = Palette.accent,
                        cursorColor = Palette.accent,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        },
        confirmButton = {
            TextButton(onClick = { done(true) }) { Text(confirm, color = Palette.accent) }
        },
        dismissButton = {
            TextButton(onClick = { done(false) }) { Text("Cancel", color = Palette.text) }
        },
    )
}

/** Confirm a delete. `done` hears whether it was confirmed. */
@Composable
private fun DeleteDialog(title: String, message: String, done: (Boolean) -> Unit) {
    AlertDialog(
        onDismissRequest = { done(false) },
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text(title) },
        text = { Text(message) },
        confirmButton = {
            TextButton(onClick = { done(true) }) { Text("Delete", color = Color(0xFFFF453A)) }
        },
        dismissButton = {
            TextButton(onClick = { done(false) }) { Text("Cancel", color = Palette.text) }
        },
    )
}

/** A slim bar with a centered title, and optional buttons on each side. */
@Composable
fun TitleBar(
    title: String,
    background: Color = Palette.bar,
    leading: @Composable RowScope.() -> Unit = {},
    trailing: @Composable RowScope.() -> Unit = {},
) {
    Layout(
        content = {
            Text(
                title,
                color = Palette.text,
                fontWeight = FontWeight.SemiBold,
                fontSize = 17.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Row(Modifier.padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically, content = leading)
            Row(Modifier.padding(horizontal = 6.dp), verticalAlignment = Alignment.CenterVertically, content = trailing)
        },
        modifier = Modifier
            .fillMaxWidth()
            .background(background)
            .heightIn(min = 48.dp),
    ) { (name, before, after), constraints ->
        val loose = constraints.copy(minWidth = 0, minHeight = 0)
        val start = before.measure(loose)
        val end = after.measure(loose)
        val width = constraints.maxWidth
        // The title is in the middle, and only between the buttons: large
        // text makes them wider than the 80 dp usually kept for them.
        val room = (width - maxOf(160.dp.roundToPx(), start.width + end.width)).coerceAtLeast(0)
        val middle = name.measure(loose.copy(maxWidth = room))
        val height = maxOf(constraints.minHeight, start.height, end.height, middle.height)
        layout(width, height) {
            val last = maxOf(start.width, width - end.width - middle.width)
            middle.placeRelative(((width - middle.width) / 2).coerceIn(start.width, last), (height - middle.height) / 2)
            start.placeRelative(0, (height - start.height) / 2)
            end.placeRelative(width - end.width, (height - end.height) / 2)
        }
    }
}

/** The desktop card's picture shape, 220 by 124. */
private const val PICTURE_SHAPE = 220f / 124f

/** The height of the name and date under the picture. */
private val footHeight = 60.dp

/**
 * One saved project: its first frame over its name, then its length and
 * the day it changed, as on the desktop. Until the picture is drawn a
 * quiet field shows there instead. The more button sits beside the name
 * and date, off the picture.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun ProjectCard(project: ProjectSummary, open: () -> Unit, actions: ProjectActions) {
    var menu by remember { mutableStateOf(false) }
    val shape = RoundedCornerShape(12.dp)
    // Asked again after each save, which may have drawn a new picture.
    val picture by produceState<ImageBitmap?>(null, project.path, project.modifiedMs) {
        value = ProjectPictures.picture(project.path)
    }
    Box {
        Column(
            Modifier
                .fillMaxWidth()
                .clip(shape)
                .background(Palette.bar)
                .combinedClickable(onClick = open, onLongClick = { menu = true }),
        ) {
            Box(
                Modifier
                    .fillMaxWidth()
                    .aspectRatio(PICTURE_SHAPE)
                    .background(lane),
                contentAlignment = Alignment.Center,
            ) {
                val shown = picture
                if (shown != null) {
                    Image(
                        shown,
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                } else {
                    HugeIcon("media", tint = faint)
                }
            }
            Column(
                Modifier
                    .fillMaxWidth()
                    .heightIn(min = footHeight)
                    // Room for the card's more button.
                    .padding(start = 14.dp, end = 38.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterVertically),
            ) {
                Text(
                    project.name,
                    color = Palette.text,
                    fontWeight = FontWeight.Medium,
                    fontSize = 15.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                val day = dayFormat().format(Date(project.modifiedMs))
                val meta = if (project.durationUs > 0) "${length(project.durationUs)}  $day" else day
                Text(meta, color = Palette.muted, fontSize = 12.sp, maxLines = 1)
            }
        }
        Box(
            Modifier
                .align(Alignment.BottomEnd)
                .size(width = 40.dp, height = footHeight)
                .clickable { menu = true }
                .semantics { contentDescription = "More for ${project.name}" },
            contentAlignment = Alignment.Center,
        ) {
            HugeIcon("more", size = 18.dp, tint = Palette.muted)
            ProjectMenu(project, menu, { menu = false }, actions)
        }
    }
}

/**
 * The pictures on the project cards, drawn by Rust one after another on a
 * thread of their own, so the list never waits for one and the editor
 * never waits behind them.
 */
private object ProjectPictures {
    private val thread = Executors.newSingleThreadExecutor { Thread(it, "cutlass-project-pictures") }
        .asCoroutineDispatcher()

    /** The card picture of the project at `path`, drawn first when it is missing or older than the project's last save. */
    suspend fun picture(path: String): ImageBitmap? = withContext(thread) {
        runCatching {
            projectCard(path, Places.fontFolders)?.let { BitmapFactory.decodeFile(it)?.asImageBitmap() }
        }.getOrNull()
    }
}

/** One saved template: its name, how many places it has and its length. A long press offers Delete. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun TemplateCard(template: TemplateSummary, use: () -> Unit, delete: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    val shape = RoundedCornerShape(12.dp)
    Box {
        Column(
            Modifier
                .clip(shape)
                .background(Palette.bar)
                .border(1.dp, Palette.accent.copy(alpha = 0.5f), shape)
                .combinedClickable(
                    onClickLabel = "Starts a new project from this template",
                    onClick = use,
                    onLongClick = { menu = true },
                )
                .padding(12.dp)
                .width(150.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                template.name,
                color = Palette.text,
                fontWeight = FontWeight.Medium,
                fontSize = 15.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            val clips = if (template.slots == 1u) "clip" else "clips"
            Text(
                "${template.slots} $clips  ${length(template.durationUs)}",
                color = Palette.muted,
                fontSize = 12.sp,
            )
        }
        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }, containerColor = Palette.bar) {
            MenuLine("Delete", "delete", destructive = true) {
                menu = false
                delete()
            }
        }
    }
}

private fun dayFormat() = SimpleDateFormat("yyyy-MM-dd", Locale.US).apply {
    timeZone = TimeZone.getTimeZone("UTC")
}

/** "4.2s" under a minute, "1:05.3" from a minute. */
fun length(micros: Long): String {
    val millis = micros / 1_000
    val minutes = millis / 60_000
    val whole = millis % 60_000 / 1_000
    val tenth = millis % 1_000 / 100
    return if (minutes > 0) {
        String.format(Locale.US, "%d:%02d.%d", minutes, whole, tenth)
    } else {
        "$whole.${tenth}s"
    }
}
