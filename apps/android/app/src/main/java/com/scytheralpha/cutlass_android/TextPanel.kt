package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.TextCatalog
import uniffi.cutlass_ffi_bindings.FontAxis
import uniffi.cutlass_ffi_bindings.TextPattern
import uniffi.cutlass_ffi_bindings.TextStyleChange
import uniffi.cutlass_ffi_bindings.TextStyleRanges
import uniffi.cutlass_ffi_bindings.textColors
import uniffi.cutlass_ffi_bindings.textStyleRanges
import uniffi.cutlass_ffi_bindings.TextStyle as TitleStyle

/** The panel's tabs. */
private enum class TextTab(val title: String) {
    Fonts("Fonts"),
    Styles("Styles"),
    Effects("Effects"),
    Bubble("Bubble"),
}

/**
 * Add text, or change a text clip: the words on top with a check that
 * closes, then the faces Rust found or the title's styles. The words show
 * on the preview as they are typed: the first letter adds the clip at the
 * playhead, and the whole typing is one undo step. Picking a face or a
 * color applies it at once, as an undo step of its own, and each slider
 * drag is one step. Bold, italic and underline go on the letters selected
 * in the words, or on the whole title when none are.
 *
 * `clip` is the clip being changed, or null to add one.
 */
@Composable
fun TextPanel(model: EditorModel, clip: String?, done: () -> Unit) {
    // The clip the words go into: `clip`, or the one the first letter added.
    var typed by remember { mutableStateOf(clip) }
    // The same clip as the Rust queue knows it, so letters typed before the
    // first one's clip comes back still go into that clip.
    val target = remember { TypingTarget(clip) }
    // The selection's read, when it is this clip; else it is read on open.
    val start = remember { clip?.takeIf { it == model.selectionRead }?.let { model.selectionText } }
    // The words with the letters selected in them, the caret at the end.
    var field by remember {
        val content = start?.content ?: ""
        mutableStateOf(TextFieldValue(content, TextRange(content.length)))
    }
    val words = field.text
    var face by remember { mutableStateOf(start?.face ?: model.fonts.firstOrNull()?.name ?: "") }
    var tab by remember { mutableStateOf(TextTab.Fonts) }
    // The words are being typed: only then does their selection count, as
    // nothing shows it once the keyboard has left the field.
    var typing by remember { mutableStateOf(false) }
    val typingFocus = remember { FocusRequester() }
    // What the buttons show (every selected letter's pattern, or the
    // title's own) and the axes its face varies along, read off the main thread.
    var pattern by remember { mutableStateOf<TextPattern?>(null) }
    var axes by remember { mutableStateOf(emptyList<FontAxis>()) }
    val focus = LocalFocusManager.current
    val keyboard = LocalSoftwareKeyboardController.current

    fun stopTyping() {
        focus.clearFocus()
        keyboard?.hide()
    }

    fun pick(name: String) {
        face = name
        typed?.let { model.setTextFont(it, name) }
    }

    LaunchedEffect(Unit) {
        if (clip == null) {
            typingFocus.requestFocus()
            keyboard?.show()
        } else if (field.text.isEmpty()) {
            model.textOf(clip) { text ->
                if (text == null || field.text.isNotEmpty() || text.content.isEmpty()) return@textOf
                field = TextFieldValue(text.content, TextRange(text.content.length))
                face = text.face
            }
        }
    }

    val marked = if (typing) letters(words, field.selection) else null
    LaunchedEffect(typed, marked, model.edits) {
        val id = typed
        if (id == null) {
            pattern = null
            axes = emptyList()
            return@LaunchedEffect
        }
        model.readText(id, marked) { read ->
            if (id != typed) return@readText
            pattern = read?.let { it.pattern ?: TextPattern(it.style.bold, it.style.italic, it.style.underline) }
            axes = read?.axes.orEmpty()
        }
    }

    CompositionLocalProvider(LocalContentColor provides Color.White) {
        Column(
            Modifier
                .fillMaxWidth()
                .background(Palette.tools)
                .imePadding()
                // The keyboard can leave less room than the panel is tall.
                .verticalScroll(rememberScrollState())
                .padding(start = 16.dp, end = 16.dp, top = 12.dp, bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                BasicTextField(
                    value = field,
                    onValueChange = { changed ->
                        val edited = changed.text != words
                        field = changed
                        if (edited) model.typeText(target, changed.text, face) { typed = it }
                    },
                    modifier = Modifier
                        .weight(1f)
                        .focusRequester(typingFocus)
                        .onFocusChanged { typing = it.isFocused }
                        // iOS reads the placeholder.
                        .semantics { contentDescription = "Enter text" },
                    textStyle = TextStyle(color = Color.White, fontSize = 17.sp, textDirection = typedDirection()),
                    // Return starts a new line, as in the iPhone's vertical
                    // field; the done button beside it ends the typing.
                    keyboardOptions = KeyboardOptions(
                        capitalization = KeyboardCapitalization.Sentences,
                    ),
                    singleLine = false,
                    minLines = 1,
                    maxLines = 3,
                    cursorBrush = SolidColor(Palette.accent),
                    decorationBox = { field ->
                        Box(
                            Modifier
                                .fillMaxWidth()
                                .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                                .padding(horizontal = 12.dp, vertical = 9.dp),
                            // The words take the whole width, so a right-to-left
                            // line starts at the right edge of the field.
                            propagateMinConstraints = true,
                        ) {
                            if (words.isEmpty()) {
                                Text("Enter text", color = Color.White.copy(alpha = 0.4f), fontSize = 17.sp)
                            }
                            field()
                        }
                    },
                )
                Box(
                    Modifier
                        .size(width = 40.dp, height = 36.dp)
                        .clickable {
                            stopTyping()
                            done()
                        }
                        .semantics { contentDescription = "Done" },
                    contentAlignment = Alignment.Center,
                ) { HugeIcon("done", size = 20.dp) }
            }
            Segmented(
                choices = TextTab.entries,
                chosen = tab,
                title = { it.title },
            ) {
                tab = it
                if (it != TextTab.Fonts) stopTyping()
            }
            val into = typed
            when {
                tab == TextTab.Fonts -> FontsTab(
                    model = model,
                    clip = typed,
                    face = face,
                    pick = ::pick,
                    letters = marked,
                    pattern = pattern,
                    axes = axes,
                )
                into == null -> Text(
                    "Type some words to style them.",
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.6f),
                )
                tab == TextTab.Styles -> StylesTab(model, into)
                tab == TextTab.Effects -> TextCatalogPage(model, into, TextCatalog.EFFECTS)
                else -> TextCatalogPage(model, into, TextCatalog.BUBBLES)
            }
        }
    }
}

/**
 * The letters a selection in `words` covers, as the characters Rust
 * counts: a code point each, where the field counts UTF-16 units. Null
 * for a caret with nothing selected.
 */
fun letters(words: String, selection: TextRange): IntRange? {
    val from = selection.min.coerceIn(0, words.length)
    val to = selection.max.coerceIn(0, words.length)
    if (from == to) return null
    return words.codePointCount(0, from) until words.codePointCount(0, to)
}

/**
 * Bold, italic and underline for the selected `letters`, or for the title
 * itself when none are selected, as the desktop's buttons do. A button is
 * lit when every one of those letters has it, as Rust reports; a tap is
 * one undo step.
 */
@Composable
private fun PatternToggles(model: EditorModel, clip: String?, letters: IntRange?, pattern: TextPattern?) {
    fun set(bold: Boolean? = null, italic: Boolean? = null, underline: Boolean? = null) {
        if (clip == null || pattern == null) return
        if (letters != null) {
            model.setTextPattern(clip, letters.first, letters.last + 1, bold, italic, underline)
        } else {
            val whole = TextStyleChange.Pattern(
                bold ?: pattern.bold,
                italic ?: pattern.italic,
                underline ?: pattern.underline,
            )
            model.styleText(clip, whole, live = false)
        }
    }
    PatternToggle("bold", "Bold", pattern?.bold) { set(bold = it) }
    PatternToggle("italic", "Italic", pattern?.italic) { set(italic = it) }
    PatternToggle("underline", "Underline", pattern?.underline) { set(underline = it) }
}

/** One of the three. `lit` is null while there are no letters to change. */
@Composable
private fun PatternToggle(icon: String, label: String, lit: Boolean?, set: (Boolean) -> Unit) {
    val on = lit == true
    Box(
        Modifier
            .size(36.dp)
            .alpha(if (lit != null) 1f else 0.4f)
            .clip(RoundedCornerShape(8.dp))
            .background(if (on) Color.White else Palette.white(0.2))
            .toggleable(value = on, enabled = lit != null, role = Role.Switch, onValueChange = set)
            .semantics { contentDescription = label },
        contentAlignment = Alignment.Center,
    ) { HugeIcon(icon, size = 18.dp, tint = if (on) Color.Black else Color.White) }
}

/**
 * Bold, italic and underline beside a search over the faces, the faces
 * Rust matched in one row, each a capsule with the chosen one in the
 * accent, and under them a slider for each axis the title's face varies
 * along.
 */
@Composable
private fun FontsTab(
    model: EditorModel,
    clip: String?,
    face: String,
    pick: (String) -> Unit,
    letters: IntRange?,
    pattern: TextPattern?,
    axes: List<FontAxis>,
) {
    var query by remember { mutableStateOf("") }
    var found by remember { mutableStateOf(model.fonts) }
    LaunchedEffect(query, model.fonts) {
        val asked = query
        model.fontsMatching(asked) { matched ->
            // An older search that lands late is dropped.
            if (asked == query) found = matched
        }
    }
    val row = rememberLazyListState()
    // A search shows its faces from the first; the whole list shows the
    // chosen face again.
    LaunchedEffect(found) {
        val at = if (query.isEmpty()) found.indexOfFirst { it.name == face } else 0
        if (at >= 0 && found.isNotEmpty()) row.scrollToItem((at - 1).coerceAtLeast(0))
    }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            PatternToggles(model, clip, letters, pattern)
            FontSearch(query, Modifier.weight(1f)) { query = it }
        }
        if (found.isEmpty()) {
            Box(Modifier.height(34.dp), contentAlignment = Alignment.CenterStart) {
                Text(
                    if (model.fonts.isEmpty()) "No fonts were found on this device." else "No fonts match.",
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.6f),
                    maxLines = 1,
                )
            }
        } else {
            LazyRow(
                Modifier.height(34.dp),
                state = row,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(found, key = { it.name }) { font ->
                    val chosen = font.name == face
                    Text(
                        font.label,
                        fontSize = 13.sp,
                        maxLines = 1,
                        color = if (chosen) Palette.accentInk else Color.White,
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(if (chosen) Palette.accent else Palette.white(0.18))
                            .selectable(selected = chosen) { pick(font.name) }
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                    )
                }
            }
        }
        if (clip != null) AxisSliders(model, clip, face, axes)
    }
}

/** The search over the faces, with a cross that empties it. Rust matches the words. */
@Composable
private fun FontSearch(query: String, modifier: Modifier, change: (String) -> Unit) {
    val keyboard = LocalSoftwareKeyboardController.current
    BasicTextField(
        value = query,
        onValueChange = change,
        modifier = modifier.semantics { contentDescription = "Search fonts" },
        textStyle = TextStyle(color = Color.White, fontSize = 13.sp, textDirection = typedDirection()),
        keyboardOptions = KeyboardOptions(
            capitalization = KeyboardCapitalization.None,
            autoCorrectEnabled = false,
            imeAction = ImeAction.Search,
        ),
        keyboardActions = KeyboardActions(onSearch = { keyboard?.hide() }),
        singleLine = true,
        cursorBrush = SolidColor(Palette.accent),
        decorationBox = { field ->
            Row(
                Modifier
                    .height(36.dp)
                    .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                    .padding(start = 10.dp, end = if (query.isEmpty()) 10.dp else 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                HugeIcon("search", size = 16.dp, tint = Color.White.copy(alpha = 0.6f))
                Box(Modifier.weight(1f)) {
                    if (query.isEmpty()) {
                        Text("Search fonts", color = Color.White.copy(alpha = 0.4f), fontSize = 13.sp, maxLines = 1)
                    }
                    field()
                }
                if (query.isNotEmpty()) {
                    Box(
                        Modifier
                            .size(24.dp)
                            .clip(CircleShape)
                            .clickable { change("") }
                            .semantics { contentDescription = "Clear search" },
                        contentAlignment = Alignment.Center,
                    ) { HugeIcon("close", size = 14.dp, tint = Color.White.copy(alpha = 0.6f)) }
                }
            }
        },
    )
}

/**
 * A slider for each axis the title's face varies along, from Rust, which
 * names it and gives its ends; nothing for a face that does not vary. More
 * than two scroll inside the room two take.
 */
@Composable
private fun AxisSliders(model: EditorModel, clip: String, face: String, read: List<FontAxis>) {
    val axes = read.filter { it.min < it.max }
    if (axes.isEmpty()) return
    Column(
        Modifier
            .heightIn(max = SLIDERS_HEIGHT)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        for (axis in axes) {
            key(face, axis.tag) {
                StyleSlider(
                    label = axis.name,
                    current = axis.value,
                    range = axis.min..axis.max,
                    shown = { it.roundToInt().toString() },
                    labelWidth = 88.dp,
                ) { value, live -> model.setTextFontAxis(clip, axis.tag, value, live) }
            }
        }
    }
}

/**
 * A row of choices in one rounded track, the chosen one on a lighter
 * thumb, as a segmented picker draws.
 */
@Composable
private fun <T> Segmented(
    choices: List<T>,
    chosen: T,
    title: (T) -> String,
    modifier: Modifier = Modifier,
    choose: (T) -> Unit,
) {
    Row(
        modifier
            .fillMaxWidth()
            .height(32.dp)
            .background(Palette.white(0.18), RoundedCornerShape(8.dp))
            .padding(2.dp),
    ) {
        for (choice in choices) {
            val on = choice == chosen
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .height(28.dp)
                    .clip(RoundedCornerShape(7.dp))
                    .background(if (on) Palette.white(0.38) else Color.Transparent)
                    .selectable(selected = on) { choose(choice) },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    title(choice),
                    fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.SemiBold else FontWeight.Medium,
                    color = Color.White,
                    maxLines = 1,
                )
            }
        }
    }
}

/** The parts of a title the Styles tab changes. */
private enum class StylePart(val title: String) {
    Presets("Presets"),
    Text("Text"),
    Format("Format"),
    Outline("Outline"),
    Background("Background"),
    Shadow("Shadow"),
    Glow("Glow"),
}

/** The colors the Styles tab offers, from Rust. */
private val styleColors: List<String> by lazy { textColors() }

/** The Styles tab's slider ends and starting values, from Rust. */
private val styleRanges: TextStyleRanges by lazy { textStyleRanges() }

/**
 * Two Material sliders, 44 high each, and the gap between them: room for
 * two sliders on every part, so the panel and the preview above it keep
 * their size.
 */
private val SLIDERS_HEIGHT = 94.dp

/**
 * A title's color and size, format, outline, background, shadow, and
 * glow. Colors, ranges, and the values a part starts at come from Rust.
 */
@Composable
private fun StylesTab(model: EditorModel, clip: String) {
    var part by remember { mutableStateOf(StylePart.Presets) }
    var read by remember(clip) {
        mutableStateOf(model.selectionText?.takeIf { model.selectionRead == clip }?.style)
    }
    LaunchedEffect(clip, model.edits) { model.textOf(clip) { read = it?.style } }
    val style = read

    fun send(change: TextStyleChange, live: Boolean) = model.styleText(clip, change, live)

    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(
            Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            for (each in StylePart.entries) {
                val on = each == part
                Text(
                    each.title,
                    fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
                    color = if (on) Color.White else Color.White.copy(alpha = 0.55f),
                    modifier = Modifier.selectable(selected = on) { part = each },
                )
            }
        }
        if (part == StylePart.Presets) {
            Box(Modifier.height(SLIDERS_HEIGHT + 44.dp)) { TextPresetRow(model, clip) }
        } else if (style != null) {
            if (part == StylePart.Format) Format(style, ::send) else Swatches(part, style, ::send)
            Column(
                Modifier.height(SLIDERS_HEIGHT),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                key(part) { Sliders(part, style, ::send) }
            }
        }
    }
}

/** Bold, italic and underline, then left, center and right. */
@Composable
private fun Format(style: TitleStyle, send: (TextStyleChange, Boolean) -> Unit) {
    Row(
        Modifier
            .height(44.dp)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        FormatToggle("Bold", style.bold, { LetterGlyph("B", it, bold = true) }) {
            send(TextStyleChange.Pattern(!style.bold, style.italic, style.underline), false)
        }
        FormatToggle("Italic", style.italic, { LetterGlyph("I", it, italic = true) }) {
            send(TextStyleChange.Pattern(style.bold, !style.italic, style.underline), false)
        }
        FormatToggle("Underline", style.underline, { LetterGlyph("U", it, underline = true) }) {
            send(TextStyleChange.Pattern(style.bold, style.italic, !style.underline), false)
        }
        Spacer(Modifier.width(12.dp))
        for ((alignment, icon, label) in listOf(
            Triple(0, "textLeft", "Left"),
            Triple(1, "textCenter", "Center"),
            Triple(2, "textRight", "Right"),
        )) {
            FormatToggle("Align $label", style.alignment == alignment, { HugeIcon(icon, size = 16.dp, tint = it) }) {
                send(TextStyleChange.Align(alignment), false)
            }
        }
    }
}

@Composable
private fun LetterGlyph(
    letter: String,
    color: Color,
    bold: Boolean = false,
    italic: Boolean = false,
    underline: Boolean = false,
) {
    Text(
        letter,
        fontSize = 16.sp,
        color = color,
        fontWeight = if (bold) FontWeight.Bold else FontWeight.Normal,
        fontStyle = if (italic) FontStyle.Italic else FontStyle.Normal,
        textDecoration = if (underline) TextDecoration.Underline else null,
    )
}

@Composable
private fun FormatToggle(label: String, on: Boolean, glyph: @Composable (Color) -> Unit, tap: () -> Unit) {
    Box(
        Modifier
            .size(36.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(if (on) Color.White else Palette.white(0.2))
            .toggleable(value = on, role = Role.Switch) { tap() }
            .semantics { contentDescription = label },
        contentAlignment = Alignment.Center,
    ) { glyph(if (on) Color.Black else Color.White) }
}

/** A part's colors, with a tile that turns the part off on every part but the text. */
@Composable
private fun Swatches(
    part: StylePart,
    style: TitleStyle,
    send: (TextStyleChange, Boolean) -> Unit,
) {
    val chosen = chosenColor(part, style)
    Row(
        Modifier
            .horizontalScroll(rememberScrollState())
            // Room for the ring around the chosen tile.
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (part != StylePart.Text) {
            NoColorTile(chosen = chosen.isEmpty()) { setColor(part, "", style, send) }
        }
        for (color in styleColors) {
            ColorTile(color = color, chosen = color.equals(chosen, ignoreCase = true)) {
                setColor(part, color, style, send)
            }
        }
    }
}

@Composable
private fun Sliders(
    part: StylePart,
    style: TitleStyle,
    send: (TextStyleChange, Boolean) -> Unit,
) {
    val ranges = styleRanges
    when (part) {
        StylePart.Presets -> Unit
        StylePart.Format -> {
            StyleSlider(
                label = "Letters",
                current = style.letterSpacing,
                range = ranges.letterSpacingMin..ranges.letterSpacingMax,
                shown = ::percent,
            ) { spacing, live -> send(TextStyleChange.LetterSpacing(spacing), live) }
            StyleSlider(
                label = "Lines",
                current = style.lineSpacing,
                range = ranges.lineSpacingMin..ranges.lineSpacingMax,
                shown = ::percent,
            ) { spacing, live -> send(TextStyleChange.LineSpacing(spacing), live) }
        }
        StylePart.Text -> StyleSlider(
            label = "Size",
            current = style.size,
            range = ranges.sizeMin..ranges.sizeMax,
            shown = { it.roundToInt().toString() },
        ) { size, live -> send(TextStyleChange.Size(size), live) }
        StylePart.Outline -> if (style.outlineColor.isNotEmpty()) {
            StyleSlider(
                label = "Width",
                current = style.outlineWidth,
                range = 0.0..ranges.outlineMax,
                shown = { percent(it / ranges.outlineMax) },
            ) { width, live -> send(TextStyleChange.Outline(style.outlineColor, width), live) }
        }
        StylePart.Background -> if (style.backgroundColor.isNotEmpty()) {
            StyleSlider(
                label = "Opacity",
                current = style.backgroundAlpha,
                range = 0.0..1.0,
                shown = ::percent,
            ) { alpha, live -> send(background(style, alpha = alpha), live) }
            StyleSlider(
                label = "Corners",
                current = style.backgroundRound,
                range = 0.0..1.0,
                shown = ::percent,
            ) { round, live -> send(background(style, round = round), live) }
        }
        StylePart.Shadow -> if (style.shadowColor.isNotEmpty()) {
            StyleSlider(
                label = "Distance",
                current = style.shadowDistance,
                range = 0.0..ranges.shadowDistanceMax,
                shown = { percent(it / ranges.shadowDistanceMax) },
            ) { distance, live -> send(shadow(style, distance = distance), live) }
            StyleSlider(
                label = "Blur",
                current = style.shadowBlur,
                range = 0.0..1.0,
                shown = ::percent,
            ) { blur, live -> send(shadow(style, blur = blur), live) }
        }
        StylePart.Glow -> if (style.glowColor.isNotEmpty()) {
            StyleSlider(
                label = "Strength",
                current = style.glowStrength,
                range = 0.0..1.0,
                shown = ::percent,
            ) { strength, live -> send(glow(style, strength = strength), live) }
            StyleSlider(
                label = "Spread",
                current = style.glowRange,
                range = 0.0..1.0,
                shown = ::percent,
            ) { range, live -> send(glow(style, range = range), live) }
        }
    }
}

private fun chosenColor(part: StylePart, style: TitleStyle): String = when (part) {
    StylePart.Presets, StylePart.Format -> ""
    StylePart.Text -> style.color.ifEmpty { "#FFFFFF" }
    StylePart.Outline -> style.outlineColor
    StylePart.Background -> style.backgroundColor
    StylePart.Shadow -> style.shadowColor
    StylePart.Glow -> style.glowColor
}

/** Pick a color; a part turned on starts at Rust's values. */
private fun setColor(
    part: StylePart,
    color: String,
    style: TitleStyle,
    send: (TextStyleChange, Boolean) -> Unit,
) {
    val ranges = styleRanges
    when (part) {
        StylePart.Presets, StylePart.Format -> Unit
        StylePart.Text -> send(TextStyleChange.Color(color), false)
        StylePart.Outline -> {
            val width = if (style.outlineWidth > 0) style.outlineWidth else ranges.outlineStart
            send(TextStyleChange.Outline(color, width), false)
        }
        StylePart.Background -> {
            val fresh = style.backgroundColor.isEmpty()
            send(
                TextStyleChange.Background(
                    color = color,
                    alpha = if (fresh) ranges.backgroundAlphaStart else style.backgroundAlpha,
                    round = if (fresh) ranges.backgroundRoundStart else style.backgroundRound,
                ),
                false,
            )
        }
        StylePart.Shadow -> {
            val fresh = style.shadowColor.isEmpty()
            send(
                TextStyleChange.Shadow(
                    color = color,
                    distance = if (fresh) ranges.shadowDistanceStart else style.shadowDistance,
                    blur = if (fresh) ranges.shadowBlurStart else style.shadowBlur,
                ),
                false,
            )
        }
        StylePart.Glow -> {
            val fresh = style.glowColor.isEmpty()
            send(
                TextStyleChange.Glow(
                    color = color,
                    strength = if (fresh) ranges.glowStrengthStart else style.glowStrength,
                    range = if (fresh) ranges.glowRangeStart else style.glowRange,
                ),
                false,
            )
        }
    }
}

private fun background(
    style: TitleStyle,
    alpha: Double = style.backgroundAlpha,
    round: Double = style.backgroundRound,
): TextStyleChange = TextStyleChange.Background(style.backgroundColor, alpha, round)

private fun shadow(
    style: TitleStyle,
    distance: Double = style.shadowDistance,
    blur: Double = style.shadowBlur,
): TextStyleChange = TextStyleChange.Shadow(style.shadowColor, distance, blur)

private fun glow(
    style: TitleStyle,
    strength: Double = style.glowStrength,
    range: Double = style.glowRange,
): TextStyleChange = TextStyleChange.Glow(style.glowColor, strength, range)

private fun percent(fraction: Double): String = (fraction * 100).roundToInt().toString()

/**
 * A labelled slider that reports each move as live and the release as
 * final, so a drag is one undo step. Between drags it follows the title,
 * so an undo moves it back.
 */
@Composable
private fun StyleSlider(
    label: String,
    current: Double,
    range: ClosedFloatingPointRange<Double>,
    shown: (Double) -> String,
    labelWidth: Dp = 72.dp,
    change: (Double, Boolean) -> Unit,
) {
    fun clamped(value: Double) = value.coerceIn(range.start, range.endInclusive)
    var value by remember { mutableDoubleStateOf(clamped(current)) }
    var dragging by remember { mutableStateOf(false) }

    LaunchedEffect(current) {
        if (!dragging) value = clamped(current)
    }

    Row(
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            label,
            fontSize = 13.sp,
            color = Color.White.copy(alpha = 0.75f),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.width(labelWidth),
        )
        Slider(
            value = value.toFloat(),
            onValueChange = {
                dragging = true
                value = it.toDouble()
                change(value, true)
            },
            onValueChangeFinished = {
                dragging = false
                change(value, false)
            },
            valueRange = range.start.toFloat()..range.endInclusive.toFloat(),
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Color.White.copy(alpha = 0.2f),
            ),
            modifier = Modifier
                .weight(1f)
                .semantics {
                    contentDescription = label
                    stateDescription = shown(value)
                },
        )
        Text(
            shown(value),
            fontSize = 12.sp,
            color = Color.White.copy(alpha = 0.6f),
            textAlign = TextAlign.End,
            maxLines = 1,
            style = TextStyle(fontFeatureSettings = "tnum"),
            modifier = Modifier.width(36.dp),
        )
    }
}

/** A tile that takes a part's color off. */
@Composable
private fun NoColorTile(chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .size(36.dp)
            .chosenRing(chosen)
            .clip(RoundedCornerShape(8.dp))
            .background(Palette.raised)
            .selectable(selected = chosen, onClick = tap)
            .semantics { contentDescription = "None" },
        contentAlignment = Alignment.Center,
    ) { HugeIcon("unavailable", size = 22.dp, tint = Palette.muted) }
}

/** A tile of one color, ringed when chosen. */
@Composable
internal fun ColorTile(color: String, chosen: Boolean, tap: () -> Unit) {
    val shape = RoundedCornerShape(8.dp)
    Box(
        Modifier
            .size(36.dp)
            .chosenRing(chosen)
            .clip(shape)
            .background(hexColor(color))
            .border(1.dp, Color.White.copy(alpha = 0.15f), shape)
            .selectable(selected = chosen, onClick = tap)
            .semantics { contentDescription = colorName(color) },
    )
}

/** The accent ring 3 outside a chosen tile. */
private fun Modifier.chosenRing(chosen: Boolean): Modifier = drawWithContent {
    drawContent()
    if (chosen) {
        val out = 3.dp.toPx()
        drawRoundRect(
            color = Palette.accent,
            topLeft = Offset(-out, -out),
            size = Size(size.width + 2 * out, size.height + 2 * out),
            cornerRadius = CornerRadius(8.dp.toPx()),
            style = Stroke(width = 2.dp.toPx()),
        )
    }
}

/** `#RRGGBB`. Anything else is black. */
private fun hexColor(hex: String): Color {
    val digits = hex.removePrefix("#")
    val value = if (digits.length == 6) digits.toIntOrNull(16) ?: 0 else 0
    return Color(red = (value shr 16) and 0xFF, green = (value shr 8) and 0xFF, blue = value and 0xFF)
}
