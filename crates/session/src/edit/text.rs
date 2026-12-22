use cutlass_model::{
    Draft, MAX_CURVE, MAX_GLOW_LEAN, MAX_GLOW_RANGE, MaterialEffect, MaterialId, MaterialText,
    Segment, SegmentId, TimeRange, TrackId, TrackType, segment_bloom,
};

use super::locate;
use super::{EditError, ensure_unlocked};

/// Replace the text material's words. A rich title keeps its styled
/// ranges. Word columns stay as stored.
pub fn set_text(draft: &mut Draft, segment_id: &SegmentId, content: &str) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let material_id = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    if material_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    let material_id = super::own::own(draft, track_index, segment_index, &material_id)?;
    if let Some(text) = draft
        .materials
        .texts
        .iter_mut()
        .find(|text| text.id == material_id)
    {
        text.set_words(content);
        return Ok(());
    }
    if draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    draft.materials.texts.push(MaterialText {
        id: material_id,
        content: content.to_owned(),
        ..MaterialText::default()
    });
    Ok(())
}

/// The size a new text clip starts at, in pixels of the canvas.
pub const NEW_TEXT_SIZE: f64 = 80.0;

/// Place a new text clip on `track_id` over `target`, saying `content` in
/// `face`, white, at [`NEW_TEXT_SIZE`]. A missing track is added as text.
/// Blank content, a face that is not a file name, or an id already in use
/// changes nothing.
pub fn add_text(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
    content: &str,
    face: &str,
) -> Result<(), EditError> {
    if content.trim().is_empty() {
        return Err(EditError::TextEmpty);
    }
    let face = face.trim();
    if !face_file(face) {
        return Err(EditError::TextFont);
    }
    if draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if !matches!(track.kind, TrackType::Text) {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Text));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Text)?;
    }
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    segment.render_index = TrackType::Text.render_floor().unwrap_or(0);
    super::place::place(draft, track_id, segment)?;
    draft.materials.texts.push(MaterialText {
        id: material_id.clone(),
        kind: "text".to_owned(),
        content: content.to_owned(),
        font_path: face.to_owned(),
        font_size: NEW_TEXT_SIZE,
        ..MaterialText::new(material_id.clone())
    });
    Ok(())
}

/// The widest wrap box. A wider box passes the picture edge.
const MAX_LINE_WIDTH: f64 = 8_192.0;

/// Store the text size in pixels. An empty `font_path` takes `face`.
/// The string and the word columns stay.
pub fn set_text_size(
    draft: &mut Draft,
    segment_id: &SegmentId,
    size: f64,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !size.is_finite() || size <= 0.0 || size > cutlass_model::MAX_TEXT_SIZE {
        return Err(EditError::TextSize);
    }
    let text = &mut draft.materials.texts[index];
    text.font_size = size;
    fill_face(text, face);
    Ok(())
}

/// Store the text color, and paint every range of a rich title in it. An
/// empty string is white. An empty `font_path` takes `face`.
pub fn set_text_color(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let color = color.trim();
    if !color.is_empty() && !hex_color(color) {
        return Err(EditError::TextColor);
    }
    let text = &mut draft.materials.texts[index];
    text.text_color = color.to_owned();
    text.paint_rich(unit_rgb(if color.is_empty() { "#FFFFFF" } else { color }));
    fill_face(text, face);
    Ok(())
}

/// Store left (`0`), center (`1`), or right (`2`) across a line, or top
/// (`3`), middle (`4`), or bottom (`5`) down a vertical column.
///
/// An empty line width takes `line_width` when that number is positive, so
/// center and right have a box to move in. Turning text vertical or back
/// across also takes it, since the width then measures the other way: the
/// caller passes the canvas height for a column. An empty `font_path` takes
/// `face`.
pub fn set_text_align(
    draft: &mut Draft,
    segment_id: &SegmentId,
    alignment: i32,
    face: &str,
    line_width: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !(0..=5).contains(&alignment) {
        return Err(EditError::TextAlign);
    }
    let typesetting = i32::from(alignment >= 3);
    let text = &mut draft.materials.texts[index];
    let turned = text.typesetting != typesetting;
    text.alignment = alignment;
    text.typesetting = typesetting;
    if (turned || text.line_max_width == 0.0) && line_width.is_finite() && line_width > 0.0 {
        text.line_max_width = line_width;
    }
    fill_face(text, face);
    Ok(())
}

/// How much a bold letter's edge grows, as a share of the text size.
pub const BOLD_WIDTH: f64 = cutlass_model::TEXT_BOLD_WIDTH;
/// How many degrees an italic letter leans.
pub const ITALIC_DEGREE: i32 = cutlass_model::TEXT_ITALIC_DEGREE;

/// Bold, italic and underline over a whole text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pattern {
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
}

impl Pattern {
    /// The pattern a text stores: any bold width is bold and any lean is
    /// italic.
    #[must_use]
    pub fn of(text: &MaterialText) -> Self {
        Self {
            bold: text.bold_width.is_finite() && text.bold_width > 0.0,
            italic: text.italic_degree != 0,
            underline: text.underline,
        }
    }
}

/// Turn bold, italic and underline on or off. Bold stores [`BOLD_WIDTH`]
/// and italic [`ITALIC_DEGREE`]; a part already on keeps its own value. An
/// empty `font_path` takes `face`.
pub fn set_text_pattern(
    draft: &mut Draft,
    segment_id: &SegmentId,
    pattern: Pattern,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    let stored = Pattern::of(text);
    if pattern.bold != stored.bold {
        text.bold_width = if pattern.bold { BOLD_WIDTH } else { 0.0 };
    }
    if pattern.italic != stored.italic {
        text.italic_degree = if pattern.italic { ITALIC_DEGREE } else { 0 };
    }
    text.underline = pattern.underline;
    fill_face(text, face);
    Ok(())
}

/// Turn bold, italic or underline on or off for the letters of `range`,
/// a first character and the one after the last. A range of a face's own
/// bold or italic draws in it; without one the letters are thickened or
/// leaned as the whole text's are. A caption's words are styled as one,
/// so a caption is refused.
pub fn set_text_range_pattern(
    draft: &mut Draft,
    segment_id: &SegmentId,
    range: (usize, usize),
    change: cutlass_model::PatternChange,
    face: &str,
) -> Result<(), EditError> {
    let index = text_index(draft, segment_id)?;
    {
        // Checked before the text is made the clip's own.
        let text = &draft.materials.texts[index];
        let letters = text.words().map_or(0, |words| words.chars().count());
        if !text.words.text.is_empty() || range.0 >= range.1 || range.1 > letters {
            return Err(EditError::TextRange);
        }
    }
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    if !text.set_range_pattern(range.0, range.1, change) {
        return Err(EditError::TextRange);
    }
    fill_face(text, face);
    Ok(())
}

/// Paint the letters of `range`, which count characters of the words,
/// solid `color`; an empty color gives them back the title's own. A
/// caption, a range not in the words, or a color not written `#rrggbb`
/// is refused and changes nothing. An empty `font_path` takes `face`.
pub fn set_text_range_color(
    draft: &mut Draft,
    segment_id: &SegmentId,
    range: (usize, usize),
    color: &str,
    face: &str,
) -> Result<(), EditError> {
    let index = text_index(draft, segment_id)?;
    let color = color.trim();
    if !color.is_empty() && !hex_color(color) {
        return Err(EditError::TextColor);
    }
    {
        // Checked before the text is made the clip's own.
        let text = &draft.materials.texts[index];
        let letters = text.words().map_or(0, |words| words.chars().count());
        if !text.words.text.is_empty() || range.0 >= range.1 || range.1 > letters {
            return Err(EditError::TextRange);
        }
    }
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    let rgb = (!color.is_empty()).then(|| unit_rgb(color));
    if !text.set_range_color(range.0, range.1, rgb) {
        return Err(EditError::TextRange);
    }
    fill_face(text, face);
    Ok(())
}

/// The color every letter of `range` is painted, `#RRGGBB`; `None` when
/// they differ or take the title's own color.
pub fn text_range_color(
    draft: &Draft,
    segment_id: &SegmentId,
    range: (usize, usize),
) -> Result<Option<String>, EditError> {
    let text = &draft.materials.texts[text_index(draft, segment_id)?];
    // The nearest byte, found without a lossy cast.
    let byte = |unit: f64| {
        let wanted = unit.clamp(0.0, 1.0) * 255.0;
        (0..=u8::MAX)
            .find(|byte| f64::from(*byte) + 0.5 > wanted)
            .unwrap_or(u8::MAX)
    };
    Ok(text
        .range_color(range.0, range.1)
        .map(|[red, green, blue, _]| {
            format!("#{:02X}{:02X}{:02X}", byte(red), byte(green), byte(blue))
        }))
}

/// The pattern every letter of `range` has in the clip's text.
pub fn text_range_pattern(
    draft: &Draft,
    segment_id: &SegmentId,
    range: (usize, usize),
) -> Result<Pattern, EditError> {
    let text = &draft.materials.texts[text_index(draft, segment_id)?];
    let own = Pattern::of(text);
    let found = text.range_pattern(
        range.0,
        range.1,
        cutlass_model::RichPattern {
            bold: own.bold,
            italic: own.italic,
            underline: own.underline,
        },
    );
    Ok(Pattern {
        bold: found.bold,
        italic: found.italic,
        underline: found.underline,
    })
}

/// Extra space between letters, as a fraction of the text size.
/// `-1` removes one size of gap. `0` is the normal gap. `4` is the widest.
pub fn set_letter_spacing(
    draft: &mut Draft,
    segment_id: &SegmentId,
    spacing: f64,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !spacing.is_finite() || !(-1.0..=4.0).contains(&spacing) {
        return Err(EditError::LetterSpacing);
    }
    let text = &mut draft.materials.texts[index];
    text.letter_spacing = spacing;
    fill_face(text, face);
    Ok(())
}

/// Extra space between lines, as a fraction of the text size.
/// The gap must stay open, so `-1` is refused. `0` is the normal gap.
pub fn set_line_spacing(
    draft: &mut Draft,
    segment_id: &SegmentId,
    spacing: f64,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !spacing.is_finite() || spacing <= -1.0 || spacing > 4.0 {
        return Err(EditError::LineSpacing);
    }
    let text = &mut draft.materials.texts[index];
    text.line_spacing = spacing;
    fill_face(text, face);
    Ok(())
}

/// Store the wrap width in pixels. `0` keeps the run on one line unless the
/// string itself breaks. A positive width wraps the next letter that would
/// pass it, and it is the box center and right move inside.
pub fn set_line_width(
    draft: &mut Draft,
    segment_id: &SegmentId,
    width: f64,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !width.is_finite() || !(0.0..=MAX_LINE_WIDTH).contains(&width) {
        return Err(EditError::LineWidth);
    }
    let text = &mut draft.materials.texts[index];
    text.line_max_width = width;
    fill_face(text, face);
    Ok(())
}

/// Store the face file name. The string, the size, and the word columns stay.
pub fn set_text_font(
    draft: &mut Draft,
    segment_id: &SegmentId,
    face: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let face = face.trim();
    if !face_file(face) {
        return Err(EditError::TextFont);
    }
    let text = &mut draft.materials.texts[index];
    // Another face has other axes: what the last was set to goes.
    if text.font_path != face {
        text.font_variations.clear();
    }
    text.font_path = face.to_owned();
    Ok(())
}

/// Set the clip's face along its axes, `axes` written as `wght=650,wdth=80`.
/// Every part must be a tag of four letters and a number; the values are
/// kept to a hundredth. Empty takes the setting off. Whether the face has
/// each axis is the face's to say when it is drawn: one it lacks is
/// passed over.
pub fn set_text_font_axes(
    draft: &mut Draft,
    segment_id: &SegmentId,
    axes: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let parts = axes
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .count();
    let read = cutlass_model::read_font_axes(axes);
    if axes.len() > 255 || parts > cutlass_model::MAX_FONT_AXES || read.len() != parts {
        return Err(EditError::TextFontAxes);
    }
    draft.materials.texts[index].font_variations = cutlass_model::write_font_axes(&read);
    Ok(())
}

/// Turn the clip's OpenType features on or off, `features` written as
/// `tnum=1,liga=0`. Every part must be a tag of four letters and 1 or 0,
/// each tag once. Empty takes the setting off. A feature the face lacks
/// changes nothing when it is drawn.
pub fn set_text_font_features(
    draft: &mut Draft,
    segment_id: &SegmentId,
    features: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let parts = features
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .count();
    let read = cutlass_model::read_font_features(features);
    if features.len() > 255 || parts > cutlass_model::MAX_FONT_FEATURES || read.len() != parts {
        return Err(EditError::TextFontFeatures);
    }
    draft.materials.texts[index].font_features = cutlass_model::write_font_features(&read);
    Ok(())
}

/// The widest outline, in ems.
pub const MAX_OUTLINE: f64 = 0.25;
/// The farthest shadow, in hundredths of an em.
pub const MAX_SHADOW_DISTANCE: f64 = 100.0;
/// Room around the letters a new background box gets, in ems.
const BACKGROUND_PAD: (f64, f64) = (0.2, 0.1);

/// Ring the letters in `color`, `width` ems wide, fully opaque. An empty
/// color takes the outline off and keeps the width.
pub fn set_text_outline(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    width: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let color = style_color(color)?;
    if !(0.0..=MAX_OUTLINE).contains(&width) {
        return Err(EditError::TextStyle);
    }
    let text = &mut draft.materials.texts[index];
    text.border_color = color.to_owned();
    text.border_width = width;
    if !color.is_empty() {
        text.border_alpha = 1.0;
    }
    Ok(())
}

/// Cast a shadow in `color`. `shape` is the distance in hundredths of an
/// em, the angle in degrees, and the blur from 0 to 1. An empty color takes
/// the shadow off and keeps the rest. A shadow with no opacity yet is made
/// nearly opaque.
pub fn set_text_shadow(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    shape: [f64; 3],
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let color = style_color(color)?;
    let [distance, angle, blur] = shape;
    if !(0.0..=MAX_SHADOW_DISTANCE).contains(&distance)
        || !angle.is_finite()
        || !(0.0..=1.0).contains(&blur)
    {
        return Err(EditError::TextStyle);
    }
    let text = &mut draft.materials.texts[index];
    text.has_shadow = !color.is_empty();
    if !color.is_empty() {
        text.shadow_color = color.to_owned();
        if text.shadow_alpha <= 0.0 {
            text.shadow_alpha = 0.9;
        }
    }
    text.shadow_distance = distance;
    text.shadow_angle = angle;
    text.shadow_smoothing = blur;
    Ok(())
}

/// Make the shadow `opacity` from 0 to 1, whether it is on or off: an off
/// shadow comes back at it.
pub fn set_text_shadow_opacity(
    draft: &mut Draft,
    segment_id: &SegmentId,
    opacity: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !(0.0..=1.0).contains(&opacity) {
        return Err(EditError::TextStyle);
    }
    draft.materials.texts[index].shadow_alpha = opacity;
    Ok(())
}

/// Lean the letters `degrees` right of upright, up to
/// [`cutlass_model::MAX_SLANT`] either way, on top of italic.
pub fn set_text_slant(
    draft: &mut Draft,
    segment_id: &SegmentId,
    degrees: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !(-cutlass_model::MAX_SLANT..=cutlass_model::MAX_SLANT).contains(&degrees) {
        return Err(EditError::TextStyle);
    }
    draft.materials.texts[index].slant = degrees;
    Ok(())
}

/// Bend the lines along an arc `degrees` wide, up to [`MAX_CURVE`] either
/// way, or draw them straight while keeping the degrees.
pub fn set_text_curve(
    draft: &mut Draft,
    segment_id: &SegmentId,
    on: bool,
    degrees: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !(-MAX_CURVE..=MAX_CURVE).contains(&degrees) {
        return Err(EditError::TextStyle);
    }
    let text = &mut draft.materials.texts[index];
    text.curve_on = on;
    text.curve = degrees;
    Ok(())
}

/// Fill the letters drawn in the text color with a gradient of `stops`,
/// stored in order of their places, at `angle` degrees kept from 0 to 360,
/// or out from the middle when `radial`. No stops takes it off. Fewer than
/// two stops or more than [`cutlass_model::MAX_TEXT_GRADIENT_STOPS`], a color
/// not written `#rrggbb` or `#rrggbbaa`, or a place outside 0 to 1 is
/// refused and changes nothing.
pub fn set_text_gradient(
    draft: &mut Draft,
    segment_id: &SegmentId,
    stops: &[cutlass_model::GradientStop],
    angle: f64,
    radial: bool,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if stops.is_empty() {
        draft.materials.texts[index].fill_gradient = None;
        return Ok(());
    }
    let fits = (2..=cutlass_model::MAX_TEXT_GRADIENT_STOPS).contains(&stops.len())
        && angle.is_finite()
        && stops
            .iter()
            .all(|stop| hex_color(stop.color.trim()) && (0.0..=1.0).contains(&stop.at));
    if !fits {
        return Err(EditError::TextGradient);
    }
    let mut kept: Vec<cutlass_model::GradientStop> = stops
        .iter()
        .map(|stop| cutlass_model::GradientStop::new(stop.color.trim(), stop.at))
        .collect();
    kept.sort_by(|a, b| a.at.total_cmp(&b.at));
    draft.materials.texts[index].fill_gradient = Some(cutlass_model::TextGradient::new(
        kept,
        angle.rem_euclid(360.0),
        radial,
    ));
    Ok(())
}

/// Ring the lines round a whole circle, `radius` ems from its middle (0
/// keeps the letters' spacing), or take the ring off. Ringing turns the
/// curve on, and a curve of no degrees stands the letters outside.
pub fn set_text_curve_fit(
    draft: &mut Draft,
    segment_id: &SegmentId,
    fit: bool,
    radius: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    if !(0.0..=cutlass_model::MAX_CURVE_RADIUS).contains(&radius) {
        return Err(EditError::TextStyle);
    }
    let text = &mut draft.materials.texts[index];
    text.curve_fit = fit;
    text.curve_radius = radius;
    if fit {
        text.curve_on = true;
    }
    Ok(())
}

/// How a title is typed in, as asked.
pub struct Typing<'a> {
    /// Characters a second; 0 spreads them over `duration`.
    pub rate: f64,
    /// Microseconds to type them all when the rate is 0; 0 is the rest of
    /// the clip.
    pub duration: i64,
    /// Microseconds after the clip starts.
    pub delay: i64,
    pub caret: Option<Caret<'a>>,
}

/// The bar that follows typing, as asked.
pub struct Caret<'a> {
    /// `#rrggbb`, or empty for the text color.
    pub color: &'a str,
    /// Ems wide.
    pub width: f64,
    /// Blinks a second while idle; 0 stays lit.
    pub blink: f64,
}

/// Type a title in evenly as `typing` says, or take typing off with
/// `None`. Captions, which show their words as spoken, are refused; what a
/// title's typing kept beyond these fields stays.
pub fn set_text_typing(
    draft: &mut Draft,
    segment_id: &SegmentId,
    typing: Option<Typing<'_>>,
) -> Result<(), EditError> {
    let index = text_index(draft, segment_id)?;
    if !draft.materials.texts[index].words.text.is_empty() {
        return Err(EditError::TextStyle);
    }
    if let Some(typing) = &typing {
        let timed = (0.0..=cutlass_model::MAX_TYPING_RATE).contains(&typing.rate)
            && typing.duration >= 0
            && typing.delay >= 0;
        if !timed {
            return Err(EditError::TextStyle);
        }
        if let Some(caret) = &typing.caret {
            style_color(caret.color)?;
            let fits = caret.width > 0.0
                && caret.width <= cutlass_model::MAX_CARET_WIDTH
                && (0.0..=cutlass_model::MAX_CARET_BLINK).contains(&caret.blink);
            if !fits {
                return Err(EditError::TextStyle);
            }
        }
    }
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    let Some(asked) = typing else {
        text.typing = None;
        return Ok(());
    };
    let kept = text
        .typing
        .get_or_insert_with(|| cutlass_model::TextTyping::new(0.0, 0, 0, None));
    kept.rate = asked.rate;
    kept.duration = asked.duration;
    kept.delay = asked.delay;
    match asked.caret {
        None => kept.caret = None,
        Some(caret) => {
            let bar = kept.caret.get_or_insert_with(|| {
                cutlass_model::TextCaret::new("", cutlass_model::CARET_WIDTH, 0.0)
            });
            caret.color.trim().clone_into(&mut bar.color);
            bar.width = caret.width;
            bar.blink = caret.blink;
        }
    }
    Ok(())
}

/// Fill a box behind the letters in `color` at `alpha` from 0 to 1, its
/// corners rounded by `round` from 0 to 1. An empty color takes the box
/// off. A box with no room around the letters yet gets some.
pub fn set_text_background(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    alpha: f64,
    round: f64,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let color = style_color(color)?;
    if !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&round) {
        return Err(EditError::TextStyle);
    }
    let text = &mut draft.materials.texts[index];
    text.background_style = i32::from(!color.is_empty());
    text.background_color = color.to_owned();
    text.background_alpha = alpha;
    text.background_round_radius = round;
    if !color.is_empty() && text.background_width <= 0.0 && text.background_height <= 0.0 {
        (text.background_width, text.background_height) = BACKGROUND_PAD;
    }
    Ok(())
}

/// The most room a background leaves around the letters, in ems.
pub const MAX_BACKGROUND_PAD: f64 = 1.0;
/// The farthest a background moves from the letters, each way, in ems.
pub const MAX_BACKGROUND_OFFSET: f64 = 1.0;

/// Lay the background out: a box around each line with `lines`, or one
/// around them all; `pad` ems of room across and down, each from 0 to
/// [`MAX_BACKGROUND_PAD`]; moved `offset` ems right and up, each from
/// -[`MAX_BACKGROUND_OFFSET`] to it. It is kept whether the background is
/// on or off.
pub fn set_text_background_box(
    draft: &mut Draft,
    segment_id: &SegmentId,
    lines: bool,
    pad: [f64; 2],
    offset: [f64; 2],
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let pads = (0.0..=MAX_BACKGROUND_PAD).contains(&pad[0])
        && (0.0..=MAX_BACKGROUND_PAD).contains(&pad[1]);
    let moves = (-MAX_BACKGROUND_OFFSET..=MAX_BACKGROUND_OFFSET).contains(&offset[0])
        && (-MAX_BACKGROUND_OFFSET..=MAX_BACKGROUND_OFFSET).contains(&offset[1]);
    if !pads || !moves {
        return Err(EditError::TextStyle);
    }
    let text = &mut draft.materials.texts[index];
    text.background_lines = lines;
    [text.background_width, text.background_height] = pad;
    [text.background_offset_x, text.background_offset_y] = offset;
    Ok(())
}

/// Draw the caption in the style keyed `style`, or plain when it is empty.
pub fn set_caption_style(
    draft: &mut Draft,
    segment_id: &SegmentId,
    style: &str,
) -> Result<(), EditError> {
    let style = style.trim();
    if !style.is_empty() && !cutlass_model::CAPTION_STYLE_KEYS.contains(&style) {
        return Err(EditError::TextStyle);
    }
    let index = own_text(draft, segment_id)?;
    style.clone_into(&mut draft.materials.texts[index].caption_style);
    Ok(())
}

/// Record caption template `resource_id` named `name` on the caption, or
/// take the record off when the id is empty. Keys the record already has
/// beyond the id and name stay.
pub fn set_caption_template(
    draft: &mut Draft,
    segment_id: &SegmentId,
    resource_id: &str,
    name: &str,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    if resource_id.is_empty() {
        text.caption_template_info = cutlass_model::Kept::Absent;
        return Ok(());
    }
    let mut info = text
        .caption_template_info
        .get()
        .cloned()
        .unwrap_or_default();
    resource_id.clone_into(&mut info.resource_id);
    name.clone_into(&mut info.resource_name);
    text.caption_template_info = cutlass_model::Kept::Set(info);
    Ok(())
}

/// The longest a caption's letters wait one after another.
pub const MAX_CAPTION_STAGGER_MS: i64 = 500;

/// Mark word `word` of the caption as a keyword, or take the mark off. A
/// word the caption does not have is refused.
pub fn set_caption_keyword(
    draft: &mut Draft,
    segment_id: &SegmentId,
    word: usize,
    on: bool,
) -> Result<(), EditError> {
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    let columns = if text.current_words.text.is_empty() {
        &text.words
    } else {
        &text.current_words
    };
    if word >= columns.text.len() {
        return Err(EditError::TextStyle);
    }
    let marked = &mut text.caption_keywords;
    marked.retain(|kept| *kept != word);
    if on {
        marked.push(word);
        marked.sort_unstable();
    }
    Ok(())
}

/// Start each letter of the caption's words `millis` after the one before.
pub fn set_caption_stagger(
    draft: &mut Draft,
    segment_id: &SegmentId,
    millis: i64,
) -> Result<(), EditError> {
    if !(0..=MAX_CAPTION_STAGGER_MS).contains(&millis) {
        return Err(EditError::TextStyle);
    }
    let index = own_text(draft, segment_id)?;
    draft.materials.texts[index].caption_stagger_ms = millis;
    Ok(())
}

/// Draw the caption style's marking colour as `color`, `#rrggbb`, or as the
/// style's own again when `color` is empty. Anything else is refused.
pub fn set_caption_accent(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
) -> Result<(), EditError> {
    let color = color.trim();
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    let before = std::mem::replace(&mut text.caption_accent, color.to_ascii_lowercase());
    if !color.is_empty() && text.caption_accent_rgb().is_none() {
        text.caption_accent = before;
        return Err(EditError::TextColor);
    }
    Ok(())
}

/// The room a bubble leaves around the letters, in ems, when it has none.
const BUBBLE_PAD: (f64, f64) = (0.35, 0.3);

/// Shape the background as the bubble keyed `bubble`, or a plain box again
/// when it is empty. A title with no background yet gets a white one, its
/// white letters turn black, and it gets room around the letters.
pub fn set_text_bubble(
    draft: &mut Draft,
    segment_id: &SegmentId,
    bubble: &str,
) -> Result<(), EditError> {
    let bubble = bubble.trim();
    if !bubble.is_empty() && cutlass_model::Bubble::of(bubble).is_none() {
        return Err(EditError::TextStyle);
    }
    let index = own_text(draft, segment_id)?;
    let text = &mut draft.materials.texts[index];
    text.bubble = bubble.to_owned();
    if bubble.is_empty() {
        return Ok(());
    }
    if text.background_style == 0 || text.background_color.is_empty() {
        text.background_style = 1;
        text.background_color = "#FFFFFF".to_owned();
        text.background_alpha = 1.0;
        if text.text_color.is_empty() || text.text_color.eq_ignore_ascii_case("#FFFFFF") {
            text.text_color = "#000000".to_owned();
        }
    }
    if text.background_width < BUBBLE_PAD.0 && text.background_height < BUBBLE_PAD.1 {
        (text.background_width, text.background_height) = BUBBLE_PAD;
    }
    Ok(())
}

/// How a glow is drawn: as rays or soft, where its rays lean, right and up
/// in degrees, and whether thin letters glow as much as heavy ones; `None` keeps what the glow has.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GlowDrawn {
    pub rays: Option<bool>,
    pub lean: Option<[f64; 2]>,
    pub even: Option<bool>,
}

/// Make the letters glow in `color`. `glow` is the strength from 0 to 1 and
/// the range from 0 to [`MAX_GLOW_RANGE`], and `drawn` how it is drawn. The glow is a bloom effect among the clip's sidecars:
/// one only this clip points at is changed in place, and otherwise a new
/// one named `glow_id` takes its place, so a split clip's halves glow on
/// their own. An empty color takes the glow off, and drops the effect when
/// no clip points at it any more.
pub fn set_text_glow(
    draft: &mut Draft,
    segment_id: &SegmentId,
    glow_id: &MaterialId,
    color: &str,
    glow: [f64; 2],
    drawn: GlowDrawn,
) -> Result<(), EditError> {
    text_index(draft, segment_id)?;
    let color = style_color(color)?;
    let [strength, range] = glow;
    if !(0.0..=1.0).contains(&strength) || !(0.0..=MAX_GLOW_RANGE).contains(&range) {
        return Err(EditError::TextStyle);
    }
    if drawn.lean.is_some_and(|lean| {
        lean.iter()
            .any(|lean| !(-MAX_GLOW_LEAN..=MAX_GLOW_LEAN).contains(lean))
    }) {
        return Err(EditError::TextStyle);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let segment = &draft.tracks[track_index].segments[segment_index];
    let existing = segment_bloom(&draft.materials, segment).map(|effect| effect.id.clone());
    let shared = existing
        .as_ref()
        .is_some_and(|id| pointed_at(draft, id) > 1);
    if color.is_empty() {
        let Some(id) = existing else {
            return Ok(());
        };
        draft.tracks[track_index].segments[segment_index]
            .extra_material_refs
            .retain(|kept| *kept != id);
        if !shared {
            draft.materials.effects.retain(|effect| effect.id != id);
        }
        return Ok(());
    }
    let mut bloom = existing
        .as_ref()
        .and_then(|id| {
            draft
                .materials
                .effects
                .iter()
                .find(|effect| &effect.id == id)
        })
        .and_then(MaterialEffect::bloom)
        .unwrap_or_default();
    bloom.color = color.to_owned();
    bloom.strength = strength;
    bloom.range = range;
    if let Some(rays) = drawn.rays {
        bloom.rays = rays;
    }
    if let Some(even) = drawn.even {
        bloom.even = even;
    }
    if let Some([x, y]) = drawn.lean {
        bloom.lean_x = x;
        bloom.lean_y = y;
    }
    if let Some(id) = existing.as_ref().filter(|_| !shared) {
        if let Some(effect) = draft
            .materials
            .effects
            .iter_mut()
            .find(|effect| &effect.id == id)
        {
            effect.set_bloom(&bloom);
        }
        return Ok(());
    }
    if glow_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if draft.materials.get(glow_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(glow_id.as_str()));
    }
    draft
        .materials
        .effects
        .push(MaterialEffect::glow(glow_id.clone(), &bloom));
    let refs = &mut draft.tracks[track_index].segments[segment_index].extra_material_refs;
    if let Some(id) = existing {
        refs.retain(|kept| *kept != id);
    }
    refs.push(glow_id.clone());
    Ok(())
}

/// How many clips point at material `id`.
fn pointed_at(draft: &Draft, id: &MaterialId) -> usize {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.extra_material_refs.contains(id))
        .count()
}

/// A trimmed color that is empty or hex.
fn style_color(color: &str) -> Result<&str, EditError> {
    let color = color.trim();
    if color.is_empty() || hex_color(color) {
        Ok(color)
    } else {
        Err(EditError::TextColor)
    }
}

/// The font file a new caption is set in: `face` trimmed, or none when it
/// is empty. A name that is not a file name is refused.
pub(super) fn caption_face(face: &str) -> Result<String, EditError> {
    let face = face.trim();
    if face.is_empty() {
        return Ok(String::new());
    }
    if !face_file(face) {
        return Err(EditError::TextFont);
    }
    Ok(face.to_owned())
}

fn face_file(face: &str) -> bool {
    !face.is_empty() && face.len() <= 255 && !face.contains(['/', '\\', '\0'])
}

/// The index of the segment's own text material, copied first when
/// another segment shares it.
fn own_text(draft: &mut Draft, segment_id: &SegmentId) -> Result<usize, EditError> {
    text_index(draft, segment_id)?;
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let shared = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    let id = super::own::own(draft, track_index, segment_index, &shared)?;
    draft
        .materials
        .texts
        .iter()
        .position(|text| text.id == id)
        .ok_or(EditError::MissingMaterial)
}

fn text_index(draft: &Draft, segment_id: &SegmentId) -> Result<usize, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let material_id = &draft.tracks[track_index].segments[segment_index].material_id;
    if material_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if let Some(index) = draft
        .materials
        .texts
        .iter()
        .position(|text| text.id == *material_id)
    {
        return Ok(index);
    }
    if draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::NotText);
    }
    Err(EditError::MissingMaterial)
}

fn fill_face(text: &mut MaterialText, face: &str) {
    if text.font_path.is_empty() && !face.is_empty() {
        text.font_path = face.to_owned();
    }
}

/// The red, green, and blue of a hex color checked by [`hex_color`], each
/// from 0 to 1.
fn unit_rgb(color: &str) -> [f64; 3] {
    let body = color.strip_prefix('#').unwrap_or(color);
    let channel = |at: usize| {
        body.get(at..at + 2)
            .and_then(|pair| u8::from_str_radix(pair, 16).ok())
            .map_or(1.0, |byte| f64::from(byte) / 255.0)
    };
    [channel(0), channel(2), channel(4)]
}

fn hex_color(text: &str) -> bool {
    let body = text.strip_prefix('#').unwrap_or(text);
    (body.len() == 6 || body.len() == 8) && body.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialId, MaterialText, MaterialVideo, Segment, TimeRange, TrackAttribute, TrackId,
    };

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    fn open() -> Session {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "A".to_owned(),
            words: cutlass_model::WordColumns {
                text: vec!["A".to_owned()],
                start_time: vec![0],
                end_time: vec![100],
                ..cutlass_model::WordColumns::default()
            },
            ..MaterialText::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "caption", TimeRange::new(0, 1_000_000)));
        Session::open(draft)
    }

    #[test]
    fn outline_shadow_and_background_go_on_and_come_off() {
        let mut session = open();
        let outline = |color: &str, width: f64| Request::SetTextOutline {
            segment_id: "a".into(),
            color: color.to_owned(),
            width,
        };
        let shadow = |color: &str| Request::SetTextShadow {
            segment_id: "a".into(),
            color: color.to_owned(),
            distance: 8.0,
            angle: -45.0,
            blur: 0.4,
        };
        let background = |color: &str, alpha: f64| Request::SetTextBackground {
            segment_id: "a".into(),
            color: color.to_owned(),
            alpha,
            round: 0.5,
        };
        session
            .apply(
                0,
                &[
                    outline("#000000", 0.08),
                    shadow("#000000"),
                    background("#FFCC00", 0.8),
                ],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(
            (text.border_color.as_str(), text.border_width),
            ("#000000", 0.08)
        );
        assert_eq!(text.border_alpha, 1.0);
        assert!(text.has_shadow);
        assert_eq!(text.shadow_alpha, 0.9);
        assert_eq!(
            (
                text.shadow_distance,
                text.shadow_angle,
                text.shadow_smoothing
            ),
            (8.0, -45.0, 0.4)
        );
        assert_eq!(text.background_style, 1);
        assert_eq!(text.background_alpha, 0.8);
        assert_eq!(text.background_round_radius, 0.5);
        assert!(text.background_width > 0.0 && text.background_height > 0.0);
        assert_eq!(text.words.text, ["A"]);

        session
            .apply(1, &[outline("", 0.08), shadow(""), background("", 0.8)])
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert!(text.border_color.is_empty());
        assert!(!text.has_shadow);
        assert_eq!(text.background_style, 0);
        assert!(text.background_color.is_empty());

        // The shadow's opacity is kept while it is off, and refused past 1.
        let opacity = |opacity: f64| Request::SetTextShadowOpacity {
            segment_id: "a".into(),
            opacity,
        };
        let revision = session.revision();
        session.apply(revision, &[opacity(0.35)]).unwrap();
        assert_eq!(session.draft().materials.texts[0].shadow_alpha, 0.35);
        let revision = session.revision();
        session.apply(revision, &[shadow("#000000")]).unwrap();
        assert_eq!(session.draft().materials.texts[0].shadow_alpha, 0.35);
        let before = session.draft().clone();
        for bad in [1.5, -0.1, f64::NAN] {
            let revision = session.revision();
            assert_eq!(
                session.apply(revision, &[opacity(bad)]).unwrap_err(),
                EditError::TextStyle
            );
            assert_eq!(session.draft(), &before);
        }
        let revision = session.revision();
        session.apply(revision, &[shadow("")]).unwrap();

        // The box's layout is kept on or off; past its room it is refused.
        let layout = |lines: bool, pad: [f64; 2], offset: [f64; 2]| Request::SetTextBackgroundBox {
            segment_id: "a".into(),
            lines,
            width: pad[0],
            height: pad[1],
            offset_x: offset[0],
            offset_y: offset[1],
        };
        let revision = session.revision();
        session
            .apply(revision, &[layout(true, [0.14, 0.25], [-0.25, 0.5])])
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert!(text.background_lines);
        assert_eq!(
            (text.background_width, text.background_height),
            (0.14, 0.25)
        );
        assert_eq!(
            (text.background_offset_x, text.background_offset_y),
            (-0.25, 0.5)
        );
        let before = session.draft().clone();
        for (pad, offset) in [
            ([1.5, 0.1], [0.0, 0.0]),
            ([0.1, -0.1], [0.0, 0.0]),
            ([0.1, 0.1], [1.5, 0.0]),
            ([0.1, 0.1], [0.0, f64::NAN]),
        ] {
            let revision = session.revision();
            assert_eq!(
                session
                    .apply(revision, &[layout(false, pad, offset)])
                    .unwrap_err(),
                EditError::TextStyle
            );
            assert_eq!(session.draft(), &before);
        }

        let bubble = |key: &str| Request::SetTextBubble {
            segment_id: "a".into(),
            bubble: key.to_owned(),
        };
        let revision = session.revision();
        session.apply(revision, &[bubble("speech")]).unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.bubble, "speech");
        assert_eq!(
            (text.background_style, text.background_color.as_str()),
            (1, "#FFFFFF")
        );
        assert!(text.background_width >= 0.35);
        let revision = session.revision();
        session.apply(revision, &[bubble("")]).unwrap();
        let text = &session.draft().materials.texts[0];
        assert!(text.bubble.is_empty());
        // The box stays until the background is taken off.
        assert_eq!(text.background_style, 1);

        let caption = |key: &str| Request::SetCaptionStyle {
            segment_id: "a".into(),
            style: key.to_owned(),
        };
        let revision = session.revision();
        session.apply(revision, &[caption("karaoke")]).unwrap();
        assert_eq!(session.draft().materials.texts[0].caption_style, "karaoke");
        let revision = session.revision();
        session.apply(revision, &[caption("")]).unwrap();
        assert!(session.draft().materials.texts[0].caption_style.is_empty());

        // Keywords and stagger are kept on the material, one undo each.
        let keyword = |word: usize, on: bool| Request::SetCaptionKeyword {
            segment_id: "a".into(),
            word,
            on,
        };
        let revision = session.revision();
        session
            .apply(revision, &[keyword(0, true), keyword(0, true)])
            .unwrap();
        assert_eq!(session.draft().materials.texts[0].caption_keywords, [0]);
        let revision = session.revision();
        session.apply(revision, &[keyword(0, false)]).unwrap();
        assert!(
            session.draft().materials.texts[0]
                .caption_keywords
                .is_empty()
        );
        let stagger = |millis: i64| Request::SetCaptionStagger {
            segment_id: "a".into(),
            millis,
        };
        let revision = session.revision();
        session.apply(revision, &[stagger(40)]).unwrap();
        assert_eq!(session.draft().materials.texts[0].caption_stagger_ms, 40);
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].caption_stagger_ms, 0);
        for refused in [keyword(1, true), stagger(-1), stagger(501)] {
            let revision = session.revision();
            assert_eq!(
                session.apply(revision, &[refused]),
                Err(EditError::TextStyle)
            );
        }

        // An accent is kept in lower case, one undo, and cleared by empty.
        let accent = |color: &str| Request::SetCaptionAccent {
            segment_id: "a".into(),
            color: color.to_owned(),
        };
        let revision = session.revision();
        session.apply(revision, &[accent(" #FF8A3D ")]).unwrap();
        assert_eq!(session.draft().materials.texts[0].caption_accent, "#ff8a3d");
        // Anything that is not `#rrggbb` is refused and the accent stays.
        for bad in ["orange", "ff8a3d", "#ff8a", "#ff8a3dff"] {
            let revision = session.revision();
            assert_eq!(
                session.apply(revision, &[accent(bad)]),
                Err(EditError::TextColor),
                "{bad}"
            );
            assert_eq!(session.draft().materials.texts[0].caption_accent, "#ff8a3d");
        }
        let revision = session.revision();
        session.apply(revision, &[accent("")]).unwrap();
        assert!(session.draft().materials.texts[0].caption_accent.is_empty());
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].caption_accent, "#ff8a3d");
        session.undo().unwrap();
        assert!(session.draft().materials.texts[0].caption_accent.is_empty());

        for (request, error) in [
            (caption("loud"), EditError::TextStyle),
            (bubble("cloud"), EditError::TextStyle),
            (outline("#000000", 1.0), EditError::TextStyle),
            (outline("black", 0.1), EditError::TextColor),
            (background("#000000", 2.0), EditError::TextStyle),
            (
                Request::SetTextShadow {
                    segment_id: "a".into(),
                    color: "#000000".to_owned(),
                    distance: 8.0,
                    angle: f64::NAN,
                    blur: 0.4,
                },
                EditError::TextStyle,
            ),
        ] {
            let revision = session.revision();
            assert_eq!(session.apply(revision, &[request]).unwrap_err(), error);
        }
    }

    #[test]
    fn a_glow_is_a_bloom_effect_each_half_of_a_split_owns() {
        let mut session = open();
        let glow = |segment: &str, id: &str, color: &str, strength: f64| Request::SetTextGlow {
            segment_id: segment.into(),
            glow_id: MaterialId::new(id),
            color: color.to_owned(),
            strength,
            range: 0.5,
            rays: None,
            lean: None,
            even: None,
        };
        let bloom = |session: &Session, id: &str| {
            session
                .draft()
                .materials
                .effects
                .iter()
                .find(|effect| effect.id.as_str() == id)
                .and_then(cutlass_model::MaterialEffect::bloom)
        };
        session
            .apply(0, &[glow("a", "g1", "#FFCC00", 0.6)])
            .unwrap();
        let first = bloom(&session, "g1").unwrap();
        assert_eq!(
            (first.color.as_str(), first.strength, first.range),
            ("#FFCC00", 0.6, 0.5)
        );
        assert_eq!(session.draft().materials.effects[0].kind, "bloom");
        assert_eq!(
            session.draft().tracks[0].segments[0].extra_material_refs,
            [MaterialId::new("g1")]
        );

        // Its own glow changes in place; the new id goes unused.
        session
            .apply(1, &[glow("a", "unused", "#FFCC00", 0.9)])
            .unwrap();
        assert_eq!(bloom(&session, "g1").unwrap().strength, 0.9);
        assert!(bloom(&session, "unused").is_none());

        // After a split, a change to one half gives it a glow of its own.
        session
            .apply(
                2,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: cutlass_model::Micros(500_000),
                    right_id: "b".into(),
                }],
            )
            .unwrap();
        session
            .apply(3, &[glow("b", "g2", "#00FF00", 0.3)])
            .unwrap();
        assert_eq!(bloom(&session, "g1").unwrap().color, "#FFCC00");
        assert_eq!(bloom(&session, "g2").unwrap().color, "#00FF00");
        let refs = |session: &Session, index: usize| {
            session.draft().tracks[0].segments[index]
                .extra_material_refs
                .clone()
        };
        assert_eq!(refs(&session, 1), [MaterialId::new("g2")]);

        // Taking it off drops the effect nobody points at.
        session.apply(4, &[glow("a", "", "", 0.0)]).unwrap();
        assert!(refs(&session, 0).is_empty());
        assert!(bloom(&session, "g1").is_none());
        session.apply(5, &[glow("a", "", "", 0.0)]).unwrap();

        for (request, error) in [
            (glow("a", "g3", "#FFFFFF", 1.5), EditError::TextStyle),
            (glow("a", "g3", "glow", 0.5), EditError::TextColor),
            (glow("a", "", "#FFFFFF", 0.5), EditError::MissingMaterial),
            (
                glow("a", "caption", "#FFFFFF", 0.5),
                EditError::duplicate_material("caption"),
            ),
        ] {
            assert_eq!(session.apply(6, &[request]).unwrap_err(), error);
        }
    }

    #[test]
    fn a_slant_is_stored_apart_from_italic_and_a_steep_one_is_refused() {
        let mut session = open();
        let slant = |degrees: f64| Request::SetTextSlant {
            segment_id: "a".into(),
            degrees,
        };
        let text = |session: &Session| {
            let text = &session.draft().materials.texts[0];
            (text.slant, text.italic_degree)
        };
        session.apply(0, &[slant(-30.5)]).unwrap();
        assert_eq!(text(&session), (-30.5, 0));
        let saved = serde_json::to_string(session.draft()).unwrap();
        let read: Draft = serde_json::from_str(&saved).unwrap();
        assert_eq!(read.materials.texts[0].slant, -30.5);
        session.apply(1, &[slant(45.0)]).unwrap();
        for degrees in [45.5, -46.0, f64::NAN] {
            assert_eq!(
                session.apply(2, &[slant(degrees)]).unwrap_err(),
                EditError::TextStyle
            );
        }
        assert_eq!(text(&session), (45.0, 0));
        session.apply(2, &[slant(0.0)]).unwrap();
        // An upright text is saved as it was before slants were kept.
        let saved = serde_json::to_string(session.draft()).unwrap();
        assert!(!saved.contains("cutlass_slant"));
    }

    #[test]
    fn a_curve_bends_and_straightens_keeping_its_degrees() {
        let mut session = open();
        let curve = |on: bool, degrees: f64| Request::SetTextCurve {
            segment_id: "a".into(),
            on,
            degrees,
        };
        let text = |session: &Session| {
            let text = &session.draft().materials.texts[0];
            (text.curve_on, text.curve)
        };
        session.apply(0, &[curve(true, 72.0)]).unwrap();
        assert_eq!(text(&session), (true, 72.0));
        session.apply(1, &[curve(false, 72.0)]).unwrap();
        assert_eq!(text(&session), (false, 72.0));
        session.apply(2, &[curve(true, -360.0)]).unwrap();
        assert_eq!(text(&session), (true, -360.0));
        for degrees in [361.0, -400.0, f64::NAN] {
            assert_eq!(
                session.apply(3, &[curve(true, degrees)]).unwrap_err(),
                EditError::TextStyle
            );
        }
        assert_eq!(text(&session), (true, -360.0));
    }

    #[test]
    fn a_gradient_is_stored_in_order_and_comes_off_and_a_bad_one_is_refused() {
        use cutlass_model::GradientStop;
        let mut session = open();
        let gradient = |stops: Vec<GradientStop>, angle: f64| Request::SetTextGradient {
            segment_id: "a".into(),
            stops,
            angle,
            radial: false,
        };
        let two = vec![
            GradientStop::new(" #0000FF ", 1.0),
            GradientStop::new("#FF0000", 0.0),
        ];
        let before = session.draft().clone();
        session.apply(0, &[gradient(two, -90.0)]).unwrap();
        let stored = session.draft().materials.texts[0]
            .fill_gradient
            .clone()
            .unwrap();
        let colors: Vec<&str> = stored
            .stops
            .iter()
            .map(|stop| stop.color.as_str())
            .collect();
        assert_eq!(colors, ["#FF0000", "#0000FF"]);
        assert_eq!(stored.angle, 270.0);
        // Kept through a save.
        let saved = serde_json::to_string(session.draft()).unwrap();
        let read: Draft = serde_json::from_str(&saved).unwrap();
        assert_eq!(read.materials.texts[0].fill_gradient, Some(stored));
        // No stops takes it off; each was one step.
        session.apply(1, &[gradient(Vec::new(), 0.0)]).unwrap();
        assert!(session.draft().materials.texts[0].fill_gradient.is_none());
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
        session
            .apply(
                4,
                &[gradient(
                    vec![
                        GradientStop::new("#FFFFFF", 0.0),
                        GradientStop::new("#000000", 1.0),
                    ],
                    0.0,
                )],
            )
            .unwrap();
        let kept = session.draft().clone();
        let red = |at: f64| GradientStop::new("#FF0000", at);
        for (stops, angle) in [
            (vec![red(0.0)], 0.0),
            (vec![red(0.0); 9], 0.0),
            (vec![red(0.0), GradientStop::new("blue", 1.0)], 0.0),
            (vec![red(0.0), red(1.5)], 0.0),
            (vec![red(-0.1), red(1.0)], 0.0),
            (vec![red(0.0), red(1.0)], f64::NAN),
        ] {
            assert_eq!(
                session.apply(5, &[gradient(stops, angle)]).unwrap_err(),
                EditError::TextGradient
            );
            assert_eq!(session.draft(), &kept);
        }
        let missing = Request::SetTextGradient {
            segment_id: "gone".into(),
            stops: vec![red(0.0), red(1.0)],
            angle: 0.0,
            radial: true,
        };
        assert!(session.apply(5, &[missing]).is_err());
        assert_eq!(session.draft(), &kept);
    }

    #[test]
    fn a_ring_turns_the_curve_on_and_comes_off_keeping_it() {
        let mut session = open();
        let ring = |fit: bool, radius: f64| Request::SetTextCurveFit {
            segment_id: "a".into(),
            fit,
            radius,
        };
        let text = |session: &Session| {
            let text = &session.draft().materials.texts[0];
            (text.curve_on, text.curve_fit, text.curve_radius)
        };
        let before = session.draft().clone();
        session.apply(0, &[ring(true, 3.5)]).unwrap();
        assert_eq!(text(&session), (true, true, 3.5));
        session.apply(1, &[ring(false, 0.0)]).unwrap();
        assert_eq!(text(&session), (true, false, 0.0));
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
        session.apply(4, &[ring(true, 0.0)]).unwrap();
        let ringed = session.draft().clone();
        for radius in [-1.0, 100.5, f64::NAN, f64::INFINITY] {
            assert_eq!(
                session.apply(5, &[ring(true, radius)]).unwrap_err(),
                EditError::TextStyle
            );
            assert_eq!(session.draft(), &ringed);
        }
        let missing = Request::SetTextCurveFit {
            segment_id: "gone".into(),
            fit: true,
            radius: 1.0,
        };
        assert!(session.apply(5, &[missing]).is_err());
        assert_eq!(session.draft(), &ringed);
        // Read from the request's JSON, a radius left out is the letters'
        // own spacing.
        let read: Request =
            serde_json::from_str(r#"{"op":"set_text_curve_fit","segment_id":"a","fit":true}"#)
                .unwrap();
        assert_eq!(read, ring(true, 0.0));
    }

    #[test]
    fn a_glow_streams_as_rays_that_lean_and_keeps_them_when_left_out() {
        let mut session = open();
        let glow = |rays: Option<bool>, lean: Option<[f64; 2]>| Request::SetTextGlow {
            even: rays,
            segment_id: "a".into(),
            glow_id: MaterialId::new("g1"),
            color: "#FFFFFF".to_owned(),
            strength: 0.3,
            range: 0.2,
            rays,
            lean,
        };
        let bloom = |session: &Session| {
            session
                .draft()
                .materials
                .effects
                .iter()
                .find(|effect| effect.id.as_str() == "g1")
                .and_then(cutlass_model::MaterialEffect::bloom)
                .unwrap()
        };
        session.apply(0, &[glow(None, None)]).unwrap();
        assert!(!bloom(&session).rays);
        session
            .apply(1, &[glow(Some(true), Some([-1.0, 3.0]))])
            .unwrap();
        let rays = bloom(&session);
        assert!(rays.rays && rays.even);
        assert_eq!((rays.lean_x, rays.lean_y), (-1.0, 3.0));
        // A change that leaves them out keeps them.
        session.apply(2, &[glow(None, None)]).unwrap();
        assert_eq!(bloom(&session), rays);
        session.apply(3, &[glow(Some(false), None)]).unwrap();
        assert!(!bloom(&session).rays);
        assert_eq!(bloom(&session).lean_y, 3.0);
        for lean in [[46.0, 0.0], [0.0, -46.0], [f64::NAN, 0.0]] {
            assert_eq!(
                session.apply(4, &[glow(None, Some(lean))]).unwrap_err(),
                EditError::TextStyle
            );
        }
    }

    #[test]
    fn a_rich_title_keeps_its_ranges_through_new_words_and_a_color() {
        let mut draft = Draft::empty("D");
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("rich"),
            is_rich_text: true,
            content: r#"{"text":"Hi","styles":[{"range":[0,1],"bold":true},{"range":[1,2]}]}"#
                .to_owned(),
            ..MaterialText::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "rich", TimeRange::new(0, 1_000_000)));
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::SetTextContent {
                    segment_id: "a".into(),
                    content: "Hi you".to_owned(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        let rich = text.rich().unwrap();
        assert_eq!(rich.text, "Hi you");
        assert_eq!(rich.styles[1].range, [1, 6]);
        assert_eq!(text.words().unwrap(), "Hi you");

        session
            .apply(
                1,
                &[Request::SetTextColor {
                    segment_id: "a".into(),
                    color: "#FF0000".to_owned(),
                    face: String::new(),
                }],
            )
            .unwrap();
        let rich = session.draft().materials.texts[0].rich().unwrap();
        assert!(
            rich.styles
                .iter()
                .all(|style| style.solid() == Some([1.0, 0.0, 0.0, 1.0]))
        );
        // The range's bold is kept through both edits.
        assert_eq!(rich.styles[0].bold, Some(true));
    }

    #[test]
    fn pattern_turns_bold_italic_and_underline_on_and_off_in_one_step() {
        use super::{BOLD_WIDTH, ITALIC_DEGREE, Pattern};
        let mut session = open();
        let pattern = |bold, italic, underline| Request::SetTextPattern {
            segment_id: "a".into(),
            bold,
            italic,
            underline,
            face: "face.ttf".to_owned(),
        };
        session.apply(0, &[pattern(true, true, true)]).unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.bold_width, BOLD_WIDTH);
        assert_eq!(text.italic_degree, ITALIC_DEGREE);
        assert!(text.underline);
        assert_eq!(text.font_path, "face.ttf");
        assert_eq!(
            Pattern::of(text),
            Pattern {
                bold: true,
                italic: true,
                underline: true
            }
        );
        session.apply(1, &[pattern(false, true, false)]).unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(
            (text.bold_width, text.italic_degree, text.underline),
            (0.0, ITALIC_DEGREE, false)
        );
        session.undo().unwrap();
        assert!(session.draft().materials.texts[0].underline);
    }

    #[test]
    fn a_pattern_already_on_keeps_its_own_value() {
        let session = open();
        let mut draft = session.draft().clone();
        draft.materials.texts[0].bold_width = 0.008;
        draft.materials.texts[0].italic_degree = 20;
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::SetTextPattern {
                    segment_id: "a".into(),
                    bold: true,
                    italic: true,
                    underline: true,
                    face: String::new(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!((text.bold_width, text.italic_degree), (0.008, 20));
    }

    /// A session with a title "Hello world" on clip `a`, and a caption
    /// on clip `said`.
    fn titled() -> Session {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("title"),
            content: "Hello world".to_owned(),
            ..MaterialText::default()
        });
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "A B".to_owned(),
            words: cutlass_model::WordColumns {
                text: vec!["A".to_owned(), "B".to_owned()],
                start_time: vec![0, 50],
                end_time: vec![50, 100],
                ..cutlass_model::WordColumns::default()
            },
            ..MaterialText::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "title", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "said",
            "caption",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        Session::open(draft)
    }

    fn range(clip: &str, start: usize, end: usize, bold: Option<bool>) -> Request {
        Request::SetTextRangePattern {
            segment_id: clip.into(),
            start,
            end,
            bold,
            italic: None,
            underline: None,
            face: "face.ttf".to_owned(),
        }
    }

    #[test]
    fn a_range_of_letters_is_made_bold_in_one_step_and_undone_in_one() {
        let mut session = titled();
        let plain = session.draft().clone();
        let clip = cutlass_model::SegmentId::new("a");
        let seen = |session: &Session, start: usize, end: usize| {
            super::text_range_pattern(session.draft(), &clip, (start, end)).unwrap()
        };
        assert!(!seen(&session, 6, 11).bold);
        session.apply(0, &[range("a", 6, 11, Some(true))]).unwrap();
        let text = &session.draft().materials.texts[0];
        // The title holds its words and the range, and takes the face.
        assert!(text.is_rich_text);
        assert_eq!(text.words().unwrap(), "Hello world");
        assert_eq!(text.font_path, "face.ttf");
        let rich = text.rich().unwrap();
        assert_eq!(rich.styles.len(), 1);
        assert_eq!(
            (rich.styles[0].range, rich.styles[0].bold),
            ([6, 11], Some(true))
        );
        // The whole title is not bold; its second word is.
        assert!(!super::Pattern::of(text).bold);
        assert!(seen(&session, 6, 11).bold);
        assert!(seen(&session, 7, 9).bold);
        assert!(!seen(&session, 0, 11).bold);
        // Italic on a part of it, and bold off again for one letter.
        session
            .apply(
                1,
                &[Request::SetTextRangePattern {
                    segment_id: "a".into(),
                    start: 8,
                    end: 11,
                    bold: None,
                    italic: Some(true),
                    underline: Some(true),
                    face: String::new(),
                }],
            )
            .unwrap();
        session.apply(2, &[range("a", 6, 7, Some(false))]).unwrap();
        let pattern = seen(&session, 8, 11);
        assert!(pattern.bold && pattern.italic && pattern.underline);
        assert!(!seen(&session, 6, 8).bold);
        assert!(seen(&session, 7, 8).bold && !seen(&session, 7, 8).italic);
        // Each was one step.
        session.undo().unwrap();
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft(), &plain);
        // Typing keeps a range on its letters.
        session.apply(6, &[range("a", 6, 11, Some(true))]).unwrap();
        session
            .apply(
                7,
                &[Request::SetTextContent {
                    segment_id: "a".into(),
                    content: "Oh, hello world!".to_owned(),
                }],
            )
            .unwrap();
        assert!(seen(&session, 10, 15).bold);
        assert!(!seen(&session, 0, 10).bold);
        assert!(!seen(&session, 9, 11).bold);
        // The mark typed straight after the bold word is bold with it.
        assert!(seen(&session, 15, 16).bold);
    }

    #[test]
    fn a_range_that_is_not_in_the_text_or_is_a_captions_is_refused() {
        let mut session = titled();
        let before = session.draft().clone();
        for request in [
            // Empty, backwards, and past the words.
            range("a", 3, 3, Some(true)),
            range("a", 5, 2, Some(true)),
            range("a", 0, 12, Some(true)),
            range("a", usize::MAX - 1, usize::MAX, Some(true)),
            // A caption's words are styled as one.
            range("said", 0, 1, Some(true)),
        ] {
            assert_eq!(
                session.apply(0, &[request]).unwrap_err(),
                EditError::TextRange
            );
            assert_eq!(session.draft(), &before);
        }
        assert!(
            session
                .apply(0, &[range("gone", 0, 1, Some(true))])
                .is_err()
        );
        assert_eq!(session.draft(), &before);
        // A locked row is refused like any other edit of it.
        let mut locked = before.clone();
        locked.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        let mut session = Session::open(locked.clone());
        assert!(session.apply(0, &[range("a", 0, 5, Some(true))]).is_err());
        assert_eq!(session.draft(), &locked);
    }

    fn paint(clip: &str, start: usize, end: usize, color: &str) -> Request {
        Request::SetTextRangeColor {
            segment_id: clip.into(),
            start,
            end,
            color: color.to_owned(),
            face: "face.ttf".to_owned(),
        }
    }

    #[test]
    fn a_range_of_letters_is_painted_in_one_step_and_given_back_in_one() {
        let mut session = titled();
        let plain = session.draft().clone();
        let clip = cutlass_model::SegmentId::new("a");
        let seen = |session: &Session, start: usize, end: usize| {
            super::text_range_color(session.draft(), &clip, (start, end)).unwrap()
        };
        assert_eq!(seen(&session, 6, 11), None);
        session.apply(0, &[paint("a", 6, 11, "#FF8000")]).unwrap();
        let text = &session.draft().materials.texts[0];
        assert!(text.is_rich_text);
        assert_eq!(text.words().unwrap(), "Hello world");
        assert_eq!(text.font_path, "face.ttf");
        assert_eq!(seen(&session, 6, 11).as_deref(), Some("#FF8000"));
        assert_eq!(seen(&session, 0, 11), None);
        // A pattern on part of it keeps its color.
        session.apply(1, &[range("a", 6, 8, Some(true))]).unwrap();
        assert_eq!(seen(&session, 6, 8).as_deref(), Some("#FF8000"));
        // An empty color gives the letters back the title's.
        session.apply(2, &[paint("a", 6, 11, "")]).unwrap();
        assert_eq!(seen(&session, 6, 11), None);
        assert!(
            super::text_range_pattern(session.draft(), &clip, (6, 8))
                .unwrap()
                .bold
        );
        // The title's color paints every range.
        session.apply(3, &[paint("a", 0, 5, "#00FF00")]).unwrap();
        session
            .apply(
                4,
                &[Request::SetTextColor {
                    segment_id: "a".into(),
                    color: "#0000FF".to_owned(),
                    face: String::new(),
                }],
            )
            .unwrap();
        assert_eq!(seen(&session, 0, 5).as_deref(), Some("#0000FF"));
        for _ in 0..5 {
            session.undo().unwrap();
        }
        assert_eq!(session.draft(), &plain);
        // The stored range survives a save and a read.
        session.apply(10, &[paint("a", 0, 5, "#123456")]).unwrap();
        let saved = serde_json::to_string(session.draft()).unwrap();
        let read: Draft = serde_json::from_str(&saved).unwrap();
        assert_eq!(
            super::text_range_color(&read, &clip, (0, 5))
                .unwrap()
                .as_deref(),
            Some("#123456")
        );
    }

    #[test]
    fn a_range_color_off_the_words_on_a_caption_or_unreadable_is_refused() {
        let mut session = titled();
        let before = session.draft().clone();
        for (request, error) in [
            (paint("a", 3, 3, "#FF0000"), EditError::TextRange),
            (paint("a", 5, 2, "#FF0000"), EditError::TextRange),
            (paint("a", 0, 12, "#FF0000"), EditError::TextRange),
            (paint("said", 0, 1, "#FF0000"), EditError::TextRange),
            (paint("a", 0, 5, "red"), EditError::TextColor),
            (paint("a", 0, 5, "#GG0000"), EditError::TextColor),
        ] {
            assert_eq!(session.apply(0, &[request]).unwrap_err(), error);
            assert_eq!(session.draft(), &before);
        }
        assert!(session.apply(0, &[paint("gone", 0, 1, "#FF0000")]).is_err());
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_pattern_on_a_missing_clip_leaves_the_draft() {
        let mut session = open();
        let before = session.draft().clone();
        let refused = session.apply(
            0,
            &[Request::SetTextPattern {
                segment_id: "gone".into(),
                bold: true,
                italic: false,
                underline: false,
                face: String::new(),
            }],
        );
        assert!(refused.is_err());
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn size_color_and_alignment_style_the_line_and_keep_the_words() {
        let mut session = open();
        session
            .apply(
                0,
                &[Request::SetTextSize {
                    segment_id: "a".into(),
                    size: 48.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.font_size, 48.0);
        assert_eq!(text.font_path, "face.ttf");
        assert_eq!(text.content, "A");
        assert_eq!(text.words.text, ["A"]);

        session
            .apply(
                1,
                &[Request::SetTextSize {
                    segment_id: "a".into(),
                    size: 64.0,
                    face: "other.ttf".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.texts[0].font_path, "face.ttf");
        assert_eq!(session.draft().materials.texts[0].font_size, 64.0);

        session
            .apply(
                2,
                &[Request::SetTextColor {
                    segment_id: "a".into(),
                    color: "  #ff0000 ".to_owned(),
                    face: "other.ttf".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.texts[0].text_color, "#ff0000");

        session
            .apply(
                3,
                &[Request::SetTextAlign {
                    segment_id: "a".into(),
                    alignment: 1,
                    face: "other.ttf".to_owned(),
                    line_width: 200.0,
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.alignment, 1);
        assert_eq!(text.line_max_width, 200.0);
        session
            .apply(
                4,
                &[Request::SetTextAlign {
                    segment_id: "a".into(),
                    alignment: 2,
                    face: "other.ttf".to_owned(),
                    line_width: 40.0,
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.texts[0].line_max_width, 200.0);
        // Down a column: the text turns vertical and the width is the
        // column's height; back across, it is the line's again.
        for (version, alignment, line_width, typesetting) in
            [(5, 4, 120.0, 1), (6, 3, 90.0, 1), (7, 0, 300.0, 0)]
        {
            session
                .apply(
                    version,
                    &[Request::SetTextAlign {
                        segment_id: "a".into(),
                        alignment,
                        face: "other.ttf".to_owned(),
                        line_width,
                    }],
                )
                .unwrap();
            let text = &session.draft().materials.texts[0];
            assert_eq!((text.alignment, text.typesetting), (alignment, typesetting));
        }
        assert_eq!(session.draft().materials.texts[0].line_max_width, 300.0);
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].line_max_width, 120.0);
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].alignment, 1);
        assert_eq!(session.draft().materials.texts[0].typesetting, 0);
        assert_eq!(session.draft().materials.texts[0].words.text, ["A"]);
    }

    #[test]
    fn a_bad_style_a_picture_and_a_locked_lane_leave_the_line() {
        let mut session = open();
        let before = session.draft().clone();
        let error = session
            .apply(
                0,
                &[Request::SetTextSize {
                    segment_id: "a".into(),
                    size: 0.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::TextSize);
        let error = session
            .apply(
                0,
                &[Request::SetTextColor {
                    segment_id: "a".into(),
                    color: "#gg0000".to_owned(),
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::TextColor);
        let error = session
            .apply(
                0,
                &[Request::SetTextAlign {
                    segment_id: "a".into(),
                    alignment: 9,
                    face: "face.ttf".to_owned(),
                    line_width: 10.0,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::TextAlign);
        assert_eq!(session.draft(), &before);

        let mut picture = Draft::empty("D");
        picture.tracks[0].id = TrackId::new("main");
        picture.materials.videos.push(MaterialVideo::new("picture"));
        picture.tracks[0]
            .segments
            .push(Segment::new("a", "picture", TimeRange::new(0, 1_000_000)));
        let mut session = Session::open(picture);
        let error = session
            .apply(
                0,
                &[Request::SetTextSize {
                    segment_id: "a".into(),
                    size: 32.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::NotText);

        let mut session = open();
        session
            .apply(
                0,
                &[Request::SetTrackAttribute {
                    track_id: TrackId::new("main"),
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let error = session
            .apply(
                1,
                &[Request::SetTextSize {
                    segment_id: "a".into(),
                    size: 32.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft().materials.texts[0].font_size, 0.0);
    }

    #[test]
    fn a_hero_word_takes_a_size_up_to_2048_and_no_more() {
        let mut session = open();
        let size = |size: f64| Request::SetTextSize {
            segment_id: "a".into(),
            size,
            face: "face.ttf".to_owned(),
        };
        session.apply(0, &[size(1_200.0)]).unwrap();
        assert_eq!(session.draft().materials.texts[0].font_size, 1_200.0);
        let before = session.draft().clone();
        let error = session.apply(1, &[size(2_049.0)]).unwrap_err();
        assert_eq!(error, EditError::TextSize);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn spacing_opens_the_gaps_and_a_closed_line_is_refused() {
        let mut session = open();
        session
            .apply(
                0,
                &[Request::SetLetterSpacing {
                    segment_id: "a".into(),
                    spacing: 1.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.letter_spacing, 1.0);
        assert_eq!(text.line_spacing, 0.0);
        assert_eq!(text.font_path, "face.ttf");
        assert_eq!(text.font_size, 0.0);
        assert_eq!(text.words.text, ["A"]);

        session
            .apply(
                1,
                &[Request::SetLineSpacing {
                    segment_id: "a".into(),
                    spacing: 0.5,
                    face: "other.ttf".to_owned(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.line_spacing, 0.5);
        assert_eq!(text.letter_spacing, 1.0);
        assert_eq!(text.font_path, "face.ttf");
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].line_spacing, 0.0);
        assert_eq!(session.draft().materials.texts[0].letter_spacing, 1.0);

        let before = session.draft().clone();
        let error = session
            .apply(
                3,
                &[Request::SetLetterSpacing {
                    segment_id: "a".into(),
                    spacing: 4.1,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LetterSpacing);
        let error = session
            .apply(
                3,
                &[Request::SetLineSpacing {
                    segment_id: "a".into(),
                    spacing: -1.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LineSpacing);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_line_width_wraps_and_zero_keeps_one_line() {
        let mut session = open();
        session
            .apply(
                0,
                &[Request::SetLineWidth {
                    segment_id: "a".into(),
                    width: 40.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.line_max_width, 40.0);
        assert_eq!(text.alignment, 0);
        assert_eq!(text.font_path, "face.ttf");
        assert_eq!(text.font_size, 0.0);
        assert_eq!(text.content, "A");
        assert_eq!(text.words.text, ["A"]);

        session
            .apply(
                1,
                &[Request::SetLineWidth {
                    segment_id: "a".into(),
                    width: 0.0,
                    face: "other.ttf".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.texts[0].line_max_width, 0.0);
        assert_eq!(session.draft().materials.texts[0].font_path, "face.ttf");
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].line_max_width, 40.0);

        let before = session.draft().clone();
        let error = session
            .apply(
                3,
                &[Request::SetLineWidth {
                    segment_id: "a".into(),
                    width: -1.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LineWidth);
        let error = session
            .apply(
                3,
                &[Request::SetLineWidth {
                    segment_id: "a".into(),
                    width: 8_193.0,
                    face: "face.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LineWidth);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_face_name_stays_on_the_text_and_a_path_is_refused() {
        let mut session = open();
        session
            .apply(
                0,
                &[Request::SetTextFont {
                    segment_id: "a".into(),
                    face: "  sample.ttf  ".to_owned(),
                }],
            )
            .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(text.font_path, "sample.ttf");
        assert_eq!(text.font_size, 0.0);
        assert_eq!(text.content, "A");
        assert_eq!(text.words.text, ["A"]);
        session.undo().unwrap();
        assert_eq!(session.draft().materials.texts[0].font_path, "");

        let before = session.draft().clone();
        for face in ["", "faces/sample.ttf", "faces\\sample.ttf"] {
            let error = session
                .apply(
                    2,
                    &[Request::SetTextFont {
                        segment_id: "a".into(),
                        face: face.to_owned(),
                    }],
                )
                .unwrap_err();
            assert_eq!(error, EditError::TextFont);
        }
        assert_eq!(session.draft(), &before);

        let lane = session.draft().tracks[0].id.clone();
        session
            .apply(
                2,
                &[Request::SetTrackAttribute {
                    track_id: lane,
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let error = session
            .apply(
                3,
                &[Request::SetTextFont {
                    segment_id: "a".into(),
                    face: "sample.ttf".to_owned(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft().materials.texts[0].font_path, "");
    }

    #[test]
    fn a_faces_axes_stay_on_the_text_until_its_face_changes() {
        let mut session = open();
        let font = |face: &str| Request::SetTextFont {
            segment_id: "a".into(),
            face: face.to_owned(),
        };
        let axes = |axes: &str| Request::SetTextFontAxes {
            segment_id: "a".into(),
            axes: axes.to_owned(),
        };
        let apply = |session: &mut Session, request: Request| {
            let revision = session.revision();
            session.apply(revision, &[request])
        };
        apply(&mut session, font("vary.ttf")).unwrap();
        // Written tidily, each value to a hundredth.
        apply(&mut session, axes(" wght=650 , wdth = 80.004 ")).unwrap();
        let stored = |session: &Session| session.draft().materials.texts[0].font_variations.clone();
        assert_eq!(stored(&session), "wght=650,wdth=80");
        // One undo takes the setting off, and a redo of the face alone
        // leaves it off.
        session.undo().unwrap();
        assert_eq!(stored(&session), "");
        apply(&mut session, axes("wght=650,wdth=80")).unwrap();
        // The same face again keeps it; another face has other axes.
        apply(&mut session, font("vary.ttf")).unwrap();
        assert_eq!(stored(&session), "wght=650,wdth=80");
        apply(&mut session, font("other.ttf")).unwrap();
        assert_eq!(stored(&session), "");
        // Nothing takes the setting off.
        apply(&mut session, axes("slnt=-8")).unwrap();
        apply(&mut session, axes("")).unwrap();
        assert_eq!(stored(&session), "");
        // What is not tags and numbers is refused, and so are more axes
        // than a face is set along, and the draft is left as it was.
        apply(&mut session, axes("wght=700")).unwrap();
        let before = session.draft().clone();
        let many = "wght=1,".repeat(17);
        let long = format!("wght={}", "1".repeat(300));
        for bad in [
            "wght",
            "wg=4",
            "wght=heavy",
            "wght=1,,x",
            "wght=inf",
            many.as_str(),
            long.as_str(),
        ] {
            assert_eq!(
                apply(&mut session, axes(bad)).unwrap_err(),
                EditError::TextFontAxes,
                "{bad}"
            );
        }
        assert_eq!(session.draft(), &before);
        // A clip that is no text has no face to set.
        assert!(
            apply(
                &mut session,
                Request::SetTextFontAxes {
                    segment_id: "missing".into(),
                    axes: "wght=700".to_owned(),
                }
            )
            .is_err()
        );
    }

    #[test]
    fn font_features_are_stored_tidily_and_what_does_not_read_is_refused() {
        let mut session = open();
        let features = |features: &str| Request::SetTextFontFeatures {
            segment_id: "a".into(),
            features: features.to_owned(),
        };
        let apply = |session: &mut Session, request: Request| {
            let revision = session.revision();
            session.apply(revision, &[request])
        };
        let stored = |session: &Session| session.draft().materials.texts[0].font_features.clone();
        apply(&mut session, features(" tnum = 1 , liga=0 ")).unwrap();
        assert_eq!(stored(&session), "tnum=1,liga=0");
        // A face change keeps them: they are not the face's.
        apply(
            &mut session,
            Request::SetTextFont {
                segment_id: "a".into(),
                face: "other.ttf".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(stored(&session), "tnum=1,liga=0");
        // One undo each, and empty takes them off.
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(stored(&session), "");
        apply(&mut session, features("tnum=1")).unwrap();
        apply(&mut session, features("")).unwrap();
        assert_eq!(stored(&session), "");
        apply(&mut session, features("tnum=1")).unwrap();
        let before = session.draft().clone();
        let many = (0..17)
            .map(|at| format!("ss{at:02}=1"))
            .collect::<Vec<_>>()
            .join(",");
        for bad in [
            "tnum",
            "tn=1",
            "tnum=2",
            "tnum=on",
            "tnum=1,,x",
            "tnum=1,tnum=0",
            many.as_str(),
        ] {
            assert_eq!(
                apply(&mut session, features(bad)).unwrap_err(),
                EditError::TextFontFeatures,
                "{bad}"
            );
        }
        assert_eq!(session.draft(), &before);
        assert!(
            apply(
                &mut session,
                Request::SetTextFontFeatures {
                    segment_id: "missing".into(),
                    features: "tnum=1".to_owned(),
                }
            )
            .is_err()
        );
        assert_eq!(session.draft(), &before);
    }

    fn add(track: &str, segment: &str, start: i64, content: &str, face: &str) -> Request {
        Request::AddText {
            track_id: TrackId::new(track),
            segment_id: cutlass_model::SegmentId::new(segment),
            material_id: MaterialId::new(format!("m-{segment}")),
            start: cutlass_model::Micros(start),
            duration: cutlass_model::Micros(2_000_000),
            content: content.to_owned(),
            face: face.to_owned(),
        }
    }

    #[test]
    fn a_new_text_clip_gets_its_row_its_words_and_its_face_in_one_step() {
        let mut session = open();
        session
            .apply(0, &[add("t1", "hello", 500_000, "Hello", "Arial.ttf")])
            .unwrap();
        assert_eq!(session.revision(), 1);
        let draft = session.draft();
        let row = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "t1")
            .unwrap();
        assert_eq!(row.kind, cutlass_model::TrackType::Text);
        assert_eq!(row.segments[0].target, TimeRange::new(500_000, 2_000_000));
        let text = draft
            .materials
            .texts
            .iter()
            .find(|text| text.id.as_str() == "m-hello")
            .unwrap();
        assert_eq!(text.content, "Hello");
        assert_eq!(text.font_path, "Arial.ttf");
        assert_eq!(text.font_size, super::NEW_TEXT_SIZE);

        // A second clip goes on the same row after the first.
        session
            .apply(1, &[add("t1", "later", 2_500_000, "Later", "Arial.ttf")])
            .unwrap();
        session.undo().unwrap();
        session.undo().unwrap();
        assert!(
            session
                .draft()
                .tracks
                .iter()
                .all(|track| track.id.as_str() != "t1")
        );
        assert_eq!(session.draft().materials.texts.len(), 1);
    }

    #[test]
    fn a_bad_new_text_clip_changes_nothing() {
        let mut session = open();
        let before = session.draft().clone();
        for (request, expected) in [
            (add("t1", "x", 0, "  ", "Arial.ttf"), EditError::TextEmpty),
            (add("t1", "x", 0, "Hi", ""), EditError::TextFont),
            (add("t1", "x", 0, "Hi", "../evil.ttf"), EditError::TextFont),
            (
                add("main", "x", 0, "Hi", "Arial.ttf"),
                EditError::RowKind {
                    row: "video",
                    wants: "text",
                },
            ),
            (
                add("t1", "a", 0, "Hi", "Arial.ttf"),
                EditError::duplicate_segment("a"),
            ),
        ] {
            assert_eq!(session.apply(0, &[request]).unwrap_err(), expected);
            assert_eq!(session.draft(), &before);
        }
        session
            .apply(0, &[add("t1", "x", 0, "Hi", "Arial.ttf")])
            .unwrap();
        let overlap = add("t1", "y", 1_000_000, "Hi", "Arial.ttf");
        let after = session.draft().clone();
        assert!(matches!(
            session.apply(1, &[overlap]).unwrap_err(),
            EditError::Overlap { clip, .. } if clip.as_str() == "x"
        ));
        assert_eq!(session.draft(), &after);
    }

    #[test]
    fn a_caption_template_is_recorded_and_taken_off() {
        use cutlass_model::{MaterialText, Segment, TimeRange};

        let mut draft = Draft::empty("D");
        draft.materials.texts.push(MaterialText::new("words"));
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "words", TimeRange::new(0, 1_000_000)));
        crate::edit::text::set_caption_template(
            &mut draft,
            &"a".into(),
            "cutlass-caption-pop",
            "Pop up",
        )
        .unwrap();
        let info = draft.materials.texts[0]
            .caption_template_info
            .get()
            .unwrap();
        assert_eq!(
            (info.resource_id.as_str(), info.resource_name.as_str()),
            ("cutlass-caption-pop", "Pop up")
        );
        crate::edit::text::set_caption_template(&mut draft, &"a".into(), "", "").unwrap();
        assert!(draft.materials.texts[0].caption_template_info.is_absent());
        assert!(
            crate::edit::text::set_caption_template(&mut draft, &"nobody".into(), "x", "x")
                .is_err()
        );
    }

    #[test]
    fn a_title_is_typed_with_a_caret_and_typing_comes_off() {
        let mut session = titled();
        let typing = |on: bool, rate: f64, caret: bool, width: Option<f64>, blink: f64| {
            Request::SetTextTyping {
                segment_id: "a".into(),
                on,
                rate,
                duration: 0,
                delay: 250_000,
                caret,
                caret_color: "#FF8800".to_owned(),
                caret_width: width,
                caret_blink: blink,
            }
        };
        let before = session.draft().clone();
        session
            .apply(0, &[typing(true, 12.0, true, None, 2.0)])
            .unwrap();
        let typed = session.draft().materials.texts[0].typing.clone().unwrap();
        assert_eq!(
            (typed.rate, typed.duration, typed.delay),
            (12.0, 0, 250_000)
        );
        let caret = typed.caret.unwrap();
        assert_eq!(
            (caret.color.as_str(), caret.width, caret.blink),
            ("#FF8800", cutlass_model::CARET_WIDTH, 2.0)
        );
        // Without a caret, then off.
        session
            .apply(1, &[typing(true, 0.0, false, None, 0.0)])
            .unwrap();
        let typed = session.draft().materials.texts[0].typing.clone().unwrap();
        assert!(typed.caret.is_none());
        session
            .apply(2, &[typing(false, 0.0, false, None, 0.0)])
            .unwrap();
        assert!(session.draft().materials.texts[0].typing.is_none());
        for _ in 0..3 {
            session.undo().unwrap();
        }
        assert_eq!(session.draft(), &before);
        // Refused, the draft kept: a rate, width or blink out of range, a
        // bad caret color, a caption, a missing clip.
        session
            .apply(6, &[typing(true, 10.0, true, Some(0.1), 1.0)])
            .unwrap();
        let typed = session.draft().clone();
        let mut bad_color = typing(true, 10.0, true, None, 0.0);
        if let Request::SetTextTyping { caret_color, .. } = &mut bad_color {
            "orange".clone_into(caret_color);
        }
        let mut caption = typing(true, 10.0, false, None, 0.0);
        if let Request::SetTextTyping { segment_id, .. } = &mut caption {
            *segment_id = "said".into();
        }
        let mut late = typing(true, 10.0, false, None, 0.0);
        if let Request::SetTextTyping { delay, .. } = &mut late {
            *delay = -1;
        }
        for (request, error) in [
            (typing(true, -1.0, false, None, 0.0), EditError::TextStyle),
            (
                typing(true, 1_001.0, false, None, 0.0),
                EditError::TextStyle,
            ),
            (
                typing(true, f64::NAN, false, None, 0.0),
                EditError::TextStyle,
            ),
            (
                typing(true, 10.0, true, Some(0.0), 0.0),
                EditError::TextStyle,
            ),
            (
                typing(true, 10.0, true, Some(0.6), 0.0),
                EditError::TextStyle,
            ),
            (typing(true, 10.0, true, None, 11.0), EditError::TextStyle),
            (bad_color, EditError::TextColor),
            (caption, EditError::TextStyle),
            (late, EditError::TextStyle),
        ] {
            assert_eq!(session.apply(7, &[request]).unwrap_err(), error);
            assert_eq!(session.draft(), &typed);
        }
        let mut missing = typing(false, 0.0, false, None, 0.0);
        if let Request::SetTextTyping { segment_id, .. } = &mut missing {
            *segment_id = "gone".into();
        }
        assert!(session.apply(7, &[missing]).is_err());
        assert_eq!(session.draft(), &typed);
        // Fields typing kept beyond these stay when it is set again, and
        // the draft round trips.
        let mut draft = session.draft().clone();
        if let Some(typing) = draft.materials.texts[0].typing.as_mut() {
            typing
                .rest
                .insert("later".to_owned(), serde_json::Value::Bool(true));
        }
        let mut session = Session::open(draft);
        session
            .apply(0, &[typing(true, 4.0, true, None, 0.0)])
            .unwrap();
        let typed = session.draft().materials.texts[0].typing.clone().unwrap();
        assert_eq!(
            typed.rest.get("later"),
            Some(&serde_json::Value::Bool(true))
        );
        let json = serde_json::to_string(session.draft()).unwrap();
        let back: Draft = serde_json::from_str(&json).unwrap();
        assert_eq!(&back, session.draft());
        // Read from JSON, left-out fields type over the clip with no caret.
        let read: Request =
            serde_json::from_str(r#"{"op":"set_text_typing","segment_id":"a","on":true}"#).unwrap();
        assert_eq!(
            read,
            Request::SetTextTyping {
                segment_id: "a".into(),
                on: true,
                rate: 0.0,
                duration: 0,
                delay: 0,
                caret: false,
                caret_color: String::new(),
                caret_width: None,
                caret_blink: 0.0,
            }
        );
    }
}
