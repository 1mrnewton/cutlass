//! How `draft.query` writes a multi-camera clip: which angle a cut shows,
//! and the angles there are to cut to.

use cutlass_model::{AngleRow, Draft, Micros, Multicam, Segment, segment_speed_curve};
use serde_json::Value;

/// The most angles one clip's view lists, and the most clips of each.
const ANGLES_LIMIT: usize = 64;
const SPANS_LIMIT: usize = 6;

/// The multi-camera material `segment` plays, with what is inside.
fn multicam<'a>(draft: &'a Draft, segment: &Segment) -> Option<(&'a Multicam, &'a Draft)> {
    let material = draft
        .materials
        .drafts
        .iter()
        .find(|material| material.id == segment.material_id)?;
    Some((material.multicam.as_ref()?, material.draft.as_deref()?))
}

/// `[angle=close]` after a multi-camera cut in a list of clips, and
/// nothing after any other clip.
pub(crate) fn angle_mark(draft: &Draft, segment: &Segment) -> Option<String> {
    let (multicam, inside) = multicam(draft, segment)?;
    let shown = multicam.shown(inside, segment.angle.as_deref());
    Some(shown.map_or_else(|| "none".to_owned(), |angle| written(&angle.id)))
}

/// One line for what a multi-camera cut shows and sounds, then one for
/// each angle. Empty for any other clip.
pub(crate) fn angle_lines(draft: &Draft, segment: &Segment) -> Vec<String> {
    let Some((multicam, inside)) = multicam(draft, segment) else {
        return Vec::new();
    };
    let angle = segment.angle.as_deref();
    let shown = multicam.shown(inside, angle);
    let heard = multicam.heard(inside, angle);
    let word =
        |angle: Option<&cutlass_model::Angle>| angle.map_or("none".to_owned(), |a| written(&a.id));
    let rows = multicam.rows_played(inside);
    let mut lines = vec![format!(
        "multicam shows={} sound={} follow={} angles={}",
        word(shown),
        word(heard),
        multicam.follow,
        rows.len()
    )];
    let clock = Clock::of(draft, segment);
    lines.extend(
        rows.iter()
            .take(ANGLES_LIMIT)
            .map(|row| angle_line(row, clock.as_ref())),
    );
    if rows.len() > ANGLES_LIMIT {
        lines.push(format!("and {} more angles", rows.len() - ANGLES_LIMIT));
    }
    lines
}

/// The record of a multi-camera material without the draft inside, which
/// the angle lines say in brief.
pub(crate) fn without_inside(pool: &str, record: &Value) -> Option<Value> {
    if pool != "drafts" || record.get("cutlass_multicam").is_none() {
        return None;
    }
    let mut record = record.clone();
    let fields = record.as_object_mut()?;
    fields.remove("draft")?;
    fields.remove("cutlass_multicam");
    Some(record)
}

fn angle_line(row: &AngleRow<'_>, clock: Option<&Clock>) -> String {
    let angle = row.angle;
    let has = match (row.picture, row.sound) {
        (true, true) => "picture+sound",
        (true, false) => "picture",
        (false, true) => "sound",
        (false, false) => "nothing",
    };
    let mut line = format!(
        "angle={} name={} has={has}",
        written(&angle.id),
        Value::from(angle.name.as_str())
    );
    if row.turned_down {
        line.push_str(" volume=0");
    }
    let clips = &row.row.segments;
    let mut spans: Vec<String> = clips
        .iter()
        .take(SPANS_LIMIT)
        .map(|clip| {
            let (start, length) = (clip.target.start, clip.target.duration);
            let (start, length) = clock.map_or((start.0, length.0), |clock| {
                (clock.timeline(start), clock.length(length))
            });
            format!("{start}+{length}")
        })
        .collect();
    if clips.len() > SPANS_LIMIT {
        spans.push(format!("and {} more", clips.len() - SPANS_LIMIT));
    }
    // A cut that is sped along a curve or reversed has no plain times.
    let word = if clock.is_some() { "plays" } else { "inside" };
    line.push_str(&format!(" {word}={}", spans.join(",")));
    if !angle.sync.is_empty() {
        line.push_str(&format!(" lined_up_by={}", written(&angle.sync)));
    }
    if let Some(confidence) = angle.confidence {
        line.push_str(&format!(" confidence={confidence:.2}"));
    }
    if let Some(drift) = angle.drift_ppm {
        line.push_str(&format!(" drift_ppm={drift:.1}"));
    }
    line
}

/// `text` as it is when it is one plain word, else as a JSON string, so a
/// strange id cannot be read as another field.
fn written(text: &str) -> String {
    let plain = |letter: char| letter.is_ascii_alphanumeric() || "-_.:".contains(letter);
    if !text.is_empty() && text.chars().all(plain) {
        text.to_owned()
    } else {
        Value::from(text).to_string()
    }
}

/// From the time inside a clip to the timeline, for a clip played forwards
/// at one speed.
struct Clock {
    start: i64,
    source: i64,
    speed: f64,
}

impl Clock {
    fn of(draft: &Draft, segment: &Segment) -> Option<Self> {
        let speed = segment.speed;
        let steady = speed.is_finite() && speed > 0.0;
        if segment.reverse
            || !steady
            || segment_speed_curve(&draft.materials.speeds, segment).is_some()
        {
            return None;
        }
        Some(Self {
            start: segment.target.start.0,
            source: segment
                .source_range
                .as_ref()
                .map_or(0, |range| range.start.0),
            speed,
        })
    }

    fn timeline(&self, inside: Micros) -> i64 {
        let along = inside.0.saturating_sub(self.source);
        self.start.saturating_add(self.length(Micros(along)))
    }

    fn length(&self, inside: Micros) -> i64 {
        if self.speed == 1.0 {
            return inside.0;
        }
        (inside.0 as f64 / self.speed).round() as i64
    }
}
