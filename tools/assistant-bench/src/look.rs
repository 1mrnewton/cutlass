//! Reading a draft the way a case checks it: as the project file stores
//! it, so a check holds whichever requests the model used to get there.

use cutlass_model::Draft;
use serde_json::Value;

/// One second, in the draft's microseconds.
pub const SECOND: i64 = 1_000_000;

/// A draft, read as the project file stores it.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    value: Value,
}

/// One clip, with the lane it is on.
#[derive(Clone, Copy, Debug)]
pub struct Clip<'a> {
    pub track: &'a Value,
    pub segment: &'a Value,
}

impl<'a> Clip<'a> {
    #[must_use]
    pub fn id(&self) -> &'a str {
        self.segment["id"].as_str().unwrap_or_default()
    }

    #[must_use]
    pub fn material(&self) -> &'a str {
        self.segment["material_id"].as_str().unwrap_or_default()
    }

    #[must_use]
    pub fn track_id(&self) -> &'a str {
        self.track["id"].as_str().unwrap_or_default()
    }

    /// `video`, `audio`, `text`, `sticker`, `effect`, `filter`, `adjust`.
    #[must_use]
    pub fn kind(&self) -> &'a str {
        self.track["type"].as_str().unwrap_or_default()
    }

    #[must_use]
    pub fn start(&self) -> i64 {
        self.segment["target_timerange"]["start"]
            .as_i64()
            .unwrap_or_default()
    }

    #[must_use]
    pub fn duration(&self) -> i64 {
        self.segment["target_timerange"]["duration"]
            .as_i64()
            .unwrap_or_default()
    }

    #[must_use]
    pub fn end(&self) -> i64 {
        self.start().saturating_add(self.duration())
    }

    /// Where in its media the clip starts, in microseconds.
    #[must_use]
    pub fn source_start(&self) -> i64 {
        self.segment["source_timerange"]["start"]
            .as_i64()
            .unwrap_or_default()
    }

    #[must_use]
    pub fn number(&self, key: &str) -> f64 {
        self.segment[key].as_f64().unwrap_or_default()
    }

    /// The picture's place: x and y as fractions of half the canvas.
    #[must_use]
    pub fn position(&self) -> (f64, f64) {
        let at = &self.segment["clip"]["transform"];
        (
            at["x"].as_f64().unwrap_or_default(),
            at["y"].as_f64().unwrap_or_default(),
        )
    }

    #[must_use]
    pub fn scale(&self) -> f64 {
        self.segment["clip"]["scale"]["x"].as_f64().unwrap_or(1.0)
    }

    /// The materials it carries beside its own: a fade, a transition, a
    /// colour slider.
    #[must_use]
    pub fn extras(&self) -> Vec<&'a str> {
        self.segment["extra_material_refs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect()
    }

    /// The values keyed on `property`, such as `KFTypeScaleX`, as
    /// `(offset, value)` in time order.
    #[must_use]
    pub fn keys(&self, property: &str) -> Vec<(i64, f64)> {
        let mut keys: Vec<(i64, f64)> = self.segment["common_keyframes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|group| group["property_type"] == property)
            .flat_map(|group| group["keyframe_list"].as_array().into_iter().flatten())
            .filter_map(|key| {
                Some((
                    key["time_offset"].as_i64()?,
                    key["values"].as_array()?.first()?.as_f64()?,
                ))
            })
            .collect();
        keys.sort_by_key(|key| key.0);
        keys
    }

    /// Whether the clip plays across all of `[start, end)` within `slack`.
    #[must_use]
    pub fn spans(&self, start: i64, end: i64, slack: i64) -> bool {
        self.start() <= start + slack && self.end() >= end - slack
    }
}

impl Look {
    #[must_use]
    pub fn new(draft: &Draft) -> Self {
        Self {
            value: serde_json::to_value(draft).unwrap_or_default(),
        }
    }

    /// Every clip, lane by lane from the top row.
    #[must_use]
    pub fn clips(&self) -> Vec<Clip<'_>> {
        self.value["tracks"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|track| {
                track["segments"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(move |segment| Clip { track, segment })
            })
            .collect()
    }

    #[must_use]
    pub fn clip(&self, id: &str) -> Option<Clip<'_>> {
        self.clips().into_iter().find(|clip| clip.id() == id)
    }

    /// The clips on the main track, in time order.
    #[must_use]
    pub fn main(&self) -> Vec<Clip<'_>> {
        let mut main: Vec<Clip<'_>> = self
            .clips()
            .into_iter()
            .filter(|clip| clip.track_id() == "main")
            .collect();
        main.sort_by_key(Clip::start);
        main
    }

    /// The clips playing `material`, in time order.
    #[must_use]
    pub fn playing(&self, material: &str) -> Vec<Clip<'_>> {
        let mut found: Vec<Clip<'_>> = self
            .clips()
            .into_iter()
            .filter(|clip| clip.material() == material)
            .collect();
        found.sort_by_key(Clip::start);
        found
    }

    /// The clips that are not in `before`.
    #[must_use]
    pub fn added<'a>(&'a self, before: &Look) -> Vec<Clip<'a>> {
        self.clips()
            .into_iter()
            .filter(|clip| before.clip(clip.id()).is_none())
            .collect()
    }

    /// The record `id` in the library, from whichever list holds it.
    #[must_use]
    pub fn material(&self, id: &str) -> Option<&Value> {
        self.value["materials"]
            .as_object()?
            .values()
            .filter_map(Value::as_array)
            .flatten()
            .find(|item| item["id"] == id)
    }

    /// What a text clip says.
    #[must_use]
    pub fn text(&self, clip: &Clip<'_>) -> String {
        self.material(clip.material())
            .and_then(|text| text["content"].as_str())
            .unwrap_or_default()
            .to_owned()
    }

    /// The text clips whose words contain `words`, ignoring case.
    #[must_use]
    pub fn saying(&self, words: &str) -> Vec<Clip<'_>> {
        let words = words.to_lowercase();
        self.clips()
            .into_iter()
            .filter(|clip| clip.kind() == "text" && self.text(clip).to_lowercase().contains(&words))
            .collect()
    }

    /// The `effect_id` of what an effect or filter clip draws.
    #[must_use]
    pub fn effect_id(&self, clip: &Clip<'_>) -> String {
        self.material(clip.material())
            .and_then(|effect| effect["effect_id"].as_str())
            .unwrap_or_default()
            .to_owned()
    }

    /// The materials of `clip`'s extras that are of `kind`, such as
    /// `saturation` or `transition`.
    #[must_use]
    pub fn extras_of(&self, clip: &Clip<'_>, kind: &str) -> Vec<&Value> {
        clip.extras()
            .into_iter()
            .filter_map(|id| self.material(id))
            .filter(|material| material["type"] == kind)
            .collect()
    }

    #[must_use]
    pub fn name(&self) -> &str {
        self.value["name"].as_str().unwrap_or_default()
    }

    #[must_use]
    pub fn fps(&self) -> f64 {
        self.value["fps"].as_f64().unwrap_or_default()
    }

    /// The canvas width and height in pixels.
    #[must_use]
    pub fn canvas(&self) -> (i64, i64) {
        let canvas = &self.value["canvas_config"];
        (
            canvas["width"].as_i64().unwrap_or_default(),
            canvas["height"].as_i64().unwrap_or_default(),
        )
    }

    #[must_use]
    pub fn background(&self) -> String {
        self.value["canvas_config"]["background"]
            .as_str()
            .unwrap_or_default()
            .to_lowercase()
    }

    /// A lane's flags: 1 mute, 2 hide, 4 lock, 8 solo.
    #[must_use]
    pub fn track_flags(&self, id: &str) -> i64 {
        self.value["tracks"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|track| track["id"] == id)
            .and_then(|track| track["attribute"].as_i64())
            .unwrap_or_default()
    }
}

/// The red, green and blue of `#rrggbb`, `rrggbb` or `0xAARRGGBB`.
#[must_use]
pub fn rgb(color: &str) -> Option<(u8, u8, u8)> {
    let hex = color
        .trim()
        .trim_start_matches('#')
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    let hex = match hex.len() {
        6 => hex,
        8 => hex.get(2..)?,
        _ => return None,
    };
    let channel = |at: usize| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok();
    Some((channel(0)?, channel(2)?, channel(4)?))
}

/// Words lowered, without the marks around them, for comparing what was
/// said with what a caption shows.
#[must_use]
pub fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|letter: char| !letter.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Look, rgb, words};
    use crate::fixture::Project;

    #[test]
    fn colours_read_in_the_forms_the_draft_stores() {
        assert_eq!(rgb("#ffcc00"), Some((255, 204, 0)));
        assert_eq!(rgb("FFCC00"), Some((255, 204, 0)));
        assert_eq!(rgb("0xFF000000"), Some((0, 0, 0)));
        assert_eq!(rgb(""), None);
        assert_eq!(rgb("#fc0"), None);
        assert_eq!(rgb("#gggggg"), None);
    }

    #[test]
    fn words_drop_case_and_marks() {
        assert_eq!(
            words("Hi, everyone! Jollof-rice."),
            ["hi", "everyone", "jollof-rice"]
        );
        assert!(words(" ... ").is_empty());
    }

    #[test]
    fn the_trip_reads_as_built() {
        let look = Look::new(Project::Trip.session().draft());
        let main: Vec<&str> = look.main().iter().map(|clip| clip.id()).collect();
        assert_eq!(main, ["seg-1", "seg-2", "seg-3"]);
        let market = look.clip("seg-2").unwrap();
        assert_eq!(
            (market.start(), market.end(), market.source_start()),
            (6_000_000, 14_000_000, 2_000_000)
        );
        assert_eq!(market.kind(), "video");
        let title = look.clip("seg-5").unwrap();
        assert_eq!(look.text(&title), "Summer trip");
        assert_eq!(look.saying("summer").len(), 1);
        assert_eq!(look.playing("mat-5").len(), 1);
        assert_eq!(look.canvas(), (1920, 1080));
        assert_eq!(look.main().last().unwrap().end(), 20_000_000);
        assert!(look.material("mat-4").is_some());
        assert!(look.material("nothing").is_none());
        assert!(look.added(&look).is_empty());
    }
}
