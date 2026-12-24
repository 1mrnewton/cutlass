//! Looks the user saves from a title or caption with "Save as preset", and
//! the requests that give another text that look. Every shell keeps the
//! same file, under the Cutlass folder's `Presets`.

use std::path::PathBuf;

use cutlass_model::{Draft, MaterialId, MaterialRef, Segment, SegmentId};
use cutlass_session::{Request, TextPattern};
use serde_json::{Map, Value, json};

use crate::inspector::text_look;

/// A saved look: the face, size, color, pattern, alignment and spacing,
/// and the outline, shadow, box, glow and curve. The words are not part
/// of it. A part kept only since presets first were is `None` in a file
/// saved before it, and a text given that look keeps its own.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedLook {
    pub name: String,
    pub font_path: String,
    pub font_size: f64,
    pub color: String,
    pub pattern: TextPattern,
    pub alignment: i32,
    pub letter_spacing: f64,
    pub line_spacing: f64,
    /// Empty when off.
    pub outline_color: String,
    pub outline_width: f64,
    /// Empty when off.
    pub shadow_color: String,
    pub shadow_distance: f64,
    pub shadow_angle: f64,
    pub shadow_blur: f64,
    /// Empty when off.
    pub background_color: String,
    pub background_alpha: f64,
    pub background_round: f64,
    pub shadow_alpha: Option<f64>,
    pub background_box: Option<SavedBox>,
    pub glow: Option<SavedGlow>,
    /// Whether the lines bend, and by how many degrees of arc.
    pub curve: Option<(bool, f64)>,
    /// How far the letters lean, in degrees right of upright.
    pub slant: Option<f64>,
}

/// How a saved look lays its box out: one for each line or one for all,
/// the room around the letters across and down, and how far right and up
/// it sits, in ems.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedBox {
    pub lines: bool,
    pub room: [f64; 2],
    pub offset: [f64; 2],
}

/// A saved look's glow: its color, empty when off, intensity and range,
/// its rays and their lean right and up in degrees, and whether it is
/// even round thin letters.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedGlow {
    pub color: String,
    pub strength: f64,
    pub range: f64,
    pub rays: bool,
    pub lean: [f64; 2],
    pub even: bool,
}

/// The look of text clip `segment`, named `name`; `None` when it is not
/// text.
#[must_use]
pub fn saved_look(draft: &Draft, segment: &Segment, name: &str) -> Option<SavedLook> {
    let Some(MaterialRef::Text(text)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    let look = text_look(draft, segment)?;
    let alignment = if text.typesetting == 1 && (0..=2).contains(&text.alignment) {
        text.alignment + 3
    } else {
        text.alignment
    };
    Some(SavedLook {
        name: name.to_owned(),
        font_path: text.font_path.clone(),
        font_size: text.font_size,
        color: text.text_color.clone(),
        pattern: TextPattern::of(text),
        alignment,
        letter_spacing: text.letter_spacing,
        line_spacing: text.line_spacing,
        outline_color: look.outline_color,
        outline_width: look.outline_width,
        shadow_color: look.shadow_color,
        shadow_distance: look.shadow_distance,
        shadow_angle: look.shadow_angle,
        shadow_blur: look.shadow_blur,
        background_color: look.background_color,
        background_alpha: look.background_alpha,
        background_round: look.background_round,
        shadow_alpha: Some(look.shadow_alpha),
        background_box: Some(SavedBox {
            lines: look.background_lines,
            room: [look.background_width, look.background_height],
            offset: [look.background_offset_x, look.background_offset_y],
        }),
        glow: Some(SavedGlow {
            color: look.glow_color,
            strength: look.glow_strength,
            range: look.glow_range,
            rays: look.glow_rays,
            lean: [look.glow_lean_x, look.glow_lean_y],
            even: look.glow_even,
        }),
        curve: Some((look.curve_on, look.curve)),
        slant: Some(look.slant),
    })
}

/// The requests that give `segment_id` the whole `look` but its glow, one
/// undo step when applied together. A text with no face takes `face`;
/// `line_width` is the box an alignment moves in when the text has none.
/// The glow is a material of each clip's own: see [`look_glow_request`].
#[must_use]
pub fn look_requests(
    segment_id: &SegmentId,
    look: &SavedLook,
    face: &str,
    line_width: f64,
) -> Vec<Request> {
    let id = || segment_id.clone();
    let face = if look.font_path.is_empty() {
        face.to_owned()
    } else {
        look.font_path.clone()
    };
    let mut requests = Vec::new();
    if !look.font_path.is_empty() {
        requests.push(Request::SetTextFont {
            segment_id: id(),
            face: face.clone(),
        });
    }
    requests.extend([
        Request::SetTextSize {
            segment_id: id(),
            size: look.font_size,
            face: face.clone(),
        },
        Request::SetTextColor {
            segment_id: id(),
            color: look.color.clone(),
            face: face.clone(),
        },
        Request::SetTextPattern {
            segment_id: id(),
            bold: look.pattern.bold,
            italic: look.pattern.italic,
            underline: look.pattern.underline,
            face: face.clone(),
        },
        Request::SetTextAlign {
            segment_id: id(),
            alignment: look.alignment,
            face: face.clone(),
            line_width,
        },
        Request::SetLetterSpacing {
            segment_id: id(),
            spacing: look.letter_spacing,
            face: face.clone(),
        },
        Request::SetLineSpacing {
            segment_id: id(),
            spacing: look.line_spacing,
            face,
        },
        Request::SetTextOutline {
            segment_id: id(),
            color: look.outline_color.clone(),
            width: look.outline_width,
        },
        Request::SetTextShadow {
            segment_id: id(),
            color: look.shadow_color.clone(),
            distance: look.shadow_distance,
            angle: look.shadow_angle,
            blur: look.shadow_blur,
        },
        Request::SetTextBackground {
            segment_id: id(),
            color: look.background_color.clone(),
            alpha: look.background_alpha,
            round: look.background_round,
        },
    ]);
    if let Some(opacity) = look.shadow_alpha {
        requests.push(Request::SetTextShadowOpacity {
            segment_id: id(),
            opacity,
        });
    }
    if let Some(layout) = look.background_box {
        requests.push(Request::SetTextBackgroundBox {
            segment_id: id(),
            lines: layout.lines,
            width: layout.room[0],
            height: layout.room[1],
            offset_x: layout.offset[0],
            offset_y: layout.offset[1],
        });
    }
    if let Some(degrees) = look.slant {
        requests.push(Request::SetTextSlant {
            segment_id: id(),
            degrees,
        });
    }
    if let Some((on, degrees)) = look.curve {
        requests.push(Request::SetTextCurve {
            segment_id: id(),
            on,
            degrees,
        });
    }
    requests
}

/// The request that gives `segment_id` `look`'s glow, a new one named
/// `glow_id` when the clip has none of its own; `None` for a look saved
/// before glows were kept.
#[must_use]
pub fn look_glow_request(
    segment_id: &SegmentId,
    look: &SavedLook,
    glow_id: MaterialId,
) -> Option<Request> {
    let glow = look.glow.as_ref()?;
    Some(Request::SetTextGlow {
        segment_id: segment_id.clone(),
        glow_id,
        color: glow.color.clone(),
        strength: glow.strength,
        range: glow.range,
        rays: Some(glow.rays),
        lean: Some(glow.lean),
        even: Some(glow.even),
    })
}

/// The looks in a saved file. A file that does not read, or a look in it
/// that does not, is left out.
#[must_use]
pub fn read_looks(bytes: &[u8]) -> Vec<SavedLook> {
    let Ok(Value::Object(file)) = serde_json::from_slice::<Value>(bytes) else {
        return Vec::new();
    };
    let Some(Value::Array(looks)) = file.get("looks") else {
        return Vec::new();
    };
    looks
        .iter()
        .filter_map(|look| look.as_object().and_then(read_look))
        .collect()
}

/// `looks` as a saved file.
#[must_use]
pub fn write_looks(looks: &[SavedLook]) -> Vec<u8> {
    let looks: Vec<Value> = looks.iter().map(write_look).collect();
    let file = json!({ "version": 1, "looks": looks });
    serde_json::to_vec_pretty(&file).unwrap_or_default()
}

fn write_look(look: &SavedLook) -> Value {
    json!({
        "name": look.name,
        "font_path": look.font_path,
        "font_size": look.font_size,
        "color": look.color,
        "bold": look.pattern.bold,
        "italic": look.pattern.italic,
        "underline": look.pattern.underline,
        "alignment": look.alignment,
        "letter_spacing": look.letter_spacing,
        "line_spacing": look.line_spacing,
        "outline_color": look.outline_color,
        "outline_width": look.outline_width,
        "shadow_color": look.shadow_color,
        "shadow_distance": look.shadow_distance,
        "shadow_angle": look.shadow_angle,
        "shadow_blur": look.shadow_blur,
        "background_color": look.background_color,
        "background_alpha": look.background_alpha,
        "background_round": look.background_round,
        "shadow_alpha": look.shadow_alpha,
        "background_box": look.background_box.map(|layout| json!({
            "lines": layout.lines,
            "room": layout.room,
            "offset": layout.offset,
        })),
        "glow": look.glow.as_ref().map(|glow| json!({
            "color": glow.color,
            "strength": glow.strength,
            "range": glow.range,
            "rays": glow.rays,
            "lean": glow.lean,
            "even": glow.even,
        })),
        "curve": look.curve.map(|(on, degrees)| json!({ "on": on, "degrees": degrees })),
        "slant": look.slant,
    })
}

/// Two finite numbers under `key` in `part`.
fn pair(part: &Map<String, Value>, key: &str) -> Option<[f64; 2]> {
    match part.get(key)?.as_array()?.as_slice() {
        [first, second] => Some([
            first.as_f64().filter(|value| value.is_finite())?,
            second.as_f64().filter(|value| value.is_finite())?,
        ]),
        _ => None,
    }
}

fn read_look(look: &Map<String, Value>) -> Option<SavedLook> {
    let text = |key: &str| look.get(key)?.as_str().map(str::to_owned);
    let number = |key: &str| look.get(key)?.as_f64().filter(|value| value.is_finite());
    let flag = |key: &str| look.get(key).and_then(Value::as_bool).unwrap_or(false);
    let part = |key: &str| look.get(key).and_then(Value::as_object);
    let font_size = number("font_size").filter(|size| *size > 0.0)?;
    let alignment = look
        .get("alignment")
        .and_then(Value::as_i64)
        .and_then(|value| i32::try_from(value).ok())
        .filter(|value| (0..=5).contains(value))
        .unwrap_or(0);
    Some(SavedLook {
        name: text("name")?,
        font_path: text("font_path").unwrap_or_default(),
        font_size,
        color: text("color").unwrap_or_default(),
        pattern: TextPattern {
            bold: flag("bold"),
            italic: flag("italic"),
            underline: flag("underline"),
        },
        alignment,
        letter_spacing: number("letter_spacing").unwrap_or(0.0),
        line_spacing: number("line_spacing").unwrap_or(0.0),
        outline_color: text("outline_color").unwrap_or_default(),
        outline_width: number("outline_width").unwrap_or(0.0),
        shadow_color: text("shadow_color").unwrap_or_default(),
        shadow_distance: number("shadow_distance").unwrap_or(0.0),
        shadow_angle: number("shadow_angle").unwrap_or(0.0),
        shadow_blur: number("shadow_blur").unwrap_or(0.0),
        background_color: text("background_color").unwrap_or_default(),
        background_alpha: number("background_alpha").unwrap_or(1.0),
        background_round: number("background_round").unwrap_or(0.0),
        shadow_alpha: number("shadow_alpha"),
        background_box: part("background_box").and_then(|part| {
            Some(SavedBox {
                lines: part.get("lines").and_then(Value::as_bool).unwrap_or(false),
                room: pair(part, "room")?,
                offset: pair(part, "offset")?,
            })
        }),
        glow: part("glow").and_then(|part| {
            let number = |key: &str| part.get(key)?.as_f64().filter(|value| value.is_finite());
            Some(SavedGlow {
                color: part.get("color")?.as_str()?.to_owned(),
                strength: number("strength")?,
                range: number("range")?,
                rays: part.get("rays").and_then(Value::as_bool).unwrap_or(false),
                lean: pair(part, "lean").unwrap_or([0.0, 0.0]),
                even: part.get("even").and_then(Value::as_bool).unwrap_or(false),
            })
        }),
        slant: number("slant"),
        curve: part("curve").and_then(|part| {
            Some((
                part.get("on").and_then(Value::as_bool).unwrap_or(false),
                part.get("degrees")?
                    .as_f64()
                    .filter(|value| value.is_finite())?,
            ))
        }),
    })
}

/// The width a look's alignment lines up in when the text has no box of
/// its own: the canvas across, or down for vertical text.
#[must_use]
pub fn look_line_width(draft: &Draft, look: &SavedLook) -> f64 {
    f64::from(if look.alignment >= 3 {
        draft.canvas_config.height
    } else {
        draft.canvas_config.width
    })
}

/// The looks kept with "Save as preset", oldest first, and the file they
/// are kept in under the Cutlass folder. Every shell keeps them here, so a
/// look saved on one is on the shelf of every other on that machine.
///
/// Another Cutlass may keep or forget a look in the same file at any time.
/// So the file is read again before each change made here, and the change
/// is that one look: no look another kept since is written over, and none
/// it forgot comes back.
#[derive(Clone, Debug, Default)]
pub struct LookShelf {
    file: Option<PathBuf>,
    /// The looks as the file held them when it was last read or written
    /// here.
    looks: Vec<SavedLook>,
    /// The file was there and did not read, so `looks` is not what it
    /// holds.
    unread: bool,
}

impl LookShelf {
    /// The looks in `file`, kept there from now on. A file that is not
    /// there yet holds none. One that is there and cannot be read shows
    /// none either. Whatever it shows, the file is read again before
    /// anything is written to it.
    #[must_use]
    pub fn open(file: PathBuf) -> Self {
        let read = crate::read_preset_file(&file);
        Self {
            unread: read.is_err(),
            looks: read
                .ok()
                .flatten()
                .map(|bytes| read_looks(&bytes))
                .unwrap_or_default(),
            file: Some(file),
        }
    }

    /// Whether the file was there and could not be read, so the shelf
    /// shows no looks though the file may hold some.
    #[must_use]
    pub fn unread(&self) -> bool {
        self.unread
    }

    /// Before a change: put on the shelf what the file holds now, as
    /// another Cutlass may have kept or forgotten looks since it was read.
    /// `Err` when it does not read, so that nothing is written over it.
    fn read_again(&mut self) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let bytes = crate::read_preset_file(file).map_err(|error| {
            format!(
                "the presets were not saved: the file they are kept in could not be read: {error}"
            )
        })?;
        self.looks = bytes.map(|bytes| read_looks(&bytes)).unwrap_or_default();
        self.unread = false;
        Ok(())
    }

    /// The looks, oldest first: what the file held when it was last read
    /// or written here.
    #[must_use]
    pub fn looks(&self) -> &[SavedLook] {
        &self.looks
    }

    /// Keep the look of text clip `segment_id` with the looks the file
    /// holds now, named after how many those are, and return its name.
    /// `Err` names why: the clip is not text, or the file was not read or
    /// not written.
    pub fn keep(&mut self, draft: &Draft, segment_id: &SegmentId) -> Result<String, String> {
        self.read_again()?;
        let name = format!("Preset {}", self.looks.len() + 1);
        let look = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
            .and_then(|segment| saved_look(draft, segment, &name))
            .ok_or_else(|| "a preset is saved from text".to_owned())?;
        let mut looks = self.looks.clone();
        looks.push(look);
        self.write(&looks)?;
        Ok(name)
    }

    /// Forget look `index` of the looks shown. It is taken from what the
    /// file holds now, so the looks another Cutlass kept since stay. One
    /// another has forgotten already is gone, which is all that was asked.
    pub fn forget(&mut self, index: usize) -> Result<(), String> {
        let shown = self.looks.get(index).cloned();
        self.read_again()?;
        let Some(shown) = shown else {
            return Err("no such preset".to_owned());
        };
        // It is in its old place, or moved by what another forgot. A look
        // of its name with other parts is another look.
        let at = if self.looks.get(index) == Some(&shown) {
            Some(index)
        } else {
            self.looks.iter().position(|look| *look == shown)
        };
        let Some(at) = at else {
            return Ok(());
        };
        let mut looks = self.looks.clone();
        looks.remove(at);
        self.write(&looks)
    }

    /// Put `looks` in the file, and then on the shelf as the file holds
    /// them. A change that was not written is not on the shelf either.
    fn write(&mut self, looks: &[SavedLook]) -> Result<(), String> {
        let bytes = write_looks(looks);
        if let Some(file) = &self.file {
            crate::write_preset_file(file, &bytes)
                .map_err(|error| format!("the presets were not saved: {error}"))?;
        }
        self.looks = read_looks(&bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{SavedLook, read_looks, write_looks};
    use cutlass_session::TextPattern;

    fn look() -> SavedLook {
        SavedLook {
            name: "Mine".to_owned(),
            font_path: "A.ttf".to_owned(),
            font_size: 48.0,
            color: "#FF0000".to_owned(),
            pattern: TextPattern {
                bold: true,
                italic: false,
                underline: true,
            },
            alignment: 4,
            letter_spacing: 0.1,
            line_spacing: 0.2,
            outline_color: "#000000".to_owned(),
            outline_width: 0.06,
            shadow_color: String::new(),
            shadow_distance: 8.0,
            shadow_angle: -45.0,
            shadow_blur: 0.3,
            background_color: "#FFFFFF".to_owned(),
            background_alpha: 0.5,
            background_round: 0.3,
            shadow_alpha: Some(0.9),
            background_box: Some(super::SavedBox {
                lines: true,
                room: [0.2, 0.1],
                offset: [0.3, -0.2],
            }),
            glow: Some(super::SavedGlow {
                color: "#FFCC00".to_owned(),
                strength: 0.3,
                range: 0.2,
                rays: true,
                lean: [-1.0, 3.0],
                even: true,
            }),
            curve: Some((true, 72.0)),
            slant: Some(-15.0),
        }
    }

    #[test]
    fn saved_looks_read_back_as_written() {
        let looks = vec![
            look(),
            SavedLook {
                name: "Other".to_owned(),
                ..look()
            },
        ];
        assert_eq!(read_looks(&write_looks(&looks)), looks);
        assert_eq!(read_looks(&write_looks(&[])), []);
    }

    #[test]
    fn a_file_or_look_that_does_not_read_is_left_out() {
        assert!(read_looks(b"not json").is_empty());
        assert!(read_looks(b"[]").is_empty());
        let file = br#"{"looks": [{"name": "No size"}, {"name": "Sized", "font_size": 20}]}"#;
        let read = read_looks(file);
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].name, "Sized");
        assert_eq!(read[0].alignment, 0);
        // A look saved before the glow, the curve and the rest were kept
        // has none of them, so a text given it keeps its own.
        assert_eq!(
            (
                read[0].shadow_alpha,
                read[0].background_box,
                &read[0].glow,
                read[0].curve
            ),
            (None, None, &None, None)
        );
    }

    #[test]
    fn a_look_gives_its_box_curve_and_glow_and_an_old_one_does_not() {
        use cutlass_session::Request;
        let id = cutlass_model::SegmentId::new("t");
        let has = |requests: &[Request], name: &str| {
            requests
                .iter()
                .any(|request| format!("{request:?}").starts_with(name))
        };
        let requests = super::look_requests(&id, &look(), "A.ttf", 1080.0);
        for name in [
            "SetTextShadowOpacity",
            "SetTextBackgroundBox",
            "SetTextCurve",
            "SetTextSlant",
        ] {
            assert!(has(&requests, name), "{name}");
        }
        let glow = super::look_glow_request(&id, &look(), "g".into()).unwrap();
        assert!(matches!(
            glow,
            Request::SetTextGlow {
                rays: Some(true),
                ..
            }
        ));

        let old = SavedLook {
            shadow_alpha: None,
            background_box: None,
            glow: None,
            curve: None,
            slant: None,
            ..look()
        };
        let requests = super::look_requests(&id, &old, "A.ttf", 1080.0);
        for name in [
            "SetTextShadowOpacity",
            "SetTextBackgroundBox",
            "SetTextCurve",
            "SetTextSlant",
        ] {
            assert!(!has(&requests, name), "{name}");
        }
        assert!(super::look_glow_request(&id, &old, "g".into()).is_none());
    }
    #[test]
    fn a_shelf_keeps_its_looks_in_its_file() {
        let folder = std::env::temp_dir().join(format!("look-shelf-{}", std::process::id()));
        let file = folder.join("Presets").join("text.json");
        let _ = std::fs::remove_dir_all(&folder);
        let mut shelf = super::LookShelf::open(file.clone());
        assert!(shelf.looks().is_empty());
        let mut draft = cutlass_model::Draft::empty("D");
        assert!(shelf.keep(&draft, &"nope".into()).is_err());
        let mut text = cutlass_model::MaterialText::new("words");
        text.content = "Hi".to_owned();
        text.text_color = "#FFFFFF".to_owned();
        text.font_size = 15.0;
        draft.materials.texts.push(text);
        draft.tracks[0].segments.push(cutlass_model::Segment::new(
            "title",
            "words",
            cutlass_model::TimeRange::new(0, 1_000_000),
        ));
        let title = cutlass_model::SegmentId::new("title");
        assert_eq!(shelf.keep(&draft, &title).as_deref(), Ok("Preset 1"));
        let again = super::LookShelf::open(file.clone());
        assert_eq!(again.looks(), shelf.looks());
        // The file is replaced, never written over, so a full disk cannot
        // cut it short: a second name still has the preset.
        let old = folder.join("old");
        std::fs::hard_link(&file, &old).unwrap();
        shelf.forget(0).unwrap();
        assert_eq!(super::LookShelf::open(old).looks().len(), 1);
        assert!(shelf.forget(0).is_err());
        assert!(super::LookShelf::open(file.clone()).looks().is_empty());
        // One cut short reads as empty, and the next save keeps it beside.
        std::fs::write(&file, b"{\"looks\": [{").unwrap();
        let mut cut = super::LookShelf::open(file.clone());
        cut.keep(&draft, &title).unwrap();
        assert!(file.with_file_name("text.json.damaged").exists());
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// A draft with one title, `title`.
    fn titled() -> (cutlass_model::Draft, cutlass_model::SegmentId) {
        let mut draft = cutlass_model::Draft::empty("D");
        let mut text = cutlass_model::MaterialText::new("words");
        text.content = "Hi".to_owned();
        text.font_size = 15.0;
        draft.materials.texts.push(text);
        draft.tracks[0].segments.push(cutlass_model::Segment::new(
            "title",
            "words",
            cutlass_model::TimeRange::new(0, 1_000_000),
        ));
        (draft, cutlass_model::SegmentId::new("title"))
    }

    #[test]
    fn a_shelf_whose_file_did_not_read_writes_nothing_over_it() {
        let folder = std::env::temp_dir().join(format!("cutlass-unread-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let (draft, title) = titled();
        // Two looks the user has, kept aside while the file does not read.
        let held = folder.join("held.json");
        let mut two = super::LookShelf::open(held.clone());
        two.keep(&draft, &title).unwrap();
        two.keep(&draft, &title).unwrap();
        assert!(!two.unread());

        // Something is there under the name that does not read: the shelf
        // shows none, and neither a save nor a delete goes through.
        let file = folder.join("text.json");
        std::fs::create_dir_all(&file).unwrap();
        let mut shelf = super::LookShelf::open(file.clone());
        assert!(shelf.unread() && shelf.looks().is_empty());
        let refused = shelf.keep(&draft, &title).unwrap_err();
        assert!(refused.contains("could not be read"), "{refused}");
        assert!(shelf.forget(0).is_err());
        assert!(file.is_dir() && shelf.looks().is_empty());

        // The fault passes, as a lock or a bad read does: the file is read
        // before the next change, and the new look joins the two it held.
        std::fs::remove_dir(&file).unwrap();
        std::fs::rename(&held, &file).unwrap();
        assert_eq!(shelf.keep(&draft, &title).as_deref(), Ok("Preset 3"));
        assert!(!shelf.unread());
        assert_eq!(super::LookShelf::open(file.clone()).looks().len(), 3);
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_change_that_was_not_written_is_not_on_the_shelf() {
        let folder = std::env::temp_dir().join(format!("cutlass-unkept-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let (draft, title) = titled();
        let file = folder.join("text.json");
        let mut shelf = super::LookShelf::open(file.clone());
        shelf.keep(&draft, &title).unwrap();
        let held = std::fs::read(&file).unwrap();

        // The file reads, and nothing can be written beside it: the name
        // the new file is written under is taken by a folder.
        let taken = folder.join(".text.json.saving");
        std::fs::create_dir_all(&taken).unwrap();
        let refused = shelf.keep(&draft, &title).unwrap_err();
        assert!(refused.contains("were not saved"), "{refused}");
        assert_eq!(shelf.looks().len(), 1, "a look not saved is shown");
        assert!(shelf.forget(0).is_err());
        assert_eq!(shelf.looks().len(), 1, "a look still kept is hidden");
        assert_eq!(std::fs::read(&file).unwrap(), held);

        // The next save is named for what the file holds.
        std::fs::remove_dir(&taken).unwrap();
        assert_eq!(shelf.keep(&draft, &title).as_deref(), Ok("Preset 2"));
        assert_eq!(super::LookShelf::open(file).looks().len(), 2);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_looks_numbers_read_back_as_they_were_written() {
        // A shelf finds the look it shows in a file another window wrote by
        // every part being the same, so no number may come back a hair off.
        for size in [0.1 + 0.2, 1.0 / 3.0, 2.0_f64.sqrt() * 1e-7, 1e22 / 3.0] {
            let one = SavedLook {
                font_size: size,
                letter_spacing: -size,
                curve: Some((true, size * 7.0)),
                ..look()
            };
            let written = vec![one];
            let read = read_looks(&write_looks(&written));
            assert_eq!(read, written, "{size:e}");
            assert_eq!(read_looks(&write_looks(&read)), written, "{size:e} again");
        }
    }

    /// The names of the looks `file` holds, oldest first.
    fn names_in(file: &std::path::Path) -> Vec<String> {
        super::LookShelf::open(file.to_path_buf())
            .looks()
            .iter()
            .map(|look| look.name.clone())
            .collect()
    }

    #[test]
    fn two_shelves_on_one_file_keep_the_looks_of_both() {
        let folder = std::env::temp_dir().join(format!("cutlass-two-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let (draft, title) = titled();
        let file = folder.join("Presets").join("text.json");
        // Two Cutlass windows, each a program of its own, start on one
        // file that holds nothing yet.
        let mut first = super::LookShelf::open(file.clone());
        let mut second = super::LookShelf::open(file.clone());
        for _ in 0..3 {
            first.keep(&draft, &title).unwrap();
        }
        assert_eq!(names_in(&file).len(), 3);

        // The other keeps one: it joins the three, under a name none has.
        let name = second.keep(&draft, &title).unwrap();
        let mut names = names_in(&file);
        assert_eq!(
            names.len(),
            4,
            "the looks the other window kept were written over, leaving {names:?}"
        );
        assert_eq!(name, "Preset 4");
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 4, "two looks have one name");
        assert_eq!(second.looks().len(), 4, "the shelf shows what is kept");
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_shelf_forgets_its_one_look_from_what_the_file_holds_now() {
        let folder =
            std::env::temp_dir().join(format!("cutlass-two-forget-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let (draft, title) = titled();
        let file = folder.join("Presets").join("text.json");
        let mut first = super::LookShelf::open(file.clone());
        first.keep(&draft, &title).unwrap();
        first.keep(&draft, &title).unwrap();
        // A second window starts with the two, and the first keeps a third.
        let mut second = super::LookShelf::open(file.clone());
        first.keep(&draft, &title).unwrap();

        // The second forgets its oldest: the third, which it never showed,
        // stays.
        second.forget(0).unwrap();
        assert_eq!(names_in(&file), ["Preset 2", "Preset 3"]);
        assert_eq!(second.looks().len(), 2, "the shelf shows what is kept");

        // The first still shows all three. Its last is the one that goes,
        // though the file holds it one place earlier now, and the look the
        // second forgot does not come back.
        first.forget(2).unwrap();
        assert_eq!(names_in(&file), ["Preset 2"]);

        // The second still shows the look the first forgot. It is gone, as
        // was asked, and no other look goes in its place.
        second.forget(1).unwrap();
        assert_eq!(names_in(&file), ["Preset 2"]);
        assert_eq!(second.looks().len(), 1);

        // The second forgets the last one and keeps two more, the later of
        // another colour under the name the first still shows. The first
        // forgets the look it shows: that one is gone, and the new look of
        // its name is another look, and stays.
        second.forget(0).unwrap();
        let (mut green, _) = titled();
        green.materials.texts[0].text_color = "#00FF00".to_owned();
        assert_eq!(second.keep(&draft, &title).as_deref(), Ok("Preset 1"));
        assert_eq!(second.keep(&green, &title).as_deref(), Ok("Preset 2"));
        assert_eq!(first.looks().len(), 1);
        first.forget(0).unwrap();
        assert_eq!(names_in(&file), ["Preset 1", "Preset 2"]);
        assert_eq!(first.looks().len(), 2, "the shelf shows what is kept");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
