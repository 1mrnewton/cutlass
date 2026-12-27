//! Draft JSON.
//!
//! Four default policies stay separate here. A mapping fallback is a named
//! constant on the model, and a missing key is not filled with it. A
//! constructor is `Draft::empty` or a material `new`. An absent key is what
//! the model deserializes when the file omits the key. `Default` is the Rust
//! value. Loading does not call a constructor, and it does not replace a
//! stored value with either of the other two.
//!
//! A project file comes from outside, so reading it is bounded. A file past
//! [`MAX_FILE_BYTES`] is refused before it is read. A string past
//! [`MAX_STRING_BYTES`], or an array or object past [`MAX_ITEMS`], is refused
//! before anything is built from the file. So is a file that holds more in all
//! than [`MAX_RECORDS`], [`MAX_OBJECTS`] or [`MAX_VALUES`]: what is read takes
//! many times the bytes it was written in. A clip that names more than
//! [`MAX_CLIP_REFS`] materials is refused, and a draft that plays more than
//! [`MAX_CLIPS_AT_ONCE`] clips at one time. Nesting is bounded by serde_json's
//! own limit of 128 levels, and a deeper file is refused as
//! [`StoreError::Json`]. A draft nested past it is not written either, so
//! what is saved opens again. Each refusal is an error, not a panic.

use std::cell::Cell;
use std::fmt;
use std::io;
use std::path::Path;

use cutlass_model::Draft;
use serde::Serialize;
use serde::de::{self, DeserializeOwned, DeserializeSeed, Deserializer, MapAccess, SeqAccess};
use serde_json::Value;
use serde_json::ser::Formatter;

use crate::StoreError;

/// The largest project file read, in bytes: 256 MiB.
///
/// A draft holds the edit, not the media. A long project with word-timed
/// captions and a keyframe on every frame of an hour's clip still writes a
/// draft in the tens of megabytes, so a real project stays well under this.
/// The size is taken from the file's metadata before a byte is read, and the
/// read stops one byte past it in case the file grew in between, so a larger
/// file costs no memory.
pub(crate) const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// The longest single string read, in bytes once escapes are decoded: 16 MiB.
///
/// The longest strings a draft holds are a caption's styled text and a file
/// path, kilobytes at most. A map key counts as a string.
pub(crate) const MAX_STRING_BYTES: usize = 16 * 1024 * 1024;

/// The most items a single array, or members a single object, may hold: four million.
///
/// The longest lists a draft holds are keyframes and word timings. Four
/// million is a keyframe on every frame of over 18 hours at 60 frames a second.
pub(crate) const MAX_ITEMS: usize = 4_000_000;

/// The most materials, rows and clips a file may hold in all, those of the
/// compounds inside it counted: 400,000.
///
/// One of these takes a kilobyte or two in memory however little the file
/// says of it, so a file of a few megabytes could take gigabytes. A clip has
/// about ten, so this is 40,000 clips, twice the captions one subtitle file
/// may bring in.
pub(crate) const MAX_RECORDS: usize = 400_000;

/// The most objects a file may hold in all: two million.
///
/// Each takes hundreds of bytes in memory. A keyframe is three, itself and
/// its two handles, so this is one on every frame of three hours at 60
/// frames a second.
pub(crate) const MAX_OBJECTS: usize = 2_000_000;

/// The most values of any kind a file may hold in all: sixteen million.
///
/// A number the model keeps as it found it takes 32 bytes in memory for the
/// two it has in the file.
pub(crate) const MAX_VALUES: usize = 16_000_000;

/// The most materials one clip may name beside its own: four thousand.
///
/// Each is looked for among all the file's materials every time the clip is
/// drawn, so a clip that named a million of them took hours a frame. A
/// clip names about ten: its speed, its animation, its masks and effects.
pub(crate) const MAX_CLIP_REFS: usize = 4_000;

/// The most clips of a project, or of one compound in it, that may play at
/// one time: four thousand.
///
/// Every one of them is opened and drawn for the frame there, so a file of
/// a hundred thousand in one place took minutes to show anything. A row
/// plays one at a time, so this is four thousand rows.
pub(crate) const MAX_CLIPS_AT_ONCE: usize = 4_000;

/// The most levels of arrays and objects a file is read back from: one
/// under serde_json's 128, which refuses the 128th.
const MAX_LEVELS: usize = 127;

/// Which bound a project file went past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonLimit {
    /// The file is larger than `MAX_FILE_BYTES`, 256 MiB.
    File,
    /// One string or map key is longer than `MAX_STRING_BYTES`, 16 MiB.
    String,
    /// One array or object holds more than `MAX_ITEMS`, four million.
    Items,
    /// The file holds more than `MAX_RECORDS` materials, rows and clips.
    Records,
    /// One clip names more than `MAX_CLIP_REFS` materials, four thousand.
    ClipRefs,
    /// More than `MAX_CLIPS_AT_ONCE` clips play at one time, four thousand.
    ClipsAtOnce,
    /// The file holds more than `MAX_OBJECTS` objects, two million, or more
    /// than `MAX_VALUES` values, sixteen million.
    Total,
}

impl fmt::Display for JsonLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File => write!(formatter, "the file is larger than {MAX_FILE_BYTES} bytes"),
            Self::String => write!(
                formatter,
                "a string is longer than {MAX_STRING_BYTES} bytes"
            ),
            Self::Items => write!(
                formatter,
                "an array or object holds more than {MAX_ITEMS} items"
            ),
            Self::Records => write!(
                formatter,
                "the file holds more than {MAX_RECORDS} materials, rows and clips"
            ),
            Self::ClipRefs => write!(
                formatter,
                "a clip names more than {MAX_CLIP_REFS} materials"
            ),
            Self::ClipsAtOnce => write!(
                formatter,
                "more than {MAX_CLIPS_AT_ONCE} clips play at one time"
            ),
            Self::Total => write!(
                formatter,
                "the file holds more than {MAX_OBJECTS} objects or {MAX_VALUES} values"
            ),
        }
    }
}

/// Read one draft. Unknown keys, including keys inside a known record, stay on the draft.
///
/// A caption that marks no words of its own takes the words its
/// `subtitle_keywords` spans, so keywords marked in the reference editor show.
/// Compound clips stored as the reference editor stores them are read back.
pub fn parse_draft(bytes: &[u8], path: &Path) -> Result<Draft, StoreError> {
    let mut draft: Draft = parse_struct(bytes, path)?;
    for text in &mut draft.materials.texts {
        text.adopt_subtitle_keywords();
    }
    cutlass_model::compounds_from_file(&mut draft);
    if clips_at_once(&draft) > MAX_CLIPS_AT_ONCE {
        return Err(StoreError::TooLarge {
            path: path.to_path_buf(),
            limit: JsonLimit::ClipsAtOnce,
        });
    }
    Ok(draft)
}

/// The most clips that play at one time in `draft` or in one compound
/// inside it.
fn clips_at_once(draft: &Draft) -> usize {
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    for segment in draft.tracks.iter().flat_map(|track| &track.segments) {
        if segment.target.duration.0 > 0 {
            starts.push(segment.target.start);
            ends.push(segment.target.end());
        }
    }
    starts.sort_unstable();
    ends.sort_unstable();
    let mut ended = 0;
    let mut most = 0;
    for (started, start) in starts.iter().enumerate() {
        while ends.get(ended).is_some_and(|end| end <= start) {
            ended += 1;
        }
        most = most.max((started + 1).saturating_sub(ended));
    }
    draft
        .materials
        .drafts
        .iter()
        .filter_map(|nest| nest.draft.as_deref())
        .map(clips_at_once)
        .fold(most, usize::max)
}

/// Read one typed file of the project, inside the same bounds as the draft.
pub(crate) fn parse_struct<T: DeserializeOwned>(
    bytes: &[u8],
    path: &Path,
) -> Result<T, StoreError> {
    check_limits(bytes, path)?;
    serde_json::from_slice(bytes).map_err(|error| StoreError::Json {
        path: path.to_path_buf(),
        message: error.to_string(),
    })
}

/// Refuse `bytes` when one string, array, or object in it, or all it holds,
/// is past its bound.
///
/// This walks the JSON once with serde_json's own parser, so the grammar and
/// the nesting limit are the ones the typed parse uses, and it keeps nothing:
/// a string without escapes is borrowed from `bytes`. Bytes it cannot walk are
/// refused here too, so nothing past a bad token goes unchecked.
fn check_limits(bytes: &[u8], path: &Path) -> Result<(), StoreError> {
    let hit = Cell::new(None);
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let walk = Walk {
        hit: &hit,
        held: &Held::default(),
        at: At::Any,
    };
    match walk.deserialize(&mut deserializer) {
        Ok(()) => Ok(()),
        Err(error) => Err(match hit.get() {
            Some(limit) => StoreError::TooLarge {
                path: path.to_path_buf(),
                limit,
            },
            None => StoreError::Json {
                path: path.to_path_buf(),
                message: error.to_string(),
            },
        }),
    }
}

/// One step of [`check_limits`]. `hit` names the bound that stopped the walk.
#[derive(Clone, Copy)]
struct Walk<'a> {
    hit: &'a Cell<Option<JsonLimit>>,
    held: &'a Held,
    at: At,
}

/// What the file has held so far.
#[derive(Default)]
struct Held {
    records: Cell<usize>,
    objects: Cell<usize>,
    values: Cell<usize>,
}

/// Where in a draft a value is, as far as records go.
#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    Any,
    /// The value of `materials`: its members are lists of records.
    Pools,
    /// A list of records: a pool of materials, `tracks` or `segments`.
    Records,
    Record,
    /// The materials a clip names beside its own.
    Refs,
}

impl At {
    /// Where the value of member `key` of an object here is.
    fn member(self, key: &str) -> Self {
        match (self, key) {
            (Self::Pools, _) | (_, "tracks" | "segments") => Self::Records,
            (_, "materials") => Self::Pools,
            (Self::Record, "extra_material_refs") => Self::Refs,
            _ => Self::Any,
        }
    }

    /// Where an item of an array here is.
    fn item(self) -> Self {
        if self == Self::Records {
            Self::Record
        } else {
            Self::Any
        }
    }
}

impl Walk<'_> {
    fn refuse<E: de::Error>(self, limit: JsonLimit) -> E {
        self.hit.set(Some(limit));
        E::custom(limit)
    }

    fn count<E: de::Error>(self, items: usize) -> Result<(), E> {
        if items > MAX_ITEMS {
            Err(self.refuse(JsonLimit::Items))
        } else {
            Ok(())
        }
    }

    /// Count one more in `held`, up to `most`.
    fn hold<E: de::Error>(
        self,
        held: &Cell<usize>,
        most: usize,
        limit: JsonLimit,
    ) -> Result<(), E> {
        held.set(held.get() + 1);
        if held.get() > most {
            Err(self.refuse(limit))
        } else {
            Ok(())
        }
    }
}

/// A member's key: where its value is.
struct Key<'a>(Walk<'a>);

impl<'de> DeserializeSeed<'de> for Key<'_> {
    type Value = At;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<At, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl de::Visitor<'_> for Key<'_> {
    type Value = At;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON key")
    }

    fn visit_str<E: de::Error>(self, key: &str) -> Result<At, E> {
        de::Visitor::visit_str(self.0, key)?;
        Ok(self.0.at.member(key))
    }
}

impl<'de> DeserializeSeed<'de> for Walk<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.hold(&self.held.values, MAX_VALUES, JsonLimit::Total)?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for Walk<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
        if value.len() > MAX_STRING_BYTES {
            Err(self.refuse(JsonLimit::String))
        } else {
            Ok(())
        }
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut items = 0_usize;
        let item = Walk {
            at: self.at.item(),
            ..self
        };
        while seq.next_element_seed(item)?.is_some() {
            items += 1;
            self.count(items)?;
            if self.at == At::Refs && items > MAX_CLIP_REFS {
                return Err(self.refuse(JsonLimit::ClipRefs));
            }
        }
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        self.hold(&self.held.objects, MAX_OBJECTS, JsonLimit::Total)?;
        if self.at == At::Record {
            self.hold(&self.held.records, MAX_RECORDS, JsonLimit::Records)?;
        }
        let mut items = 0_usize;
        while let Some(at) = map.next_key_seed(Key(self))? {
            map.next_value_seed(Walk { at, ..self })?;
            items += 1;
            self.count(items)?;
        }
        Ok(())
    }
}

/// Compact JSON, as `serde_json::to_vec` writes it, that stops past
/// [`MAX_LEVELS`].
#[derive(Default)]
struct Levels {
    open: usize,
    too_deep: bool,
}

impl Levels {
    fn enter(&mut self) -> io::Result<()> {
        self.open += 1;
        self.too_deep = self.open > MAX_LEVELS;
        if self.too_deep {
            return Err(io::Error::other("nested too deep"));
        }
        Ok(())
    }
}

impl Formatter for &mut Levels {
    fn begin_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.enter()?;
        writer.write_all(b"[")
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open -= 1;
        writer.write_all(b"]")
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.enter()?;
        writer.write_all(b"{")
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open -= 1;
        writer.write_all(b"}")
    }
}

/// Write one draft. A missing animation duration stays missing. Compound
/// clips are written as the reference editor stores them. A draft nested
/// deeper than [`parse_draft`] reads is refused: saved, it would never open.
pub fn write_draft(draft: &Draft) -> Result<Vec<u8>, StoreError> {
    let mut bytes = Vec::with_capacity(1024);
    let mut levels = Levels::default();
    let written = cutlass_model::compounds_to_file(draft).serialize(
        &mut serde_json::Serializer::with_formatter(&mut bytes, &mut levels),
    );
    if let Err(error) = written {
        return Err(if levels.too_deep {
            StoreError::TooDeep
        } else {
            StoreError::Json {
                path: Path::new("draft_info.json").to_path_buf(),
                message: error.to_string(),
            }
        });
    }
    bytes.push(b'\n');
    Ok(bytes)
}

/// Read one JSON value stored beside the draft, inside the same bounds as the draft.
pub fn parse_value(bytes: &[u8], path: &Path) -> Result<Value, StoreError> {
    parse_struct(bytes, path)
}

/// Write one JSON value and a trailing newline.
pub fn write_value(value: &Value, path: &Path) -> Result<Vec<u8>, StoreError> {
    let mut bytes = serde_json::to_vec(value).map_err(|error| StoreError::Json {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use cutlass_model::{Draft, MaterialDraft, Micros, Segment, StickerAnimation, TimeRange};
    use serde_json::Value;

    use super::{
        JsonLimit, MAX_CLIP_REFS, MAX_CLIPS_AT_ONCE, MAX_ITEMS, MAX_OBJECTS, MAX_RECORDS,
        MAX_STRING_BYTES, MAX_VALUES, check_limits, parse_draft, parse_value, write_draft,
    };

    #[test]
    fn an_unknown_field_inside_a_known_record_round_trips() {
        let path = Path::new("draft_info.json");
        let raw = br#"{"id":"D","version":360000,"new_version":"189.0.0","canvas_config":{"ratio":"original","width":1920,"height":1080,"future_canvas":1},"tracks":[{"id":"t","type":"video","flag":0,"segments":[{"id":"s","material_id":"m","target_timerange":{"start":0,"duration":1,"future_span":true},"clip":{"scale":{"x":1.0,"y":1.0},"rotation":0.0,"transform":{"x":0.0,"y":0.0},"flip":{"horizontal":false,"vertical":false},"alpha":1.0,"future_clip":2}}]}]}"#;
        let draft = parse_draft(raw, path).unwrap();
        assert_eq!(draft.canvas_config.rest["future_canvas"], 1);
        let back = write_draft(&draft).unwrap();
        let value: Value = serde_json::from_slice(&back).unwrap();
        assert_eq!(value["canvas_config"]["future_canvas"], 1);
        assert_eq!(
            value["tracks"][0]["segments"][0]["target_timerange"]["future_span"],
            true
        );
        assert_eq!(value["tracks"][0]["segments"][0]["clip"]["future_clip"], 2);
        assert_eq!(value["tracks"][0]["segments"][0]["id"], "s");
    }

    #[test]
    fn too_many_clips_at_one_time_are_refused_and_a_long_row_is_not() {
        let path = Path::new("draft_info.json");
        let read = |mut draft: Draft, inside: bool| {
            if inside {
                let mut outer = Draft::empty("outer");
                outer.materials.drafts.push(MaterialDraft {
                    id: "nest".into(),
                    draft: Some(Box::new(draft)),
                    ..MaterialDraft::default()
                });
                draft = outer;
            }
            parse_draft(&serde_json::to_vec(&draft).unwrap(), path)
        };
        // Clips `apart` after each other, each a thousand long.
        let row = |count: usize, apart: i64| {
            let mut draft = Draft::empty("D");
            draft.tracks[0].segments = (0..count)
                .map(|at| {
                    Segment::new(
                        format!("s{at}"),
                        "m",
                        TimeRange::new(at as i64 * apart, 1_000),
                    )
                })
                .collect();
            draft
        };
        for inside in [false, true] {
            assert!(read(row(MAX_CLIPS_AT_ONCE * 3, 1_000), inside).is_ok());
            assert!(read(row(MAX_CLIPS_AT_ONCE, 0), inside).is_ok());
            assert!(matches!(
                read(row(MAX_CLIPS_AT_ONCE + 1, 0), inside),
                Err(crate::StoreError::TooLarge {
                    limit: JsonLimit::ClipsAtOnce,
                    ..
                })
            ));
        }
    }

    #[test]
    fn a_clip_that_names_too_many_materials_is_refused() {
        let path = Path::new("draft_info.json");
        let file = |refs: usize| {
            let names = vec!["\"x\""; refs].join(",");
            format!(
                r#"{{"id":"D","version":1,"tracks":[{{"id":"t","type":"video","segments":[{{"id":"s","material_id":"m","target_timerange":{{"start":0,"duration":1}},"extra_material_refs":[{names}]}}]}}]}}"#
            )
        };
        let draft = parse_draft(file(MAX_CLIP_REFS).as_bytes(), path).unwrap();
        assert_eq!(
            draft.tracks[0].segments[0].extra_material_refs.len(),
            MAX_CLIP_REFS
        );
        assert!(matches!(
            parse_draft(file(MAX_CLIP_REFS + 1).as_bytes(), path),
            Err(crate::StoreError::TooLarge {
                limit: JsonLimit::ClipRefs,
                ..
            })
        ));
    }

    #[test]
    fn the_four_default_policies_stay_apart() {
        let path = Path::new("draft_info.json");
        let mapping = StickerAnimation::MAPPING_DURATION;
        assert_eq!(mapping, Micros(3_000_000));

        let constructed = StickerAnimation::new("anim");
        assert_eq!(constructed.id, "anim");
        assert!(constructed.duration.is_none());

        let absent = parse_draft(
            br#"{"id":"D","version":1,"materials":{"material_animations":[{"id":"pack","animations":[{"id":"anim"}]}]}}"#,
            path,
        )
        .unwrap();
        let anim = &absent.materials.material_animations[0].animations[0];
        assert!(anim.duration.is_none());
        assert_ne!(anim.duration, Some(mapping));
        assert_ne!(anim.duration, Some(Micros(0)));

        let defaulted = StickerAnimation::default();
        assert!(defaulted.id.is_empty());
        assert_ne!(constructed.id, defaulted.id);

        let empty = Draft::empty("D");
        assert!(empty.config.maintrack_adsorb);
        let parsed = parse_draft(br#"{"id":"D","version":1}"#, path).unwrap();
        assert!(!parsed.config.maintrack_adsorb);
    }

    #[test]
    fn a_stored_zero_duration_stays_zero() {
        let path = Path::new("draft_info.json");
        let draft = parse_draft(
            br#"{"id":"D","version":1,"materials":{"material_animations":[{"animations":[{"duration":0}]}]}}"#,
            path,
        )
        .unwrap();
        let anim = &draft.materials.material_animations[0].animations[0];
        assert_eq!(anim.duration, Some(Micros(0)));
        let value: Value = serde_json::from_slice(&write_draft(&draft).unwrap()).unwrap();
        assert_eq!(
            value["materials"]["material_animations"][0]["animations"][0]["duration"],
            0
        );
    }

    #[test]
    fn marked_spans_load_as_caption_keywords_and_stay_on_the_draft() {
        let path = Path::new("draft_info.json");
        let raw = br#"{"id":"D","version":1,"materials":{"texts":[{"id":"t","type":"subtitle","content":"so very good","subtitle_keywords":{"range":[{"location":8,"length":4,"source_type":0}]},"words":{"start_time":[0,100,200],"end_time":[100,200,300],"text":["so","very","good"]}}]}}"#;
        let draft = parse_draft(raw, path).unwrap();
        assert_eq!(draft.materials.texts[0].caption_keywords, [2]);
        let value: Value = serde_json::from_slice(&write_draft(&draft).unwrap()).unwrap();
        let text = &value["materials"]["texts"][0];
        assert_eq!(text["cutlass_caption_keywords"], serde_json::json!([2]));
        assert_eq!(
            text["subtitle_keywords"],
            serde_json::json!({"range":[{"location":8,"length":4,"source_type":0}]})
        );
    }

    /// A draft inside `count` compound clips, one in the next.
    fn nested(count: usize) -> Draft {
        let mut draft = Draft::empty("inner");
        for level in 0..count {
            let mut outer = Draft::empty(format!("d{level}"));
            outer
                .materials
                .drafts
                .push(MaterialDraft::compound("group".into(), "Group", draft));
            draft = outer;
        }
        draft
    }

    #[test]
    fn a_draft_is_written_only_as_deep_as_it_reads_back() {
        // An unoptimized read of 30 levels takes more than a test
        // thread's 2 MB of stack.
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(written_only_as_deep_as_it_reads_back)
            .unwrap()
            .join()
            .unwrap();
    }

    fn written_only_as_deep_as_it_reads_back() {
        let path = Path::new("draft_info.json");
        let mut refused = 0;
        for count in 0..40 {
            let draft = nested(count);
            let whole = serde_json::to_vec(&cutlass_model::compounds_to_file(&draft)).unwrap();
            match write_draft(&draft) {
                Ok(bytes) => {
                    assert_eq!(bytes[..bytes.len() - 1], whole[..]);
                    assert_eq!(parse_draft(&bytes, path).unwrap(), draft);
                }
                Err(error) => {
                    assert!(matches!(error, crate::StoreError::TooDeep));
                    assert!(parse_draft(&whole, path).is_err(), "{count} reads back");
                    refused += 1;
                }
            }
        }
        assert!((1..15).contains(&refused), "{refused}");
        // One level at a time, by a key this build does not know.
        for levels in 120..132 {
            let mut draft = Draft::empty("D");
            let mut value = Value::Null;
            for _ in 0..levels {
                value = Value::Array(vec![value]);
            }
            draft.rest.insert("future".to_owned(), value);
            let whole = serde_json::to_vec(&draft).unwrap();
            assert_eq!(
                write_draft(&draft).is_ok(),
                parse_draft(&whole, path).is_ok(),
                "{levels}"
            );
        }
    }

    fn limit_of(bytes: &[u8]) -> Option<JsonLimit> {
        match check_limits(bytes, Path::new("draft_info.json")) {
            Ok(()) => None,
            Err(crate::StoreError::TooLarge { limit, .. }) => Some(limit),
            Err(error) => panic!("refused for another reason: {error}"),
        }
    }

    fn string_of(len: usize) -> Vec<u8> {
        let mut bytes = vec![b'a'; len + 2];
        bytes[0] = b'"';
        bytes[len + 1] = b'"';
        bytes
    }

    fn array_of(items: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(items * 2 + 1);
        bytes.push(b'[');
        for item in 0..items {
            if item > 0 {
                bytes.push(b',');
            }
            bytes.push(b'0');
        }
        bytes.push(b']');
        bytes
    }

    #[test]
    fn a_string_at_its_bound_passes_and_one_byte_more_is_refused() {
        assert_eq!(limit_of(&string_of(MAX_STRING_BYTES)), None);
        assert_eq!(
            limit_of(&string_of(MAX_STRING_BYTES + 1)),
            Some(JsonLimit::String)
        );
    }

    #[test]
    fn a_long_key_and_a_long_escaped_string_are_refused() {
        let mut key = b"{".to_vec();
        key.extend_from_slice(&string_of(MAX_STRING_BYTES + 1));
        key.extend_from_slice(b":0}");
        assert_eq!(limit_of(&key), Some(JsonLimit::String));

        let mut escaped = b"\"".to_vec();
        for _ in 0..=MAX_STRING_BYTES {
            escaped.extend_from_slice(br"\n");
        }
        escaped.push(b'"');
        assert_eq!(limit_of(&escaped), Some(JsonLimit::String));
    }

    #[test]
    fn an_array_at_its_bound_passes_and_one_item_more_is_refused() {
        assert_eq!(limit_of(&array_of(MAX_ITEMS)), None);
        assert_eq!(limit_of(&array_of(MAX_ITEMS + 1)), Some(JsonLimit::Items));
    }

    #[test]
    fn an_object_with_too_many_members_is_refused() {
        let mut object = b"{".to_vec();
        for member in 0..=MAX_ITEMS {
            if member > 0 {
                object.push(b',');
            }
            object.extend_from_slice(br#""":0"#);
        }
        object.push(b'}');
        assert_eq!(limit_of(&object), Some(JsonLimit::Items));
    }

    /// `count` empty objects, separated.
    fn objects(count: usize) -> String {
        let mut text = "{},".repeat(count);
        text.pop();
        text
    }

    #[test]
    fn a_small_file_of_many_materials_or_clips_is_refused() {
        let half = objects(MAX_RECORDS / 2);
        // Materials, clips and what a compound holds are counted together.
        let file = |more: &str| {
            format!(
                r#"{{"materials":{{"texts":[{half}],"drafts":[{{"draft":{{"tracks":[{{"segments":[{more}]}}]}}}}]}}}}"#
            )
        };
        let rest = MAX_RECORDS / 2 - 2;
        assert_eq!(limit_of(file(&objects(rest)).as_bytes()), None);
        assert_eq!(
            limit_of(file(&objects(rest + 1)).as_bytes()),
            Some(JsonLimit::Records)
        );
        // Keyframes on a clip are not clips.
        let keys = format!(
            r#"{{"tracks":[{{"segments":[{{"keys":[{}]}}]}}]}}"#,
            objects(MAX_RECORDS + 1)
        );
        assert_eq!(limit_of(keys.as_bytes()), None);
    }

    #[test]
    fn a_file_is_held_to_what_all_its_lists_come_to() {
        let half = objects(MAX_OBJECTS / 2);
        let file = |more: usize| format!(r#"[[{half}],[{}]]"#, objects(more));
        assert_eq!(limit_of(file(MAX_OBJECTS / 2).as_bytes()), None);
        assert_eq!(
            limit_of(file(MAX_OBJECTS / 2 + 1).as_bytes()),
            Some(JsonLimit::Total)
        );
        let list = String::from_utf8(array_of(MAX_ITEMS)).unwrap();
        let lists = vec![list; MAX_VALUES / MAX_ITEMS].join(",");
        assert_eq!(
            limit_of(format!("[{lists}]").as_bytes()),
            Some(JsonLimit::Total)
        );
    }

    #[test]
    fn a_bound_is_refused_wherever_it_sits_and_through_parse_value() {
        let mut nested = br#"{"a":[{"b":"#.to_vec();
        nested.extend_from_slice(&string_of(MAX_STRING_BYTES + 1));
        nested.extend_from_slice(b"}]}");
        let error = parse_value(&nested, Path::new("project.json")).unwrap_err();
        assert!(matches!(
            error,
            crate::StoreError::TooLarge { limit: JsonLimit::String, ref path }
                if path.ends_with("project.json")
        ));
    }

    #[test]
    fn truncated_json_is_refused() {
        let path = Path::new("draft_info.json");
        let error = parse_draft(b"{", path).unwrap_err();
        assert!(matches!(error, crate::StoreError::Json { .. }));
        let error = parse_draft(b"", path).unwrap_err();
        assert!(matches!(error, crate::StoreError::Json { .. }));
        let error = parse_draft(b"[]", path).unwrap_err();
        assert!(matches!(error, crate::StoreError::Json { .. }));
    }
}
