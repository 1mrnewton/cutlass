//! What the launch list needs of a project's or a template's folder.
//!
//! A card shows a name, a length, a shape and what a template asks for, and
//! the list is read while the window draws. Reading the whole folder for
//! that builds the cut twice over, with every key this build does not name,
//! so a large project cost gigabytes to list. This reads the top draft file
//! alone, passes over every key a card says nothing of, and gives a draft
//! that holds the rest, so a card is worked out by the same rules as
//! everywhere else.

use std::path::Path;

use cutlass_model::{
    CanvasConfig, Draft, MaterialDraft, MaterialId, MaterialVideo, Micros, Segment, SegmentId,
    TemplateMark, TimeRange, Track,
};
use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::folder::{BIZ_CONFIG_FILE, DRAFT_FILE, Folder, opens_as_template, read_optional};
use crate::json::{parse_struct, parse_value};

/// The draft of the folder at `path` with what a card says of it and
/// nothing else, and whether the project opens as the template it was made
/// from. When the top file does not read, the whole folder is, as the copy
/// that stands in for a damaged one is found there.
pub(crate) fn read_card(path: &Path) -> Option<(Draft, bool)> {
    light(path).or_else(|| {
        let folder = Folder::read(path).ok()?;
        let as_template = folder.opens_as_template();
        Some((folder.draft, as_template))
    })
}

fn light(path: &Path) -> Option<(Draft, bool)> {
    let file = path.join(DRAFT_FILE);
    let cut: Cut = parse_struct(&read_optional(&file).ok()??, &file).ok()?;
    let draft = cut.into_draft();
    // The settings are read only for a draft they can say something of.
    let as_template = opens_as_template(&draft, None) && {
        let file = path.join(BIZ_CONFIG_FILE);
        let settings = read_optional(&file).ok()?;
        let settings = settings.and_then(|bytes| parse_value(&bytes, &file).ok());
        opens_as_template(&draft, settings.as_ref())
    };
    Some((draft, as_template))
}

/// The keys of a draft file a card needs.
#[derive(Deserialize)]
struct Cut {
    id: String,
    /// Without one the file is not a draft.
    version: i64,
    #[serde(default)]
    name: String,
    #[serde(default)]
    duration: Micros,
    #[serde(default)]
    canvas_config: Canvas,
    #[serde(default)]
    tracks: Vec<Row>,
    #[serde(default)]
    materials: Pools,
}

#[derive(Default, Deserialize)]
struct Canvas {
    width: Option<i32>,
    height: Option<i32>,
}

#[derive(Deserialize)]
struct Row {
    #[serde(default)]
    segments: Vec<Clip>,
}

#[derive(Deserialize)]
struct Clip {
    id: SegmentId,
    #[serde(default)]
    material_id: MaterialId,
    #[serde(rename = "target_timerange")]
    target: Span,
    #[serde(default, rename = "source_timerange")]
    source: Option<Span>,
    #[serde(default)]
    extra_material_refs: Vec<MaterialId>,
    #[serde(default, rename = "cutlass_template")]
    mark: Option<TemplateMark>,
}

#[derive(Deserialize)]
struct Span {
    start: Micros,
    duration: Micros,
}

#[derive(Default, Deserialize)]
struct Pools {
    #[serde(default)]
    videos: Vec<Video>,
    #[serde(default)]
    drafts: Vec<Inside>,
}

#[derive(Deserialize)]
struct Video {
    id: MaterialId,
    #[serde(default, rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct Inside {
    #[serde(default)]
    id: MaterialId,
    #[serde(default, rename = "cutlass_template")]
    template: bool,
    #[serde(default)]
    draft: Option<IgnoredAny>,
}

impl Cut {
    fn into_draft(self) -> Draft {
        let mut draft = Draft::empty(self.id);
        draft.version = self.version;
        draft.name = self.name;
        draft.duration = self.duration;
        let whole = CanvasConfig::default();
        draft.canvas_config.width = self.canvas_config.width.unwrap_or(whole.width);
        draft.canvas_config.height = self.canvas_config.height.unwrap_or(whole.height);
        draft.tracks = self.tracks.into_iter().map(Row::into_track).collect();
        for Video { id, kind } in self.materials.videos {
            let mut video = MaterialVideo::new(id);
            video.kind = kind;
            draft.materials.videos.push(video);
        }
        for inside in self.materials.drafts {
            // What is inside is not looked into, only that there is one.
            let within = inside.draft.map(|_| Box::new(Draft::empty("inside")));
            draft.materials.drafts.push(MaterialDraft {
                id: inside.id,
                template: inside.template,
                draft: within,
                ..MaterialDraft::default()
            });
        }
        cutlass_model::compounds_from_file(&mut draft);
        draft
    }
}

impl Row {
    fn into_track(self) -> Track {
        let mut track = Track::main("row");
        track.segments = self.segments.into_iter().map(Clip::into_segment).collect();
        track
    }
}

impl Clip {
    fn into_segment(self) -> Segment {
        let range = |span: Span| TimeRange::new(span.start.0, span.duration.0);
        let mut segment = Segment::new(self.id, self.material_id, range(self.target));
        segment.source_range = self.source.map(range);
        segment.extra_material_refs = self.extra_material_refs;
        segment.template_mark = self.mark;
        segment
    }
}

#[cfg(test)]
mod tests;
