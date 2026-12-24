//! A compound clip as the reference editor stores it in a project file.
//!
//! In memory a compound clip's `material_id` names its draft material. The
//! reference editor's file names a video material there instead (type
//! `video`, the inside canvas's size, the inside draft's length, an empty
//! path, the clip's name as `material_name`, and the crop), and lists the
//! draft material in the clip's `extra_material_refs`. [`compounds_to_file`]
//! writes that layout and [`compounds_from_file`] reads it back, at any
//! depth. A file in the in-memory layout, as earlier builds wrote, reads
//! unchanged.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::draft::Draft;
use crate::id::MaterialId;
use crate::materials::{Crop, MaterialRef, MaterialVideo};

/// The crop quad the reference editor writes for the whole picture.
const WHOLE: Crop = Crop {
    upper_left_x: 0.0,
    upper_left_y: 0.0,
    upper_right_x: 1.0,
    upper_right_y: 0.0,
    lower_left_x: 0.0,
    lower_left_y: 1.0,
    lower_right_x: 1.0,
    lower_right_y: 1.0,
};

/// The size a compound's picture has: the inside canvas, or 1920×1080
/// when that has no size, as the reference editor stores it.
fn picture_size(inside: Option<&Draft>) -> (i32, i32) {
    inside
        .map(|inside| &inside.canvas_config)
        .filter(|config| config.width > 0 && config.height > 0)
        .map_or((1920, 1080), |config| (config.width, config.height))
}

/// `draft` laid out as the reference editor stores compound clips. Each
/// draft material a clip plays gets one video material, shared by every
/// clip of it; the draft's crop moves onto that video.
#[must_use]
pub fn compounds_to_file(draft: &Draft) -> Draft {
    let mut draft = draft.clone();
    to_file(&mut draft);
    draft
}

fn to_file(draft: &mut Draft) {
    for material in &mut draft.materials.drafts {
        if let Some(inside) = material.draft.as_deref_mut() {
            to_file(inside);
        }
    }
    let materials = draft.materials.by_id();
    let mut seen = HashSet::new();
    let played: Vec<MaterialId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter_map(
            |segment| match materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Draft(material)) if material.draft.is_some() => {
                    seen.insert(&material.id).then(|| material.id.clone())
                }
                _ => None,
            },
        )
        .collect();
    if played.is_empty() {
        return;
    }
    let mut taken: HashSet<String> = materials.into_keys().map(str::to_owned).collect();
    let mut places: HashMap<MaterialId, usize> = HashMap::new();
    for (place, material) in draft.materials.drafts.iter().enumerate() {
        places.entry(material.id.clone()).or_insert(place);
    }
    let mut made: HashMap<MaterialId, MaterialId> = HashMap::new();
    for id in played {
        let mut video_id = MaterialId::new(format!("{id}-video"));
        while taken.contains(video_id.as_str()) {
            video_id = MaterialId::new(format!("{video_id}-video"));
        }
        let Some(material) = places
            .get(&id)
            .and_then(|place| draft.materials.drafts.get_mut(*place))
        else {
            continue;
        };
        let inside = material.draft.as_deref();
        let (width, height) = picture_size(inside);
        let mut video = MaterialVideo::new(video_id.clone());
        video.kind = "video".to_owned();
        video.width = width;
        video.height = height;
        video.duration = inside.map(|inside| inside.duration).unwrap_or_default();
        video.crop = if material.crop == Crop::default() {
            WHOLE
        } else {
            material.crop
        };
        video.crop_ratio = "free".to_owned();
        video.crop_scale = 1.0;
        video.rest.insert(
            "material_name".to_owned(),
            Value::String(material.name.clone()),
        );
        material.crop = Crop::default();
        draft.materials.videos.push(video);
        taken.insert(video_id.as_str().to_owned());
        made.insert(id, video_id);
    }
    for segment in draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
    {
        let Some((draft_id, video_id)) = made.get_key_value(&segment.material_id) else {
            continue;
        };
        segment.material_id = video_id.clone();
        segment.extra_material_refs.retain(|id| id != draft_id);
        segment.extra_material_refs.insert(0, draft_id.clone());
    }
}

/// Read compound clips stored as the reference editor stores them back
/// into the in-memory layout: a clip whose material is a video and whose
/// extra materials hold a draft with a draft inside plays that draft. The
/// video's crop and name move onto the draft, and a video no clip uses any
/// more is dropped.
pub fn compounds_from_file(draft: &mut Draft) {
    for material in &mut draft.materials.drafts {
        if let Some(inside) = material.draft.as_deref_mut() {
            compounds_from_file(inside);
        }
    }
    if !draft
        .materials
        .drafts
        .iter()
        .any(|material| material.draft.is_some())
    {
        return;
    }
    let materials = draft.materials.by_id();
    let mut seen = HashSet::new();
    let mut moved: Vec<(MaterialId, MaterialId)> = Vec::new();
    for segment in draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
    {
        let Some(MaterialRef::Video(video)) = materials.get(segment.material_id.as_str()) else {
            continue;
        };
        let Some((at, compound)) =
            segment
                .extra_material_refs
                .iter()
                .enumerate()
                .find_map(|(at, id)| match materials.get(id.as_str()) {
                    Some(MaterialRef::Draft(material)) if material.draft.is_some() => {
                        Some((at, &material.id))
                    }
                    _ => None,
                })
        else {
            continue;
        };
        segment.extra_material_refs.remove(at);
        segment.material_id = compound.clone();
        if seen.insert((compound, &video.id)) {
            moved.push((compound.clone(), video.id.clone()));
        }
    }
    let mut videos: HashMap<MaterialId, usize> = HashMap::new();
    for (place, video) in draft.materials.videos.iter().enumerate() {
        videos.entry(video.id.clone()).or_insert(place);
    }
    let mut places: HashMap<MaterialId, usize> = HashMap::new();
    for (place, material) in draft.materials.drafts.iter().enumerate() {
        places.entry(material.id.clone()).or_insert(place);
    }
    for (draft_id, video_id) in &moved {
        let Some(video) = videos
            .get(video_id)
            .and_then(|place| draft.materials.videos.get(*place))
        else {
            continue;
        };
        let crop = video.crop;
        if let Some(material) = places
            .get(draft_id)
            .and_then(|place| draft.materials.drafts.get_mut(*place))
        {
            if crop != WHOLE && crop != Crop::default() {
                material.crop = crop;
            }
            if material.name.is_empty() {
                material.name = video
                    .rest
                    .get("material_name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
            }
        }
    }
    let mut dropped: HashSet<&MaterialId> = moved.iter().map(|(_, video_id)| video_id).collect();
    for segment in draft.tracks.iter().flat_map(|track| &track.segments) {
        dropped.remove(&segment.material_id);
        for id in &segment.extra_material_refs {
            dropped.remove(id);
        }
    }
    draft
        .materials
        .videos
        .retain(|video| !dropped.contains(&video.id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::MaterialDraft;
    use crate::segment::Segment;
    use crate::time::TimeRange;

    fn with_compound() -> Draft {
        let mut inside = Draft::empty("inside");
        inside.canvas_config.width = 1080;
        inside.canvas_config.height = 1920;
        inside.duration = crate::time::Micros(4_000_000);
        let mut draft = Draft::empty("D");
        draft.materials.drafts.push(MaterialDraft::compound(
            "nest".into(),
            "Compound clip1",
            inside,
        ));
        for (id, start) in [("a", 0), ("b", 4_000_000)] {
            let mut segment = Segment::new(id, "nest", TimeRange::new(start, 4_000_000));
            segment.extra_material_refs.push("speed".into());
            draft.tracks[0].segments.push(segment);
        }
        draft
    }

    #[test]
    fn a_compound_is_written_as_a_video_that_names_its_draft() {
        let mut draft = with_compound();
        draft.materials.drafts[0].crop = Crop {
            upper_right_x: 0.5,
            lower_right_x: 0.5,
            lower_left_y: 1.0,
            lower_right_y: 1.0,
            ..Crop::default()
        };
        let file = compounds_to_file(&draft);
        assert_eq!(file.materials.videos.len(), 1);
        let video = &file.materials.videos[0];
        assert_eq!(video.id.as_str(), "nest-video");
        assert_eq!(video.kind, "video");
        assert_eq!((video.width, video.height), (1080, 1920));
        assert_eq!(video.duration.0, 4_000_000);
        assert!(video.path.is_empty());
        assert_eq!(video.crop.upper_right_x, 0.5);
        assert_eq!(video.rest["material_name"], "Compound clip1");
        assert_eq!(file.materials.drafts[0].crop, Crop::default());
        for segment in &file.tracks[0].segments {
            assert_eq!(segment.material_id.as_str(), "nest-video");
            let refs: Vec<&str> = segment
                .extra_material_refs
                .iter()
                .map(MaterialId::as_str)
                .collect();
            assert_eq!(refs, ["nest", "speed"]);
        }
        // Reading it back gives the draft as it was.
        let mut back = file;
        compounds_from_file(&mut back);
        assert_eq!(back, draft);
    }

    #[test]
    fn a_whole_picture_and_an_inside_with_no_canvas_are_written_as_the_reference_does() {
        let mut draft = with_compound();
        let inside = draft.materials.drafts[0].draft.as_deref_mut().unwrap();
        inside.canvas_config.width = 0;
        let file = compounds_to_file(&draft);
        let video = &file.materials.videos[0];
        assert_eq!((video.width, video.height), (1920, 1080));
        assert_eq!(video.crop, WHOLE);
        let mut back = file;
        compounds_from_file(&mut back);
        assert_eq!(back, draft);
    }

    #[test]
    fn a_draft_in_the_memory_layout_reads_unchanged() {
        let draft = with_compound();
        let mut read = draft.clone();
        compounds_from_file(&mut read);
        assert_eq!(read, draft);
    }

    #[test]
    fn a_reference_compound_takes_its_name_from_the_video() {
        let mut file = compounds_to_file(&with_compound());
        file.materials.drafts[0].name.clear();
        file.materials.videos[0].rest.insert(
            "material_name".to_owned(),
            Value::String("Compound clip7".to_owned()),
        );
        compounds_from_file(&mut file);
        assert_eq!(file.materials.drafts[0].name, "Compound clip7");
        assert!(file.materials.videos.is_empty());
        assert_eq!(file.tracks[0].segments[0].material_id.as_str(), "nest");
    }

    /// Every clip is looked up at once, not one walk of the materials each:
    /// this many took minutes to open and to save.
    #[test]
    fn a_project_of_many_compounds_is_read_and_written_in_one_pass() {
        const COUNT: usize = 40_000;
        let mut draft = Draft::empty("D");
        for index in 0..COUNT {
            let id = format!("nest-{index}");
            draft.materials.drafts.push(MaterialDraft::compound(
                id.as_str().into(),
                &id,
                Draft::empty("inside"),
            ));
            let start = i64::try_from(index).unwrap() * 1_000;
            draft.tracks[0].segments.push(Segment::new(
                format!("clip-{index}"),
                id.as_str(),
                TimeRange::new(start, 1_000),
            ));
        }
        let started = std::time::Instant::now();
        let mut back = compounds_to_file(&draft);
        assert_eq!(back.materials.videos.len(), COUNT);
        compounds_from_file(&mut back);
        assert!(started.elapsed() < std::time::Duration::from_secs(20));
        assert!(back == draft);
    }

    #[test]
    fn every_id_is_found_as_one_lookup_finds_it() {
        let mut draft = with_compound();
        // One id in two pools, twice in one, in a pool this model does not
        // list, and none at all.
        for (id, kind) in [("nest", "a"), ("twice", "b"), ("twice", "c"), ("", "d")] {
            let mut video = MaterialVideo::new(id);
            video.kind = kind.to_owned();
            draft.materials.videos.push(video);
        }
        draft.materials.extra_pools.insert(
            "later".to_owned(),
            serde_json::json!([{"id": "late"}, {"id": "twice"}, {}]),
        );
        let all = draft.materials.by_id();
        for id in ["nest", "twice", "late", "", "gone"] {
            assert_eq!(all.get(id).copied(), draft.materials.get(id), "{id}");
        }
        assert_eq!(all.len(), 3);
    }

    /// Every save and open lays the draft out this way. With a look through
    /// the materials for each clip, this takes many times the bound in a
    /// debug build.
    #[test]
    fn a_very_long_captioned_project_is_laid_out_and_read_at_once() {
        let mut draft = with_compound();
        let mut captions = crate::track::Track::main("captions");
        captions.kind = crate::TrackType::Text;
        for at in 0..50_000 {
            let id = format!("text{at}");
            let text = crate::materials::MaterialText::new(id.as_str());
            draft.materials.texts.push(text);
            let span = TimeRange::new(at * 1_000_000, 900_000);
            captions
                .segments
                .push(Segment::new(format!("caption{at}"), id, span));
        }
        draft.tracks.push(captions);
        let quickest = (0..3)
            .map(|_| {
                let started = std::time::Instant::now();
                let mut file = compounds_to_file(&draft);
                compounds_from_file(&mut file);
                let took = started.elapsed();
                assert_eq!(file, draft);
                took
            })
            .min()
            .unwrap();
        assert!(quickest < std::time::Duration::from_secs(2), "{quickest:?}");
    }
}
