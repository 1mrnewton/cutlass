//! The files the clips of a draft play from, so whoever writes a film can
//! say which of them are gone.
//!
//! A clip whose file is missing draws nothing and is silent, in the preview
//! and in an export alike. The preview shows the hole. An export has no one
//! watching, so it asks here which files it plays and names the clips it
//! wrote without one.

use std::path::{Path, PathBuf};

use cutlass_engine::{EngineError, segment_plan_in};
use cutlass_model::{Draft, MaterialRef, SegmentId, TimeRange};

use crate::nested::nested_clips;

/// A file a clip plays its picture or its sound from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaFile {
    /// The clip, which may be inside a compound clip.
    pub segment_id: SegmentId,
    /// Where the clip's file is looked for: as the reader resolves it, or
    /// as the draft stores it when it resolves nowhere in the project.
    pub path: PathBuf,
}

impl MediaFile {
    /// Whether no file is there to open.
    #[must_use]
    pub fn is_missing(&self) -> bool {
        !self.path.is_file()
    }
}

/// The file of every clip `draft` draws or sounds in `range`, or without a
/// range anywhere, compound clips gone into all the way down. A clip that is
/// hidden and silent is left out, and so is one that plays from no file: a
/// text, a shape, an effect. A clip played twice is listed once.
#[must_use]
pub fn media_files(
    draft: &Draft,
    root: Option<&Path>,
    range: Option<&TimeRange>,
) -> Vec<MediaFile> {
    let mut files: Vec<MediaFile> = Vec::new();
    for clip in nested_clips(draft, range) {
        // A sound has nothing to draw: on a muted row it plays nothing.
        let sound_only = matches!(
            clip.draft.materials.get(clip.segment.material_id.as_str()),
            Some(MaterialRef::Audio(_))
        );
        if !clip.heard && (sound_only || !clip.drawn) {
            continue;
        }
        let path = match segment_plan_in(clip.draft, &clip.segment.id, root) {
            Ok(plan) => plan.path,
            // Stored, and nowhere in the project.
            Err(EngineError::MissingFile { path }) if !path.as_os_str().is_empty() => path,
            Err(_) => continue,
        };
        let file = MediaFile {
            segment_id: clip.segment.id.clone(),
            path,
        };
        if !files.contains(&file) {
            files.push(file);
        }
    }
    files
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        MaterialAudio, MaterialDraft, MaterialVideo, Segment, Track, TrackAttribute, TrackType,
    };

    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("cutlass-media-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A draft with one clip on its main row playing `path`.
    fn one_clip(id: &str, path: &str) -> Draft {
        let mut draft = Draft::empty(id);
        add_video(&mut draft, 0, id, path, 0);
        draft
    }

    fn add_video(draft: &mut Draft, track: usize, id: &str, path: &str, start: i64) {
        draft.materials.videos.push(MaterialVideo {
            id: id.into(),
            path: path.into(),
            ..MaterialVideo::default()
        });
        let range = TimeRange::new(start, 1_000_000);
        let mut segment = Segment::new(id, id, range);
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[track].segments.push(segment);
    }

    fn ids(files: &[MediaFile]) -> Vec<&str> {
        files.iter().map(|file| file.segment_id.as_str()).collect()
    }

    #[test]
    fn a_file_that_is_there_is_listed_and_one_that_is_gone_is_missing() {
        let root = temp("gone");
        std::fs::write(root.join("here.mp4"), b"x").unwrap();
        let mut draft = one_clip("here", "here.mp4");
        add_video(&mut draft, 0, "gone", "gone.mp4", 1_000_000);
        let files = media_files(&draft, Some(&root), None);
        assert_eq!(ids(&files), ["here", "gone"]);
        assert_eq!(
            files[0].path.canonicalize().unwrap(),
            root.join("here.mp4").canonicalize().unwrap()
        );
        assert!(!files[0].is_missing());
        assert!(files[1].is_missing());
        assert!(files[1].path.ends_with("gone.mp4"));
        // Renamed away while the project is open.
        std::fs::rename(root.join("here.mp4"), root.join("moved.mp4")).unwrap();
        assert!(files[0].is_missing());
        // A folder where the file was is no file.
        std::fs::create_dir(root.join("here.mp4")).unwrap();
        assert!(files[0].is_missing());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn only_the_clips_played_in_the_range_are_listed() {
        let mut draft = one_clip("first", "/nowhere/first.mp4");
        add_video(&mut draft, 0, "second", "/nowhere/second.mp4", 1_000_000);
        let first = TimeRange::new(0, 500_000);
        assert_eq!(ids(&media_files(&draft, None, Some(&first))), ["first"]);
        let both = TimeRange::new(900_000, 200_000);
        assert_eq!(
            ids(&media_files(&draft, None, Some(&both))),
            ["first", "second"]
        );
        let after = TimeRange::new(5_000_000, 1_000_000);
        assert!(media_files(&draft, None, Some(&after)).is_empty());
    }

    #[test]
    fn a_clip_with_no_file_or_neither_seen_nor_heard_is_left_out() {
        let mut draft = one_clip("shown", "/nowhere/shown.mp4");
        // A clip whose material names no file: a text, a shape.
        let range = TimeRange::new(0, 1_000_000);
        draft.tracks[0]
            .segments
            .push(Segment::new("text", "no-such-material", range.clone()));
        // A hidden row of pictures, with the sound taken off them.
        let mut hidden = Track::main("hidden");
        hidden.attribute = TrackAttribute(TrackAttribute::HIDE | TrackAttribute::MUTE);
        draft.tracks.push(hidden);
        add_video(&mut draft, 1, "unseen", "/nowhere/unseen.mp4", 0);
        // A muted row of sound.
        let mut muted = Track::main("muted");
        muted.kind = TrackType::Audio;
        muted.attribute = TrackAttribute(TrackAttribute::MUTE);
        draft.tracks.push(muted);
        draft.materials.audios.push(MaterialAudio {
            id: "unheard".into(),
            path: "/nowhere/unheard.wav".into(),
            ..MaterialAudio::default()
        });
        let mut sound = Segment::new("unheard", "unheard", range);
        sound.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[2].segments.push(sound);
        assert_eq!(ids(&media_files(&draft, None, None)), ["shown"]);
        // Heard again, it is listed.
        draft.tracks[2].attribute = TrackAttribute(0);
        assert_eq!(ids(&media_files(&draft, None, None)), ["shown", "unheard"]);
    }

    #[test]
    fn a_clip_inside_a_compound_clip_is_listed_once() {
        let inner = one_clip("inside", "/nowhere/inside.mp4");
        let mut draft = Draft::empty("outer");
        draft.materials.drafts.push(MaterialDraft {
            id: "compound".into(),
            draft: Some(Box::new(inner)),
            ..MaterialDraft::default()
        });
        for (id, start) in [("a", 0), ("b", 1_000_000)] {
            let mut segment = Segment::new(id, "compound", TimeRange::new(start, 1_000_000));
            segment.source_range = Some(TimeRange::new(0, 1_000_000));
            draft.tracks[0].segments.push(segment);
        }
        let files = media_files(&draft, None, None);
        assert_eq!(ids(&files), ["inside"]);
        assert!(files[0].is_missing());
    }

    #[test]
    fn a_path_that_leaves_the_project_is_named_and_missing() {
        let root = temp("outside");
        let draft = one_clip("out", "../../etc/hosts");
        let files = media_files(&draft, Some(&root), None);
        assert_eq!(ids(&files), ["out"]);
        // Named as stored: the reader opens nothing outside the project.
        assert_eq!(files[0].path, Path::new("../../etc/hosts"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
