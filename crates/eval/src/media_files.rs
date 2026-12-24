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

use crate::nested::{NestedClip, played_clips};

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
/// text, a shape, an effect. So are the clips in the part of a compound
/// clip that is trimmed off it. A clip played twice is listed once.
#[must_use]
pub fn media_files(
    draft: &Draft,
    root: Option<&Path>,
    range: Option<&TimeRange>,
) -> Vec<MediaFile> {
    files(draft, root, range, |clip| drawn(clip) || heard(clip))
}

/// [`media_files`] for a picture of `range` alone: the files of the clips
/// it draws. A sound that is heard there is not one of them, so a picture
/// written without sound says nothing of a song.
#[must_use]
pub fn drawn_files(
    draft: &Draft,
    root: Option<&Path>,
    range: Option<&TimeRange>,
) -> Vec<MediaFile> {
    files(draft, root, range, drawn)
}

/// [`media_files`] for the sound of `range` alone: the files of the clips
/// heard there. A video on a muted row and a photo are not among them.
#[must_use]
pub fn heard_files(
    draft: &Draft,
    root: Option<&Path>,
    range: Option<&TimeRange>,
) -> Vec<MediaFile> {
    files(draft, root, range, heard)
}

/// Whether `clip` puts a picture on screen. A sound has nothing to draw.
fn drawn(clip: &NestedClip<'_>) -> bool {
    clip.drawn
        && !matches!(
            clip.draft.materials.get(clip.segment.material_id.as_str()),
            Some(MaterialRef::Audio(_))
        )
}

/// Whether `clip` puts sound in the mix. A photo has none to give.
fn heard(clip: &NestedClip<'_>) -> bool {
    clip.heard
        && !matches!(
            clip.draft.materials.get(clip.segment.material_id.as_str()),
            Some(MaterialRef::Video(video)) if video.is_still()
        )
}

fn files(
    draft: &Draft,
    root: Option<&Path>,
    range: Option<&TimeRange>,
    plays: impl Fn(&NestedClip<'_>) -> bool,
) -> Vec<MediaFile> {
    let mut files: Vec<MediaFile> = Vec::new();
    for clip in played_clips(draft, range) {
        if !plays(&clip) {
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

    /// A row of sound under the draft's rows, holding `id` for a second.
    fn add_sound(draft: &mut Draft, id: &str, path: &str) {
        let mut row = Track::main(id);
        row.kind = TrackType::Audio;
        draft.tracks.push(row);
        draft.materials.audios.push(MaterialAudio {
            id: id.into(),
            path: path.into(),
            ..MaterialAudio::default()
        });
        let mut sound = Segment::new(id, id, TimeRange::new(0, 1_000_000));
        sound.source_range = Some(TimeRange::new(0, 1_000_000));
        let last = draft.tracks.len() - 1;
        draft.tracks[last].segments.push(sound);
    }

    #[test]
    fn a_picture_lists_what_is_drawn_and_the_sound_what_is_heard() {
        let mut draft = one_clip("film", "/nowhere/film.mp4");
        add_sound(&mut draft, "song", "/nowhere/song.wav");
        // A video on a muted row: seen, not heard.
        let mut muted = Track::main("muted");
        muted.attribute = TrackAttribute(TrackAttribute::MUTE);
        draft.tracks.push(muted);
        add_video(&mut draft, 2, "quiet", "/nowhere/quiet.mp4", 0);
        // A photo has no sound to give.
        draft.materials.videos.push(MaterialVideo {
            id: "photo".into(),
            kind: cutlass_model::MetaType::Photo.as_str().into(),
            path: "/nowhere/photo.jpg".into(),
            ..MaterialVideo::default()
        });
        let mut photo = Segment::new("photo", "photo", TimeRange::new(0, 1_000_000));
        photo.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(photo);
        // A hidden row whose sound still plays.
        let mut hidden = Track::main("hidden");
        hidden.attribute = TrackAttribute(TrackAttribute::HIDE);
        draft.tracks.push(hidden);
        add_video(&mut draft, 3, "voice", "/nowhere/voice.mp4", 0);

        let range = TimeRange::new(0, 500_000);
        assert_eq!(
            ids(&drawn_files(&draft, None, Some(&range))),
            ["film", "photo", "quiet"]
        );
        assert_eq!(
            ids(&heard_files(&draft, None, Some(&range))),
            ["film", "song", "voice"]
        );
        assert_eq!(
            ids(&media_files(&draft, None, Some(&range))),
            ["film", "photo", "song", "quiet", "voice"]
        );
        // Without a range the same holds: nothing hidden is drawn.
        assert_eq!(
            ids(&drawn_files(&draft, None, None)),
            ["film", "photo", "quiet"]
        );
        assert_eq!(
            ids(&heard_files(&draft, None, None)),
            ["film", "song", "voice"]
        );
    }

    #[test]
    fn a_clip_in_the_part_trimmed_off_a_compound_clip_is_left_out() {
        let mut inner = one_clip("kept", "/nowhere/kept.mp4");
        add_video(&mut inner, 0, "cut", "/nowhere/cut.mp4", 1_000_000);
        let mut draft = Draft::empty("outer");
        draft.materials.drafts.push(MaterialDraft {
            id: "compound".into(),
            draft: Some(Box::new(inner)),
            ..MaterialDraft::default()
        });
        // The compound plays the first 0.8 s of what is in it.
        let mut segment = Segment::new("a", "compound", TimeRange::new(0, 800_000));
        segment.source_range = Some(TimeRange::new(0, 800_000));
        draft.tracks[0].segments.push(segment);
        assert_eq!(ids(&media_files(&draft, None, None)), ["kept"]);
        assert_eq!(
            ids(&drawn_files(&draft, None, Some(&TimeRange::new(0, 1)))),
            ["kept"]
        );
        // Trimmed on to the second clip, both play.
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(500_000, 800_000));
        assert_eq!(ids(&media_files(&draft, None, None)), ["kept", "cut"]);
        // With no stretch named, all of it plays.
        draft.tracks[0].segments[0].source_range = None;
        assert_eq!(ids(&media_files(&draft, None, None)), ["kept", "cut"]);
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
