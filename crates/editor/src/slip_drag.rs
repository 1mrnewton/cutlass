//! Slip as a drag: the clip keeps its place and length while its media
//! slides under it, the way a film strip moves behind a window. Moving the
//! strip right shows earlier footage, left later; a clip that plays its
//! file backward lays the strip the other way. The media stops at its
//! first and last frames.
//!
//! Every shell turns its finger or pointer travel into timeline
//! microseconds and asks [`SlipWindow::start_after`] for the source start;
//! the slip request itself is the session's.

use cutlass_model::{Draft, MaterialRef, Micros, SegmentId};

/// A clip's stretch of media as a slip begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlipWindow {
    /// The clip's first source frame when the slip began.
    pub from: Micros,
    /// How much source the clip shows.
    pub length: Micros,
    /// The latest source start that keeps the clip inside its media.
    pub latest: Micros,
    /// Source time per timeline time: the clip's speed.
    pub ratio: f64,
    /// The clip plays its source last frame first.
    pub backward: bool,
}

/// The stretch clip `id` can slip, or `None` for a clip with no stretch of
/// media: a still, a 3D model, a title, an effect, a compound, a clip of no length, or
/// one not on the timeline. A locked row is the caller's to refuse.
#[must_use]
pub fn slip_window(draft: &Draft, id: &SegmentId) -> Option<SlipWindow> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == id)?;
    let source = segment.source_range.as_ref()?;
    let media = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if !video.is_endless() => video.duration.0,
        Some(MaterialRef::Audio(audio)) => audio.duration.0,
        _ => return None,
    };
    let target = segment.target.duration.0;
    if target <= 0 {
        return None;
    }
    let latest = if media > 0 {
        media.saturating_sub(source.duration.0).max(0)
    } else {
        i64::MAX
    };
    Some(SlipWindow {
        from: source.start,
        length: source.duration,
        latest: Micros(latest),
        ratio: source.duration.0 as f64 / target as f64,
        backward: segment.plays_backward(&draft.materials),
    })
}

impl SlipWindow {
    /// The source start once the strip has moved `moved` microseconds of
    /// timeline to the right, held inside the media. `None` for a move that
    /// is not a number.
    #[must_use]
    pub fn start_after(&self, moved: f64) -> Option<Micros> {
        if !moved.is_finite() {
            return None;
        }
        let source = (moved * self.ratio).round();
        // The strip moves with the finger: forward, the footage left of the
        // window is earlier; backward, it is later.
        let source = if self.backward { -source } else { source };
        let wanted = (self.from.0 as f64 - source).clamp(0.0, self.latest.0 as f64);
        Some(Micros(wanted as i64))
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialAudio, MaterialVideo, MetaType, Micros, Segment, SegmentId, TimeRange,
        TrackType,
    };

    use super::{SlipWindow, slip_window};

    /// A clip playing 1 s to 3 s of a 4 s video at 1 s, a photo after it,
    /// and a sound clip of a 5 s file.
    fn draft() -> Draft {
        let mut draft = Draft::empty("draft");
        draft.materials.videos.push(MaterialVideo {
            id: "v".into(),
            path: "v.mp4".to_owned(),
            duration: Micros(4_000_000),
            ..MaterialVideo::default()
        });
        draft.materials.videos.push(MaterialVideo {
            id: "p".into(),
            kind: MetaType::Photo.as_str().to_owned(),
            path: "p.jpg".to_owned(),
            duration: Micros(3_000_000),
            ..MaterialVideo::default()
        });
        draft.materials.audios.push(MaterialAudio {
            id: "s".into(),
            path: "s.m4a".to_owned(),
            duration: Micros(5_000_000),
            ..MaterialAudio::default()
        });
        let mut clip = Segment::new("a", "v", TimeRange::new(1_000_000, 2_000_000));
        clip.source_range = Some(TimeRange::new(1_000_000, 2_000_000));
        let mut photo = Segment::new("still", "p", TimeRange::new(3_000_000, 1_000_000));
        photo.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(clip);
        draft.tracks[0].segments.push(photo);
        let mut sound = Segment::new("sound", "s", TimeRange::new(0, 1_000_000));
        sound.source_range = Some(TimeRange::new(0, 2_000_000));
        let mut row = cutlass_model::Track::main("music");
        row.kind = TrackType::Audio;
        row.segments.push(sound);
        draft.tracks.push(row);
        draft
    }

    fn window(draft: &Draft, id: &str) -> Option<SlipWindow> {
        slip_window(draft, &SegmentId::new(id))
    }

    #[test]
    fn a_video_clip_slides_inside_its_media() {
        let window = window(&draft(), "a").unwrap();
        assert_eq!(window.from, Micros(1_000_000));
        assert_eq!(window.latest, Micros(2_000_000), "4 s of media, 2 s shown");
        assert_eq!(window.start_after(-300_000.0), Some(Micros(1_300_000)));
        assert_eq!(window.start_after(300_000.0), Some(Micros(700_000)));
        assert_eq!(window.start_after(9_000_000.0), Some(Micros(0)));
        assert_eq!(window.start_after(-9_000_000.0), Some(Micros(2_000_000)));
        assert_eq!(window.start_after(0.0), Some(Micros(1_000_000)));
        assert_eq!(window.start_after(f64::NAN), None);
        assert_eq!(window.start_after(f64::INFINITY), None);
    }

    #[test]
    fn a_fast_sound_moves_its_source_by_its_speed() {
        // 2 s of source in 1 s of timeline: twice the travel.
        let window = window(&draft(), "sound").unwrap();
        assert_eq!(window.ratio, 2.0);
        assert_eq!(window.latest, Micros(3_000_000));
        assert_eq!(window.start_after(-500_000.0), Some(Micros(1_000_000)));
    }

    #[test]
    fn a_reversed_clip_slips_the_other_way() {
        let mut draft = draft();
        draft.tracks[0].segments[0].reverse = true;
        let window = window(&draft, "a").unwrap();
        assert!(window.backward);
        assert_eq!(window.start_after(300_000.0), Some(Micros(1_300_000)));
        assert_eq!(window.start_after(-9_000_000.0), Some(Micros(0)));
        // Its own reversed file plays forward: the usual way again.
        draft.materials.videos[0].reverse_path = "v-reversed.mp4".to_owned();
        let window = slip_window(&draft, &SegmentId::new("a")).unwrap();
        assert!(!window.backward);
        assert_eq!(window.start_after(300_000.0), Some(Micros(700_000)));
    }

    #[test]
    fn stills_missing_and_empty_clips_have_nothing_to_slip() {
        let mut draft = draft();
        assert_eq!(window(&draft, "still"), None);
        assert_eq!(window(&draft, "gone"), None);
        draft.tracks[0].segments[0].target.duration = Micros(0);
        assert_eq!(window(&draft, "a"), None);
        draft.tracks[0].segments[0].target.duration = Micros(2_000_000);
        draft.tracks[0].segments[0].source_range = None;
        assert_eq!(window(&draft, "a"), None);
    }

    #[test]
    fn media_of_unknown_length_only_stops_at_its_first_frame() {
        let mut draft = draft();
        draft.materials.videos[0].duration = Micros(0);
        let window = window(&draft, "a").unwrap();
        assert_eq!(window.start_after(-5_000_000.0), Some(Micros(6_000_000)));
        assert_eq!(window.start_after(5_000_000.0), Some(Micros(0)));
    }
}
