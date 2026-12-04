//! Slip on the timeline: Option-drag a clip's body and it keeps its place
//! and length while its media slides under it, the way a film strip moves
//! behind a window. Dragging right shows earlier footage, left later; a
//! clip that plays backward lays its strip the other way, so right shows
//! later footage of the file and left earlier. Each
//! frame of the drag is a slip request, folded into one undo step while
//! the pointer is held, so the viewer shows the new frames as they come.

use cutlass_model::{MaterialRef, Micros, SegmentId};
use cutlass_session::Request;

use super::{Shell, ShellError};

/// A slip under way.
pub(super) struct SlipDrag {
    id: SegmentId,
    /// The clip's first source frame when the drag began.
    from: i64,
    /// The source start the last frame of the drag asked for.
    last: i64,
    /// The latest source start that keeps the clip inside its media.
    latest: i64,
    /// Source time per timeline time: the clip's speed.
    ratio: f64,
    /// The clip plays its source last frame first.
    backward: bool,
}

impl Shell {
    /// Start slipping `id`, as Option is held when a body drag starts.
    /// False, and nothing held, for a clip with no stretch of media to
    /// slip: a still, a title, an effect, or a clip on a locked lane.
    pub fn begin_slip(&mut self, id: SegmentId) -> bool {
        self.slip_drag = None;
        if self.refuse_locked(&id).is_err() {
            return false;
        }
        let Some(draft) = self.draft() else {
            return false;
        };
        let Some(segment) = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == id)
        else {
            return false;
        };
        let Some(source) = segment.source_range.as_ref() else {
            return false;
        };
        let length = match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) if !video.is_still() => video.duration.0,
            Some(MaterialRef::Audio(audio)) => audio.duration.0,
            _ => return false,
        };
        let target = segment.target.duration.0;
        if target <= 0 {
            return false;
        }
        let backward = segment.plays_backward(&draft.materials);
        let latest = if length > 0 {
            length.saturating_sub(source.duration.0).max(0)
        } else {
            i64::MAX
        };
        self.slip_drag = Some(SlipDrag {
            id,
            from: source.start.0,
            last: source.start.0,
            latest,
            ratio: source.duration.0 as f64 / target as f64,
            backward,
        });
        true
    }

    /// The clip `id` is being slipped.
    #[must_use]
    pub fn slipping(&self, id: &SegmentId) -> bool {
        self.slip_drag.as_ref().is_some_and(|drag| &drag.id == id)
    }

    /// How far the slip under way has moved `id`'s media, in source
    /// microseconds: positive plays later footage.
    #[must_use]
    pub fn slip_shift(&self, id: &SegmentId) -> Option<i64> {
        self.slip_drag
            .as_ref()
            .filter(|drag| &drag.id == id)
            .map(|drag| drag.last - drag.from)
    }

    /// Follow the pointer `dx` points right of where the slip began. The
    /// media stops at its first and last frames; a frame that asks for the
    /// source start already there writes nothing.
    pub fn slip_drag_to(&mut self, id: &SegmentId, dx: f64) -> Result<(), ShellError> {
        let Some(drag) = self.slip_drag.as_ref().filter(|drag| &drag.id == id) else {
            return Ok(());
        };
        if !dx.is_finite() || !self.pixel_size.is_finite() || self.pixel_size <= 0.0 {
            return Ok(());
        }
        let moved = (dx / self.pixel_size * drag.ratio).round();
        // The strip moves with the pointer: forward, the footage left of the
        // window is earlier; backward, it is later.
        let moved = if drag.backward { -moved } else { moved };
        let wanted = (drag.from as f64 - moved).clamp(0.0, drag.latest as f64) as i64;
        if wanted == drag.last {
            return Ok(());
        }
        self.apply(Request::Slip {
            segment_id: id.clone(),
            source_start: Micros(wanted),
        })?;
        if let Some(drag) = self.slip_drag.as_mut() {
            drag.last = wanted;
        }
        Ok(())
    }

    /// Let go of the slip: the media stays where the drag left it.
    pub fn end_slip(&mut self) {
        self.slip_drag = None;
    }

    /// Escape during a slip: the media goes back where it was, inside the
    /// same undo step, and the release that follows does nothing.
    pub fn escape_slip(&mut self) -> Result<(), ShellError> {
        let Some(drag) = self.slip_drag.take() else {
            return Ok(());
        };
        if drag.last != drag.from {
            self.apply(Request::Slip {
                segment_id: drag.id,
                source_start: Micros(drag.from),
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialId, MaterialVideo, MetaType, Micros, Segment, SegmentId, TimeRange,
    };
    use cutlass_store::Folder;

    use crate::shell::Shell;
    use crate::shell::tests::{Temp, shell};

    /// A clip playing 1 s to 3 s of a 4 s video, at 1 s on the timeline,
    /// and a photo after it.
    fn opened(temp: &Temp) -> Shell {
        opened_with(temp, |_| {})
    }

    /// The same, with `change` made to the draft before it is opened.
    fn opened_with(temp: &Temp, change: impl FnOnce(&mut Draft)) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.materials.videos.push(MaterialVideo {
            id: MaterialId::new("v"),
            path: "v.mp4".to_owned(),
            duration: Micros(4_000_000),
            ..MaterialVideo::default()
        });
        draft.materials.videos.push(MaterialVideo {
            id: MaterialId::new("p"),
            kind: MetaType::Photo.as_str().to_owned(),
            path: "p.jpg".to_owned(),
            duration: Micros(3_000_000),
            ..MaterialVideo::default()
        });
        let mut clip = Segment::new("a", "v", TimeRange::new(1_000_000, 2_000_000));
        clip.source_range = Some(TimeRange::new(1_000_000, 2_000_000));
        let mut photo = Segment::new("still", "p", TimeRange::new(3_000_000, 1_000_000));
        photo.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(clip);
        draft.tracks[0].segments.push(photo);
        change(&mut draft);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    fn source_start(desktop: &Shell) -> i64 {
        desktop.draft().unwrap().tracks[0].segments[0]
            .source_range
            .as_ref()
            .unwrap()
            .start
            .0
    }

    /// Points for `time` microseconds of timeline at the current zoom.
    fn points(desktop: &Shell, time: i64) -> f64 {
        time as f64 * desktop.pixel_size()
    }

    #[test]
    fn a_slip_drag_follows_the_pointer_and_undoes_in_one_step() {
        let temp = Temp::new();
        let mut desktop = opened(&temp);
        let id = SegmentId::new("a");
        let before = desktop.draft().unwrap().tracks[0].segments[0].clone();
        desktop.select(Some(id.clone()));
        assert!(desktop.begin_slip(id.clone()));
        desktop.hold_edits(true);
        // Left shows later footage, right earlier, as a strip under a window.
        let left = -points(&desktop, 300_000);
        desktop.slip_drag_to(&id, left).unwrap();
        assert_eq!(source_start(&desktop), 1_300_000);
        let further = -points(&desktop, 700_000);
        desktop.slip_drag_to(&id, further).unwrap();
        assert_eq!(source_start(&desktop), 1_700_000);
        assert_eq!(desktop.slip_shift(&id), Some(700_000));
        desktop.hold_edits(false);
        desktop.end_slip();
        let after = &desktop.draft().unwrap().tracks[0].segments[0];
        assert_eq!(after.target, before.target, "same place, same length");
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments[0], before);
    }

    #[test]
    fn a_slip_drag_stops_at_the_first_and_last_frames() {
        let temp = Temp::new();
        let mut desktop = opened(&temp);
        let id = SegmentId::new("a");
        desktop.select(Some(id.clone()));
        assert!(desktop.begin_slip(id.clone()));
        desktop.hold_edits(true);
        let right = points(&desktop, 9_000_000);
        desktop.slip_drag_to(&id, right).unwrap();
        assert_eq!(source_start(&desktop), 0);
        let left = -points(&desktop, 9_000_000);
        desktop.slip_drag_to(&id, left).unwrap();
        assert_eq!(source_start(&desktop), 2_000_000, "4 s of media, 2 s shown");
        desktop.slip_drag_to(&id, f64::NAN).unwrap();
        assert_eq!(source_start(&desktop), 2_000_000);
    }

    #[test]
    fn a_reversed_clip_slips_the_other_way() {
        // It plays 3 s down to 1 s, so the strip under the window runs
        // backward: dragging right brings in later footage of the file.
        let temp = Temp::new();
        let mut desktop = opened_with(&temp, |draft| {
            draft.tracks[0].segments[0].reverse = true;
        });
        let id = SegmentId::new("a");
        desktop.select(Some(id.clone()));
        assert!(desktop.begin_slip(id.clone()));
        desktop.hold_edits(true);
        let right = points(&desktop, 300_000);
        desktop.slip_drag_to(&id, right).unwrap();
        assert_eq!(source_start(&desktop), 1_300_000);
        assert_eq!(desktop.slip_shift(&id), Some(300_000));
        let far_left = -points(&desktop, 9_000_000);
        desktop.slip_drag_to(&id, far_left).unwrap();
        assert_eq!(source_start(&desktop), 0, "stops at the first frame");
        desktop.hold_edits(false);
        desktop.end_slip();
    }

    #[test]
    fn a_clip_with_its_own_reversed_file_slips_forward() {
        // That file plays forward, so the strip runs the usual way.
        let temp = Temp::new();
        let mut desktop = opened_with(&temp, |draft| {
            draft.tracks[0].segments[0].reverse = true;
            draft.materials.videos[0].reverse_path = "v-reversed.mp4".to_owned();
        });
        let id = SegmentId::new("a");
        desktop.select(Some(id.clone()));
        assert!(desktop.begin_slip(id.clone()));
        desktop.hold_edits(true);
        let right = points(&desktop, 300_000);
        desktop.slip_drag_to(&id, right).unwrap();
        assert_eq!(source_start(&desktop), 700_000);
        desktop.hold_edits(false);
        desktop.end_slip();
    }

    #[test]
    fn a_still_and_a_missing_clip_do_not_slip() {
        let temp = Temp::new();
        let mut desktop = opened(&temp);
        assert!(!desktop.begin_slip(SegmentId::new("still")));
        assert!(!desktop.begin_slip(SegmentId::new("gone")));
        assert!(!desktop.slipping(&SegmentId::new("still")));
        let still = SegmentId::new("still");
        desktop.slip_drag_to(&still, 50.0).unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[1].source_range,
            Some(TimeRange::new(0, 1_000_000))
        );
    }

    #[test]
    fn escape_puts_the_media_back() {
        let temp = Temp::new();
        let mut desktop = opened(&temp);
        let id = SegmentId::new("a");
        desktop.select(Some(id.clone()));
        assert!(desktop.begin_slip(id.clone()));
        desktop.hold_edits(true);
        let left = -points(&desktop, 500_000);
        desktop.slip_drag_to(&id, left).unwrap();
        assert_eq!(source_start(&desktop), 1_500_000);
        desktop.escape_slip().unwrap();
        assert_eq!(source_start(&desktop), 1_000_000);
        assert!(!desktop.slipping(&id));
        desktop.hold_edits(false);
    }
}
