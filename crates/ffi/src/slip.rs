//! Slip on a phone: a drag on a clip in slip mode slides its media under
//! it while the clip keeps its place and length, as the desktop's
//! Option-drag does. The finger's travel arrives as timeline microseconds;
//! the editor works out the source start and the session moves it, with
//! the linked sound. While the finger is down nothing is recorded: the
//! phone shows the frames and the source the slip would give, and the lift
//! sends one slip, one undo step.

use cutlass_editor::SlipWindow;
use cutlass_session::{Micros, Request, SegmentId};

use crate::strip::PhoneFilm;
use crate::{FfiError, PhoneHost, clip};

/// Where a slip would leave a clip's media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhoneSlip {
    /// The first source frame the clip would play.
    pub start: Micros,
    /// How much source the clip shows.
    pub length: Micros,
    /// How long the media runs; 0 when the file does not say.
    pub media: Micros,
}

impl PhoneHost {
    /// The stretch clip `segment_id` can slip, refused for a clip with no
    /// stretch of media (a still, a title, an effect or a compound) and
    /// for one on a locked row.
    fn slip_window(&self, segment_id: &SegmentId) -> Result<SlipWindow, FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        cutlass_editor::slip_window(self.draft(), segment_id).ok_or_else(|| FfiError::Refused {
            reason: "only a video or sound clip slips".to_owned(),
        })
    }

    /// Whether clip `segment_id` has a stretch of media to slip.
    #[must_use]
    pub fn can_slip(&self, segment_id: &SegmentId) -> bool {
        self.slip_window(segment_id).is_ok()
    }

    /// Where moving the media of `segment_id` `moved` microseconds of
    /// timeline to the right would leave it. Nothing is recorded.
    pub fn slip_at(&self, segment_id: &SegmentId, moved: Micros) -> Result<PhoneSlip, FfiError> {
        let window = self.slip_window(segment_id)?;
        let start = window.start_after(moved.0 as f64).unwrap_or(window.from);
        Ok(PhoneSlip {
            start,
            length: window.length,
            media: Micros(if window.latest.0 == i64::MAX {
                0
            } else {
                window.latest.0.saturating_add(window.length.0)
            }),
        })
    }

    /// [`Self::slip_at`] and the clip's filmstrip tiles over `from` to `to`
    /// as that slip would leave it. No tiles when the clip shows no
    /// pictures there. Nothing is recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn slip_film(
        &mut self,
        segment_id: &SegmentId,
        moved: Micros,
        from: Micros,
        to: Micros,
        pixel_size: f64,
        height: f64,
    ) -> Result<(PhoneSlip, Option<PhoneFilm>), FfiError> {
        let slip = self.slip_at(segment_id, moved)?;
        let request = Request::Slip {
            segment_id: segment_id.clone(),
            source_start: slip.start,
        };
        let draft = self.commands.session().preview(&[request])?;
        let film = self.strip.film_of(
            &draft,
            self.project.root(),
            self.preview.readers(),
            segment_id,
            from,
            to,
            pixel_size,
            height,
        );
        Ok((slip, film))
    }

    /// Move the media of `segment_id` `moved` microseconds of timeline to
    /// the right, its linked sound with it, as one undo step. A move that
    /// leaves the media where it is records nothing. Returns the clip's
    /// first source frame now.
    pub fn slip(&mut self, segment_id: &SegmentId, moved: Micros) -> Result<Micros, FfiError> {
        let window = self.slip_window(segment_id)?;
        let start = window.start_after(moved.0 as f64).unwrap_or(window.from);
        if start != window.from {
            self.apply(
                self.revision(),
                &[Request::Slip {
                    segment_id: segment_id.clone(),
                    source_start: start,
                }],
            )?;
        }
        Ok(start)
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::TimeRange;
    use cutlass_session::{Micros, SegmentId};

    use super::PhoneSlip;
    use crate::tests::{Roots, Temp, fixture, still};
    use crate::{Drag, PhoneHost};

    fn video(duration: i64, has_audio: bool) -> crate::Probed {
        crate::Probed::Video {
            meta: cutlass_model::MetaType::Video,
            width: 16,
            height: 16,
            duration,
            has_audio,
        }
    }

    fn drag(time: i64) -> Drag {
        Drag {
            row: 0,
            time: Micros(time),
            snap: Micros(0),
            playhead: Micros(0),
        }
    }

    /// A 4 s video trimmed to its middle 2 s: 1 s to 3 s of the file.
    fn trimmed(host: &mut PhoneHost, has_audio: bool) -> SegmentId {
        let id = host
            .import_probed(&fixture("pattern.png"), video(4_000_000, has_audio))
            .unwrap();
        let clip = host.append(&id).unwrap();
        host.trim(&clip, true, drag(1_000_000)).unwrap();
        host.trim(&clip, false, drag(2_000_000)).unwrap();
        assert_eq!(source(host, &clip), TimeRange::new(1_000_000, 2_000_000));
        clip
    }

    fn source(host: &PhoneHost, id: &SegmentId) -> TimeRange {
        crate::clip::locate(host.draft(), id)
            .unwrap()
            .0
            .source_range
            .clone()
            .unwrap()
    }

    #[test]
    fn a_slip_keeps_the_clip_and_moves_its_media_in_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = trimmed(&mut host, false);
        let target = crate::clip::locate(host.draft(), &clip)
            .unwrap()
            .0
            .target
            .clone();
        assert!(host.can_slip(&clip));
        // A look ahead records nothing.
        let revision = host.revision();
        assert_eq!(
            host.slip_at(&clip, Micros(-500_000)).unwrap(),
            PhoneSlip {
                start: Micros(1_500_000),
                length: Micros(2_000_000),
                media: Micros(4_000_000),
            }
        );
        assert_eq!(host.revision(), revision);

        assert_eq!(
            host.slip(&clip, Micros(-500_000)).unwrap(),
            Micros(1_500_000)
        );
        assert_eq!(source(&host, &clip), TimeRange::new(1_500_000, 2_000_000));
        let after = crate::clip::locate(host.draft(), &clip).unwrap().0;
        assert_eq!(after.target, target, "same place, same length");
        host.undo().unwrap();
        assert_eq!(source(&host, &clip), TimeRange::new(1_000_000, 2_000_000));

        // It stops at the first and last frames.
        assert_eq!(host.slip(&clip, Micros(9_000_000)).unwrap(), Micros(0));
        assert_eq!(
            host.slip(&clip, Micros(-9_000_000)).unwrap(),
            Micros(2_000_000)
        );
        // A move that changes nothing records nothing.
        let revision = host.revision();
        assert_eq!(host.slip(&clip, Micros(-1)).unwrap(), Micros(2_000_000));
        assert_eq!(host.revision(), revision);
    }

    #[test]
    fn the_sound_taken_off_a_clip_follows_its_slip() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = trimmed(&mut host, true);
        host.place_extracted(&clip).unwrap();
        let sound = host
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id != clip)
            .map(|segment| segment.id.clone())
            .unwrap();
        assert_eq!(source(&host, &sound).start, Micros(1_000_000));
        host.slip(&clip, Micros(-400_000)).unwrap();
        assert_eq!(source(&host, &clip).start, Micros(1_400_000));
        assert_eq!(source(&host, &sound).start, Micros(1_400_000));
        host.undo().unwrap();
        assert_eq!(source(&host, &sound).start, Micros(1_000_000));
    }

    #[test]
    fn stills_and_missing_clips_refuse_to_slip() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let photo = host.append(&id).unwrap();
        assert!(!host.can_slip(&photo));
        let revision = host.revision();
        assert!(host.slip(&photo, Micros(100_000)).is_err());
        assert!(host.slip_at(&SegmentId::new("gone"), Micros(0)).is_err());
        assert_eq!(host.revision(), revision);
    }
}
