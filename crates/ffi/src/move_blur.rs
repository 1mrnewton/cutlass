//! Move blur on a phone: a picture smeared along its own movement, the
//! desktop's Move blur slider. The rule for which clips take it is the
//! editor's ([`cutlass_editor::can_turn`]) and the change is the session's
//! one request; the render is shared.

use cutlass_session::{Request, SegmentId};

use crate::{FfiError, PhoneHost, clip};

/// The most move blur a clip takes, in frames of its own travel.
pub const MAX_MOVE_BLUR: f64 = cutlass_model::MAX_MOVE_BLUR;

impl PhoneHost {
    /// How many frames of its own travel smear picture `segment_id`, 0 for
    /// none; `None` for a clip with no picture that moves.
    #[must_use]
    pub fn move_blur(&self, segment_id: &SegmentId) -> Option<f64> {
        let draft = self.draft();
        let (segment, track) = clip::locate(draft, segment_id)?;
        cutlass_editor::can_turn(draft, segment, &track.kind).then_some(segment.move_blur)
    }

    /// Blur picture `segment_id` along its movement by `frames` of travel,
    /// 0 up to [`MAX_MOVE_BLUR`]; 0 takes it off. One undo step.
    pub fn set_move_blur(&mut self, segment_id: &SegmentId, frames: f64) -> Result<(), FfiError> {
        let draft = self.draft();
        let (segment, track) = clip::unlocked(draft, segment_id)?;
        if !cutlass_editor::can_turn(draft, segment, &track.kind) {
            return Err(FfiError::Refused {
                reason: "a move blur belongs on a picture".to_owned(),
            });
        }
        self.apply(
            self.revision(),
            &[Request::SetMoveBlur {
                segment_id: segment_id.clone(),
                frames,
            }],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_picture_takes_move_blur_in_range_one_step_each() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        assert_eq!(host.move_blur(&clip), Some(0.0));
        host.set_move_blur(&clip, 1.5).unwrap();
        assert_eq!(host.move_blur(&clip), Some(1.5));
        host.set_move_blur(&clip, super::MAX_MOVE_BLUR).unwrap();
        assert_eq!(host.move_blur(&clip), Some(4.0));
        let revision = host.revision();
        assert!(host.set_move_blur(&clip, 4.5).is_err());
        assert!(host.set_move_blur(&clip, -0.1).is_err());
        assert!(host.set_move_blur(&clip, f64::NAN).is_err());
        assert_eq!(host.revision(), revision);
        host.undo().unwrap();
        assert_eq!(host.move_blur(&clip), Some(1.5));
        host.undo().unwrap();
        assert_eq!(host.move_blur(&clip), Some(0.0));
    }

    #[test]
    fn a_sound_or_a_missing_clip_has_no_move_blur() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(
                &fixture("pattern.png"),
                crate::Probed::Audio {
                    duration: 1_000_000,
                },
            )
            .unwrap();
        let sound = host.append(&id).unwrap();
        assert_eq!(host.move_blur(&sound), None);
        assert!(host.set_move_blur(&sound, 1.0).is_err());
        let gone = cutlass_session::SegmentId::new("gone");
        assert_eq!(host.move_blur(&gone), None);
        assert!(host.set_move_blur(&gone, 1.0).is_err());
    }
}
