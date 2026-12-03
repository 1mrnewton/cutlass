//! A picture's chroma key for a phone: the key as it plays at the
//! playhead, and setting it, as the editor crate builds both.

use cutlass_model::{MaterialId, Micros, SegmentId};

use crate::{FfiError, PhoneHost};

/// A clip's chroma key: the colour as `#rrggbb` and each part 0 to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneChroma {
    pub color: String,
    pub strength: f64,
    pub shadow: f64,
    pub feather: f64,
    pub clean_up: f64,
}

impl PhoneHost {
    /// Clip `segment_id`'s chroma key as it plays at `time`, when on.
    #[must_use]
    pub fn chroma(&self, segment_id: &SegmentId, time: Micros) -> Option<PhoneChroma> {
        let chroma = cutlass_editor::clip_chroma(self.draft(), segment_id, time)?;
        Some(PhoneChroma {
            color: chroma.hex(),
            strength: f64::from(chroma.strength),
            shadow: f64::from(chroma.shadow),
            feather: f64::from(chroma.feather),
            clean_up: f64::from(chroma.clean_up),
        })
    }

    /// Key `color` (`#rrggbb`) out of clip `segment_id` with strength,
    /// shadow, feather and clean up `parts`, each 0 to 1; a changed keyed
    /// part is keyed at `time`. An empty colour takes the key and its keys
    /// off. One undo step.
    pub fn set_chroma(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        color: &str,
        parts: [f64; 4],
    ) -> Result<(), FfiError> {
        crate::clip::unlocked(self.draft(), segment_id)?;
        let parts = parts.map(|part| {
            if part.is_finite() {
                part.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let requests = cutlass_editor::chroma_requests(
            self.draft(),
            segment_id,
            time,
            color,
            parts,
            MaterialId::new(ids.make("chroma")),
        );
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_picture_is_keyed_changed_and_unkeyed_each_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        assert_eq!(host.chroma(&clip, Micros(0)), None);
        host.set_chroma(&clip, Micros(0), "#00ff00", [0.5, 0.2, 0.0, 0.0])
            .unwrap();
        let chroma = host.chroma(&clip, Micros(0)).unwrap();
        assert_eq!(chroma.color, "#00ff00");
        assert!((chroma.strength - 0.5).abs() < 1e-6);
        host.set_chroma(&clip, Micros(0), "#00ff00", [0.5, 0.2, 2.0, 0.3])
            .unwrap();
        assert!((host.chroma(&clip, Micros(0)).unwrap().feather - 1.0).abs() < 1e-6);
        host.set_chroma(&clip, Micros(0), "", [0.0; 4]).unwrap();
        assert_eq!(host.chroma(&clip, Micros(0)), None);
        host.undo().unwrap();
        assert!(host.chroma(&clip, Micros(0)).is_some());
        let text = host.add_text("Hi", "", Micros(0)).unwrap();
        assert!(
            host.set_chroma(&text, Micros(0), "#00ff00", [0.5; 4])
                .is_err()
        );
    }
}
