//! A picture's blend for a phone: the mode it keeps, its Blend switch, and
//! the edits that change them, each one undo step. The request is the
//! editor's.

use cutlass_effects::BlendMode;
use cutlass_model::MaterialId;
use cutlass_session::{Request, SegmentId};

use crate::{FfiError, PhoneHost};

/// A picture's blend: the index of its mode in [`blend_modes`] and whether
/// its Blend switch is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhoneBlend {
    pub mode: usize,
    pub on: bool,
}

/// The blend modes' names in picker order, Normal first.
#[must_use]
pub fn blend_modes() -> Vec<String> {
    BlendMode::ALL
        .iter()
        .map(|mode| mode.label().to_owned())
        .collect()
}

impl PhoneHost {
    /// The blend of picture `segment_id`; `None` for a clip that takes none.
    #[must_use]
    pub fn blend(&self, segment_id: &SegmentId) -> Option<PhoneBlend> {
        self.picture_clip(segment_id, "a blend").ok()?;
        let (mode, on) = cutlass_editor::clip_blend(self.draft(), segment_id)?;
        Some(PhoneBlend {
            mode: BlendMode::ALL.iter().position(|each| *each == mode)?,
            on,
        })
    }

    /// Mix picture `segment_id` with the picture below by mode `index` of
    /// [`blend_modes`]; Normal takes the blend off. One undo step.
    pub fn set_blend(&mut self, segment_id: &SegmentId, index: usize) -> Result<(), FfiError> {
        self.picture_clip(segment_id, "a blend")?;
        let mode = *BlendMode::ALL.get(index).ok_or_else(|| FfiError::Refused {
            reason: "there is no such blend".to_owned(),
        })?;
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let request =
            cutlass_editor::blend_request(segment_id, mode, || MaterialId::new(ids.make("mix")));
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Turn picture `segment_id`'s Blend switch on or off. Off, it is drawn
    /// solid and mixed normally; its opacity and mode stay. One undo step.
    pub fn set_blend_on(&mut self, segment_id: &SegmentId, on: bool) -> Result<(), FfiError> {
        self.picture_clip(segment_id, "a blend")?;
        self.apply(
            self.revision(),
            &[Request::SetBlendOn {
                segment_id: segment_id.clone(),
                on,
            }],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_picture_is_screened_switched_off_and_on_each_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        assert_eq!(host.blend(&clip), Some(PhoneBlend { mode: 0, on: true }));
        let screen = BlendMode::ALL
            .iter()
            .position(|mode| *mode == BlendMode::Screen)
            .unwrap();
        host.set_blend(&clip, screen).unwrap();
        assert_eq!(
            host.blend(&clip),
            Some(PhoneBlend {
                mode: screen,
                on: true
            })
        );
        host.set_blend_on(&clip, false).unwrap();
        assert_eq!(
            host.blend(&clip),
            Some(PhoneBlend {
                mode: screen,
                on: false
            })
        );
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.blend(&clip), Some(PhoneBlend { mode: 0, on: true }));
        assert!(host.set_blend(&clip, 99).is_err());
        assert_eq!(blend_modes()[0], "Normal");
    }
}
