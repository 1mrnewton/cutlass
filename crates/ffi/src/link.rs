//! Link and Unlink on a selected clip for a phone. The editor decides what
//! a clip links to; this applies it as one undo step.

use cutlass_session::SegmentId;

use crate::{FfiError, PhoneHost};

impl PhoneHost {
    /// Whether clip `segment_id` is linked to another clip.
    #[must_use]
    pub fn clip_linked(&self, segment_id: &SegmentId) -> bool {
        cutlass_editor::clip_linked(self.draft(), segment_id)
    }

    /// Unlink clip `segment_id` when it is linked; else link it to the main
    /// clip under its start, or, for a main clip, link the free clips that
    /// start over it. One undo step.
    pub fn toggle_link(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let requests =
            cutlass_editor::link_requests(self.draft(), segment_id).ok_or_else(|| {
                FfiError::Refused {
                    reason: "there is no clip to link it to".to_owned(),
                }
            })?;
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn an_overlay_is_linked_to_the_main_clip_and_unlinked_each_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let main = host.append(&id).unwrap();
        assert!(host.toggle_link(&main).is_err());
        let text = host.add_text("Hi", "", cutlass_session::Micros(0)).unwrap();
        assert!(!host.clip_linked(&text));
        host.toggle_link(&text).unwrap();
        assert!(host.clip_linked(&text));
        assert!(host.clip_linked(&main));
        host.toggle_link(&main).unwrap();
        assert!(!host.clip_linked(&text));
        host.undo().unwrap();
        assert!(host.clip_linked(&text));
    }
}
