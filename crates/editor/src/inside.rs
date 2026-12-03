//! A compound clip's inside stored back in the draft around it: what a
//! save writes while the inside is open for editing.

use cutlass_model::{Draft, MaterialId};
use cutlass_session::{Request, Session};

/// `outer` with `inside` stored as the draft its compound material
/// `material_id` plays. `None` when `outer` has no such material.
#[must_use]
pub fn with_inside(outer: &Draft, material_id: &MaterialId, inside: Draft) -> Option<Draft> {
    let mut parent = Session::open(outer.clone());
    parent
        .apply(
            0,
            &[Request::SetInside {
                material_id: material_id.clone(),
                inside: Box::new(inside),
            }],
        )
        .ok()?;
    Some(parent.draft().clone())
}
