//! A compound clip's inside stored back in the draft around it: what a
//! save writes while the inside is open for editing.

use cutlass_model::{Draft, MaterialId};
use cutlass_session::{EditError, Request, Session};

/// `outer` with `inside` stored as the draft its compound material
/// `material_id` plays. `None` when it cannot be stored;
/// [`try_with_inside`] says why.
#[must_use]
pub fn with_inside(outer: &Draft, material_id: &MaterialId, inside: Draft) -> Option<Draft> {
    try_with_inside(outer, material_id, inside).ok()
}

/// `outer` with `inside` stored as the draft its compound material
/// `material_id` plays, or why it is refused: `outer` has no such material,
/// or the inside is one the project cannot hold.
pub fn try_with_inside(
    outer: &Draft,
    material_id: &MaterialId,
    inside: Draft,
) -> Result<Draft, EditError> {
    let mut parent = Session::open(outer.clone());
    parent.apply(
        0,
        &[Request::SetInside {
            material_id: material_id.clone(),
            inside: Box::new(inside),
        }],
    )?;
    Ok(parent.draft().clone())
}
