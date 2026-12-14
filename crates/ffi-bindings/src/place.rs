//! A clip's Basic page and Layers for the phones.

use cutlass_ffi::{Micros, SegmentId};

use crate::{Editor, EditorError};

/// A clip's placement: canvas pixels from the middle, right and down; its
/// size, 1 fitted; and its turn, degrees counter-clockwise.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct ClipPlace {
    pub x: f64,
    pub y: f64,
    pub scale: f64,
    pub rotation: f64,
}

/// One change on the Basic page.
#[derive(Clone, Copy, Debug, uniffi::Enum)]
pub enum PlaceChange {
    Position {
        x: f64,
        y: f64,
    },
    Scale {
        scale: f64,
    },
    Rotation {
        degrees: f64,
    },
    /// Back in the middle, fitted and upright.
    Reset,
}

/// Where Layers moves a clip among those it overlaps.
#[derive(Clone, Copy, Debug, uniffi::Enum)]
pub enum LayerStep {
    Forward,
    Backward,
    Front,
    Back,
}

/// One card on the Layers sheet, front first.
#[derive(Clone, Debug, uniffi::Record)]
pub struct LayerCard {
    pub id: String,
    pub name: String,
    pub kind: crate::LaneKind,
    /// The clip the sheet was opened for.
    pub selected: bool,
}

/// The smallest and largest scale the Basic page sets.
#[uniffi::export]
#[must_use]
pub fn place_scale_range() -> Vec<f64> {
    vec![cutlass_ffi::SMALLEST_SCALE, cutlass_ffi::LARGEST_SCALE]
}

#[uniffi::export]
impl Editor {
    /// Where the picture or title sits at `at_us`; nil for a clip with no
    /// place on the canvas.
    pub fn place(&self, clip_id: String, at_us: i64) -> Result<Option<ClipPlace>, EditorError> {
        let place = self.run(move |host| host.place(&SegmentId::new(clip_id), Micros(at_us)))?;
        Ok(place.map(|place| ClipPlace {
            x: place.x,
            y: place.y,
            scale: place.scale,
            rotation: place.rotation,
        }))
    }

    /// Change the placement as one undo step, keyed at `at_us` on a clip
    /// that keys its pose.
    pub fn set_place(
        &self,
        clip_id: String,
        at_us: i64,
        change: PlaceChange,
    ) -> Result<(), EditorError> {
        let change = match change {
            PlaceChange::Position { x, y } => cutlass_ffi::PlaceChange::Position { x, y },
            PlaceChange::Scale { scale } => cutlass_ffi::PlaceChange::Scale(scale),
            PlaceChange::Rotation { degrees } => cutlass_ffi::PlaceChange::Rotation(degrees),
            PlaceChange::Reset => cutlass_ffi::PlaceChange::Reset,
        };
        self.edit(move |host| host.set_place(&SegmentId::new(clip_id), Micros(at_us), change))
    }

    /// Move the clip up or down among those it overlaps. One undo step.
    pub fn arrange(&self, clip_id: String, step: LayerStep) -> Result<(), EditorError> {
        let step = match step {
            LayerStep::Forward => cutlass_ffi::Arrange::Forward,
            LayerStep::Backward => cutlass_ffi::Arrange::Backward,
            LayerStep::Front => cutlass_ffi::Arrange::Front,
            LayerStep::Back => cutlass_ffi::Arrange::Back,
        };
        self.edit(move |host| host.arrange(&SegmentId::new(clip_id), step))
    }

    /// Put the clip at `place` among those it overlaps, counted from the
    /// front: 0 is the front. One undo step.
    pub fn arrange_to(&self, clip_id: String, place: u32) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.arrange(&SegmentId::new(clip_id), cutlass_ffi::Arrange::To(place))
        })
    }

    /// The clip and those of its kind it overlaps, front first.
    pub fn layer_stack(&self, clip_id: String) -> Result<Vec<LayerCard>, EditorError> {
        let cards = self.run(move |host| host.layer_stack(&SegmentId::new(clip_id)))??;
        Ok(cards
            .into_iter()
            .map(|card| LayerCard {
                id: card.id.as_str().to_owned(),
                name: card.name,
                kind: crate::lane_kind(card.kind),
                selected: card.selected,
            })
            .collect())
    }
}
