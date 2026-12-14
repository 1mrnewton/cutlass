//! A clip's Basic page and its Layers for a phone: the placement in canvas
//! pixels, size and turn, each set by number, and a step up or down among
//! the clips it overlaps.
//!
//! How a change is stored or keyed and how the layers move are the editor
//! and session's; this reads one clip and sends one change at a time.

use cutlass_editor::{canvas_pixels, canvas_size, clip_pose, pose_requests, stored_position};
use cutlass_model::TrackType;
use cutlass_session::{Arrange, Micros, Request, SegmentId};

use crate::{FfiError, PhoneHost, clip};

/// One card on the Layers sheet.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneLayerCard {
    pub id: SegmentId,
    /// The file name, the text, or the sticker's name.
    pub name: String,
    pub kind: TrackType,
    /// The clip the sheet was opened for.
    pub selected: bool,
}

/// A clip's placement as the Basic page shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhonePlace {
    /// Canvas pixels from the middle, right and down.
    pub x: f64,
    pub y: f64,
    /// 1 is its fitted size.
    pub scale: f64,
    /// Degrees counter-clockwise, 0 up to 360.
    pub rotation: f64,
}

/// One change on the Basic page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlaceChange {
    /// Canvas pixels from the middle, right and down.
    Position {
        x: f64,
        y: f64,
    },
    Scale(f64),
    Rotation(f64),
    /// Back in the middle, at its fitted size, upright.
    Reset,
}

/// The smallest and largest scale the Basic page sets.
pub const SMALLEST_SCALE: f64 = 0.01;
pub const LARGEST_SCALE: f64 = 50.0;

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

fn canvas(draft: &cutlass_model::Draft) -> (i32, i32) {
    let (width, height) = canvas_size(draft);
    (width.round() as i32, height.round() as i32)
}

impl PhoneHost {
    /// Where the picture or title `segment_id` sits at `time`, keyed there
    /// when it keys its pose. `None` for a clip with no place on the
    /// canvas.
    #[must_use]
    pub fn place(&self, segment_id: &SegmentId, time: Micros) -> Option<PhonePlace> {
        self.animations(segment_id)?;
        let draft = self.draft();
        let pose = clip_pose(draft, segment_id, time)?;
        let (x, y) = canvas_pixels((pose.x, pose.y), canvas(draft));
        Some(PhonePlace {
            x,
            y,
            scale: pose.scale,
            rotation: pose.rotation,
        })
    }

    /// Change the placement of `segment_id` as one undo step: keyed at
    /// `time` on a clip that keys its pose with `time` on it, else stored.
    /// The same value again is no step.
    pub fn set_place(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        change: PlaceChange,
    ) -> Result<(), FfiError> {
        if self.animations(segment_id).is_none() {
            return Err(refused("only a picture or title has a place"));
        }
        let draft = self.draft();
        clip::unlocked(draft, segment_id)?;
        let size = canvas(draft);
        if let PlaceChange::Scale(scale) = change
            && !(scale.is_finite() && scale > 0.0)
        {
            return Err(refused("a scale is more than nothing"));
        }
        let requests = pose_requests(draft, segment_id, time, |pose| match change {
            PlaceChange::Position { x, y } => {
                (pose.x, pose.y) = stored_position((x, y), size);
            }
            PlaceChange::Scale(scale) => {
                pose.scale = scale.clamp(SMALLEST_SCALE, LARGEST_SCALE);
            }
            PlaceChange::Rotation(degrees) => pose.rotation = degrees.rem_euclid(360.0),
            PlaceChange::Reset => {
                pose.x = 0.0;
                pose.y = 0.0;
                pose.scale = 1.0;
                pose.rotation = 0.0;
            }
        })
        .ok_or_else(|| refused("that clip is gone"))?;
        if requests.is_empty() {
            return Ok(());
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Move the picture or title `segment_id` up or down among the clips
    /// of its kind it overlaps, as one undo step. The project starts
    /// stacking clips by their own layer the first time, in the same step,
    /// so nothing else moves.
    pub fn arrange(&mut self, segment_id: &SegmentId, step: Arrange) -> Result<(), FfiError> {
        if self.animations(segment_id).is_none() {
            return Err(refused("only a picture or title has a layer"));
        }
        clip::unlocked(self.draft(), segment_id)?;
        let mut requests = Vec::new();
        if !self.draft().config.free_layer {
            requests.push(Request::SetFreeLayer { on: true });
        }
        requests.push(Request::Arrange {
            segment_id: segment_id.clone(),
            step,
        });
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// The Layers sheet for the picture or title `segment_id`: it and the
    /// clips of its kind it overlaps, front first, the order Arrange's
    /// places count in.
    pub fn layer_stack(&self, segment_id: &SegmentId) -> Result<Vec<PhoneLayerCard>, FfiError> {
        if self.animations(segment_id).is_none() {
            return Err(refused("only a picture or title has a layer"));
        }
        let draft = self.draft();
        let ids = cutlass_session::layer_stack(draft, segment_id)
            .map_err(|_| refused("only a picture or title has a layer"))?;
        Ok(ids
            .into_iter()
            .filter_map(|id| {
                draft.tracks.iter().find_map(|track| {
                    let segment = track.segments.iter().find(|segment| segment.id == id)?;
                    Some(PhoneLayerCard {
                        name: crate::timeline::clip_name(draft, segment),
                        kind: track.kind.clone(),
                        selected: &id == segment_id,
                        id: id.clone(),
                    })
                })
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::TrackType;
    use cutlass_session::{Arrange, Micros};

    use super::PlaceChange;
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_title_is_placed_sized_and_turned_by_number() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let title = host.add_text("Hi", "", Micros(0)).unwrap();
        let place = host.place(&title, Micros(0)).unwrap();
        assert_eq!((place.scale, place.rotation), (1.0, 0.0));

        host.set_place(
            &title,
            Micros(0),
            PlaceChange::Position { x: 100.0, y: -50.0 },
        )
        .unwrap();
        let place = host.place(&title, Micros(0)).unwrap();
        assert_eq!((place.x, place.y), (100.0, -50.0));
        host.set_place(&title, Micros(0), PlaceChange::Scale(1.5))
            .unwrap();
        host.set_place(&title, Micros(0), PlaceChange::Rotation(-90.0))
            .unwrap();
        let place = host.place(&title, Micros(0)).unwrap();
        assert_eq!((place.scale, place.rotation), (1.5, 270.0));

        let revision = host.revision();
        host.set_place(&title, Micros(0), PlaceChange::Scale(1.5))
            .unwrap();
        assert_eq!(host.revision(), revision);
        assert!(
            host.set_place(&title, Micros(0), PlaceChange::Scale(0.0))
                .is_err()
        );

        host.set_place(&title, Micros(0), PlaceChange::Reset)
            .unwrap();
        let place = host.place(&title, Micros(0)).unwrap();
        assert_eq!(
            (place.x, place.y, place.scale, place.rotation),
            (0.0, 0.0, 1.0, 0.0)
        );
        host.undo().unwrap();
        assert_eq!(host.place(&title, Micros(0)).unwrap().scale, 1.5);
    }

    #[test]
    fn a_title_steps_above_another_in_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let low = host.add_text("A", "", Micros(0)).unwrap();
        host.add_text("B", "", Micros(0)).unwrap();
        assert!(!host.draft().config.free_layer);
        let revision = host.revision();
        host.arrange(&low, Arrange::Front).unwrap();
        assert!(host.draft().config.free_layer);
        assert_eq!(host.revision(), revision + 1);
        host.undo().unwrap();
        assert!(!host.draft().config.free_layer);
    }

    #[test]
    fn the_layer_sheet_lists_the_titles_a_title_overlaps_and_moves_by_place() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let low = host.add_text("A", "", Micros(0)).unwrap();
        let high = host.add_text("B", "", Micros(0)).unwrap();
        let names = |host: &crate::PhoneHost| {
            host.layer_stack(&low)
                .unwrap()
                .into_iter()
                .map(|card| (card.name, card.selected))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(&host),
            [("B".to_owned(), false), ("A".to_owned(), true)],
            "front first, the clip asked about marked"
        );
        assert!(
            host.layer_stack(&low)
                .unwrap()
                .iter()
                .all(|card| card.kind == TrackType::Text)
        );
        let revision = host.revision();
        host.arrange(&low, Arrange::To(0)).unwrap();
        assert_eq!(
            host.revision(),
            revision + 1,
            "Free layer and the move are one step"
        );
        assert_eq!(names(&host)[0].0, "A");
        host.arrange(&high, Arrange::To(0)).unwrap();
        assert_eq!(names(&host)[0].0, "B");
        host.undo().unwrap();
        assert_eq!(names(&host)[0].0, "A");
        // The main picture is not a title: it has a stack of its own.
        let main = host
            .lanes()
            .into_iter()
            .find(|lane| lane.main)
            .unwrap()
            .clips[0]
            .id
            .clone();
        assert_eq!(host.layer_stack(&main).unwrap().len(), 1);
        assert!(host.layer_stack(&"gone".into()).is_err());
    }

    #[test]
    fn every_row_carries_its_group() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        host.add_text("A", "", Micros(0)).unwrap();
        let groups: Vec<_> = host
            .lanes()
            .into_iter()
            .map(|lane| (lane.main, lane.group))
            .collect();
        assert!(groups.contains(&(true, None)));
        assert!(groups.contains(&(false, Some(cutlass_editor::RowGroup::TextAndStickers))));
    }
}
