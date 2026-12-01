//! The scene seen from above: every clip drawn in 3D as a line at its depth
//! and turn, and the camera with what it sees, so depth can be read and
//! dragged. Flat clips are drawn flat whatever the camera does, so they are
//! left out.
//!
//! Points are `[x, z]` in half canvas widths: x to the right, z toward the
//! viewer, the canvas plane at z = 0. The camera with no camera clip stands
//! at `[0, CAMERA_REACH]` looking down −z.

use cutlass_model::{
    CAMERA_REACH, CameraAt, Draft, MaterialRef, SegmentId, TrackAttribute, TrackType, camera_at,
    clip_at, field_of_view,
};
use cutlass_session::Micros;

use crate::stage::{TextSizes, canvas_size, stage_box};

/// A clip in 3D, from above.
#[derive(Clone, Debug, PartialEq)]
pub struct MapCard {
    pub segment_id: SegmentId,
    /// Its left and right edges.
    pub ends: [[f64; 2]; 2],
}

/// The camera, from above.
#[derive(Clone, Debug, PartialEq)]
pub struct MapCamera {
    /// The camera clip seen at this time; `None` for the default camera.
    pub segment_id: Option<SegmentId>,
    pub at: [f64; 2],
    /// Which way it looks, as a unit `[x, z]`.
    pub look: [f64; 2],
    /// Half the angle it sees across, in degrees.
    pub half_view: f64,
}

/// What the scene map shows at one time.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMap {
    pub cards: Vec<MapCard>,
    pub camera: MapCamera,
}

/// What a press on the map lands on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MapItem {
    Card(SegmentId),
    Camera(SegmentId),
}

/// The scene at `time`, or `None` when nothing there is in 3D and no
/// camera clip covers it. Hidden rows and hidden clips are left out.
#[must_use]
pub fn scene_map(draft: &Draft, time: Micros, sizes: &dyn TextSizes) -> Option<SceneMap> {
    let (canvas_w, _) = canvas_size(draft);
    let half = canvas_w / 2.0;
    let mut cards = Vec::new();
    for track in &draft.tracks {
        let picture = matches!(
            track.kind,
            TrackType::Video | TrackType::Mixed | TrackType::Sticker | TrackType::Text
        );
        if !picture || track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for segment in &track.segments {
            let start = segment.target.start.0;
            if !segment.visible || time.0 < start || time.0 - start >= segment.target.duration.0 {
                continue;
            }
            let Some((clip, _)) = clip_at(segment, &draft.keyframe_graph_list, time) else {
                continue;
            };
            if !clip.space.on {
                continue;
            }
            let Some(stage) = stage_box(draft, &segment.id, time, sizes) else {
                continue;
            };
            // The stage box is in canvas pixels from the top left.
            let x = (stage.center_x - half) / half;
            let reach = stage.width / 2.0 / half;
            // A positive turn takes the right edge away from the viewer.
            let (sin, cos) = clip.space.rotation_y.to_radians().sin_cos();
            let z = clip.space.z;
            let ends = [
                [x - reach * cos, z + reach * sin],
                [x + reach * cos, z - reach * sin],
            ];
            if ends.iter().flatten().all(|value| value.is_finite()) {
                cards.push(MapCard {
                    segment_id: segment.id.clone(),
                    ends,
                });
            }
        }
    }
    let segment_id = camera_clip(draft, time);
    if cards.is_empty() && segment_id.is_none() {
        return None;
    }
    let camera = camera_at(draft, time).unwrap_or(CameraAt::DEFAULT);
    let (sin, cos) = camera.pan.to_radians().sin_cos();
    Some(SceneMap {
        cards,
        camera: MapCamera {
            segment_id,
            at: [camera.x, CAMERA_REACH + camera.z],
            // A positive pan looks right.
            look: [sin, -cos],
            half_view: field_of_view(camera.lens) / 2.0,
        },
    })
}

/// The camera clip seen at `time`: the top camera row's.
fn camera_clip(draft: &Draft, time: Micros) -> Option<SegmentId> {
    draft
        .tracks
        .iter()
        .filter(|track| {
            track.kind == TrackType::Camera && !track.attribute.contains(TrackAttribute::HIDE)
        })
        .flat_map(|track| &track.segments)
        .find(|segment| {
            let start = segment.target.start.0;
            segment.visible
                && time.0 >= start
                && time.0 - start < segment.target.duration.0
                && matches!(
                    draft.materials.get(segment.material_id.as_str()),
                    Some(MaterialRef::Camera(_))
                )
        })
        .map(|segment| segment.id.clone())
}

impl SceneMap {
    /// The camera clip within `reach` of `point`, else the nearest card
    /// within it. The default camera is not a clip and is never picked.
    #[must_use]
    pub fn pick(&self, point: [f64; 2], reach: f64) -> Option<MapItem> {
        if let Some(segment_id) = &self.camera.segment_id
            && distance(point, self.camera.at) <= reach
        {
            return Some(MapItem::Camera(segment_id.clone()));
        }
        self.cards
            .iter()
            .map(|card| (to_segment(point, card.ends), card))
            .filter(|(gap, _)| *gap <= reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, card)| MapItem::Card(card.segment_id.clone()))
    }

    /// The smallest `[low, high]` box holding every card, the camera, and
    /// the canvas plane's width.
    #[must_use]
    pub fn bounds(&self) -> [[f64; 2]; 2] {
        let mut low = [-1.0_f64, 0.0];
        let mut high = [1.0_f64, 0.0];
        let points = self
            .cards
            .iter()
            .flat_map(|card| card.ends)
            .chain([self.camera.at]);
        for point in points {
            low = [low[0].min(point[0]), low[1].min(point[1])];
            high = [high[0].max(point[0]), high[1].max(point[1])];
        }
        [low, high]
    }
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// How far `point` is from the segment `ends`.
fn to_segment(point: [f64; 2], ends: [[f64; 2]; 2]) -> f64 {
    let [a, b] = ends;
    let along = [b[0] - a[0], b[1] - a[1]];
    let length = along[0] * along[0] + along[1] * along[1];
    let share = if length > 0.0 {
        (((point[0] - a[0]) * along[0] + (point[1] - a[1]) * along[1]) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    distance(point, [a[0] + along[0] * share, a[1] + along[1] * share])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::NoText;
    use cutlass_model::{MaterialCamera, MaterialVideo, Segment, TimeRange, Track, TrackFlag};

    /// A 1920×1080 draft with a full-width photo in 3D on an overlay row,
    /// half size, its middle at x 0.5, depth `z`, turned `turn` degrees.
    fn draft(z: f64, turn: f64) -> Draft {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".into();
        (photo.width, photo.height) = (1920, 1080);
        draft.materials.videos.push(photo);
        let mut card = Segment::new("card", "photo", TimeRange::new(0, 2_000_000));
        card.source_range = Some(TimeRange::new(0, 2_000_000));
        card.clip.space.on = true;
        card.clip.space.z = z;
        card.clip.space.rotation_y = turn;
        card.clip.transform.x = 0.5;
        card.uniform_scale.value = 0.5;
        card.clip.scale.x = 0.5;
        card.clip.scale.y = 0.5;
        let mut row = Track::main("over");
        row.flag = TrackFlag::SubVideo;
        row.segments.push(card);
        draft.tracks.insert(0, row);
        // A flat clip on the main row is left out.
        draft.tracks[1]
            .segments
            .push(Segment::new("flat", "photo", TimeRange::new(0, 2_000_000)));
        draft
    }

    fn near(a: [f64; 2], b: [f64; 2]) -> bool {
        distance(a, b) < 1e-9
    }

    #[test]
    fn a_clip_in_3d_is_a_line_at_its_depth_and_the_default_camera_looks_at_it() {
        let map = scene_map(&draft(-0.4, 0.0), Micros(0), &NoText).unwrap();
        assert_eq!(map.cards.len(), 1);
        let [left, right] = map.cards[0].ends;
        // Half the canvas wide, its middle half a half width right.
        assert!(
            near(left, [0.0, -0.4]) && near(right, [1.0, -0.4]),
            "{left:?} {right:?}"
        );
        assert_eq!(map.camera.segment_id, None);
        assert!(near(map.camera.at, [0.0, CAMERA_REACH]));
        assert!(near(map.camera.look, [0.0, -1.0]));
        // A 50 mm lens sees about 39.6° across.
        assert!((map.camera.half_view - 19.8).abs() < 0.1);
    }

    #[test]
    fn a_turned_clip_takes_its_right_edge_away() {
        let map = scene_map(&draft(0.0, 90.0), Micros(0), &NoText).unwrap();
        let [left, right] = map.cards[0].ends;
        assert!(
            near(left, [0.5, 0.5]) && near(right, [0.5, -0.5]),
            "{left:?} {right:?}"
        );
    }

    #[test]
    fn nothing_in_3d_and_no_camera_is_no_map() {
        let mut flat = draft(0.0, 0.0);
        flat.tracks[0].segments[0].clip.space.on = false;
        assert!(scene_map(&flat, Micros(0), &NoText).is_none());
        // Past the clip's end there is nothing either.
        assert!(scene_map(&draft(0.0, 0.0), Micros(2_000_000), &NoText).is_none());
    }

    #[test]
    fn a_camera_clip_stands_where_its_pose_and_move_put_it() {
        let mut draft = draft(0.0, 0.0);
        draft.materials.cameras.push(MaterialCamera {
            id: "lens".into(),
            lens: 25.0,
            ..MaterialCamera::default()
        });
        let mut camera = Segment::new("cam", "lens", TimeRange::new(0, 2_000_000));
        camera.clip.space.on = true;
        camera.clip.transform.x = -0.3;
        camera.clip.space.z = 0.5;
        camera.clip.space.rotation_y = 30.0;
        let mut row = Track::main("cameras");
        row.kind = TrackType::Camera;
        row.segments.push(camera);
        draft.tracks.insert(0, row);
        let map = scene_map(&draft, Micros(0), &NoText).unwrap();
        assert_eq!(map.camera.segment_id, Some(SegmentId::new("cam")));
        assert!(near(map.camera.at, [-0.3, CAMERA_REACH + 0.5]));
        // Panned right, it looks right and ahead.
        assert!(map.camera.look[0] > 0.0 && map.camera.look[1] < 0.0);
        assert!(map.camera.half_view > 30.0, "a wide lens sees more");
        // A camera alone, with nothing in 3D, still makes a map.
        draft.tracks[1].segments[0].clip.space.on = false;
        let map = scene_map(&draft, Micros(0), &NoText).unwrap();
        assert!(map.cards.is_empty());
    }

    #[test]
    fn a_press_picks_the_camera_first_then_the_nearest_card() {
        let mut map = scene_map(&draft(-0.4, 0.0), Micros(0), &NoText).unwrap();
        let card = MapItem::Card(SegmentId::new("card"));
        assert_eq!(map.pick([0.5, -0.35], 0.1), Some(card.clone()));
        assert_eq!(map.pick([0.5, 0.0], 0.1), None);
        // The default camera is not a clip.
        assert_eq!(map.pick(map.camera.at, 0.1), None);
        map.camera.segment_id = Some(SegmentId::new("cam"));
        map.camera.at = [0.5, -0.38];
        assert_eq!(
            map.pick([0.5, -0.38], 0.1),
            Some(MapItem::Camera(SegmentId::new("cam")))
        );
        let [low, high] = map.bounds();
        assert!(low[0] <= -1.0 && high[0] >= 1.0 && low[1] <= -0.4);
    }
}
