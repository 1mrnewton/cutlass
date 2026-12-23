//! The scene seen from above or from the side: every clip drawn in 3D as a
//! line at its depth and turn (or height and tilt), and the camera with what
//! it sees, so depth can be read and dragged. Flat clips are drawn flat
//! whatever the camera does, so they are left out.
//!
//! Points are in half canvas widths, as a map draws them, right and down.
//! From above they are `[x, z]`: x to the right, z toward the viewer, the
//! canvas plane at z = 0. From the side they are `[z, −y]`: toward the
//! viewer to the right and up the canvas up, the camera on the right. The
//! camera with no camera clip stands `CAMERA_REACH` toward the viewer.
//! A camera with a blur marks the depth it keeps sharp across what it sees.

use cutlass_model::{
    CAMERA_REACH, CameraAt, Draft, MaterialRef, SegmentId, TrackAttribute, TrackType, camera_at,
    clip_at, field_of_view, focus_at,
};
use cutlass_session::Micros;

use crate::stage::{TextSizes, canvas_size, flat_box, footprint};

/// Which way the map looks at the scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MapView {
    /// From above: across and in depth, and each card's turn.
    #[default]
    Top,
    /// From the side: in depth and up, and each card's tilt.
    Side,
}

/// A clip in 3D, on the map.
#[derive(Clone, Debug, PartialEq)]
pub struct MapCard {
    pub segment_id: SegmentId,
    /// Its left and right edges from above; its top and bottom ones from
    /// the side.
    pub ends: [[f64; 2]; 2],
    /// What a 3D model takes up on the map; `None` for a card, which is the
    /// line between its ends.
    pub body: Option<MapBody>,
}

/// A 3D model, on the map.
#[derive(Clone, Debug, PartialEq)]
pub struct MapBody {
    /// The outline of its box as the map looks at it, in order round.
    pub outline: Vec<[f64; 2]>,
    /// The middle of its box, and the middle of its front.
    pub front: [[f64; 2]; 2],
}

impl MapCard {
    /// Every point the map has to hold to show it whole.
    fn points(&self) -> impl Iterator<Item = [f64; 2]> + '_ {
        let outline = self
            .body
            .iter()
            .flat_map(|body| body.outline.iter().copied());
        self.ends.into_iter().chain(outline)
    }

    /// How far `point` is from it: nothing inside a body.
    fn gap(&self, point: [f64; 2]) -> f64 {
        let Some(body) = &self.body else {
            return to_segment(point, self.ends);
        };
        let mut inside = false;
        let mut nearest = f64::INFINITY;
        for (at, a) in body.outline.iter().enumerate() {
            let b = body.outline[(at + 1) % body.outline.len()];
            if (a[1] > point[1]) != (b[1] > point[1])
                && point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]
            {
                inside = !inside;
            }
            nearest = nearest.min(to_segment(point, [*a, b]));
        }
        if inside { 0.0 } else { nearest }
    }
}

/// The outline round `points`, in order; fewer than three when they lie on
/// one line.
fn hull(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut points = points.to_vec();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let half = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut out: Vec<[f64; 2]> = Vec::new();
        for point in points {
            while let [.., a, b] = out[..] {
                let turn = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]);
                if turn > 1e-12 {
                    break;
                }
                out.pop();
            }
            out.push(point);
        }
        out.pop();
        out
    };
    let mut out = half(&mut points.iter().copied());
    out.extend(half(&mut points.iter().rev().copied()));
    out
}

/// The camera, on the map.
#[derive(Clone, Debug, PartialEq)]
pub struct MapCamera {
    /// The camera clip seen at this time; `None` for the default camera.
    pub segment_id: Option<SegmentId>,
    pub at: [f64; 2],
    /// Which way it looks, as a unit `[x, z]`.
    pub look: [f64; 2],
    /// Half the angle it sees across (from above) or up (from the side),
    /// in degrees.
    pub half_view: f64,
}

/// What the scene map shows at one time.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneMap {
    pub view: MapView,
    pub cards: Vec<MapCard>,
    pub camera: MapCamera,
    /// The canvas plane's ends, where the default camera sees the picture
    /// 1:1.
    pub plane: [[f64; 2]; 2],
    /// Where the depth the camera keeps sharp crosses what it sees, from
    /// one edge of its view to the other; `None` when it draws everything
    /// sharp or that depth is not ahead of it.
    pub focus: Option<[[f64; 2]; 2]>,
}

/// What a press on the map lands on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MapItem {
    Card(SegmentId),
    Camera(SegmentId),
}

/// The scene at `time` seen as `view` says, or `None` when nothing there
/// is in 3D and no camera clip covers it. Hidden rows and hidden clips are
/// left out.
#[must_use]
pub fn scene_map(
    draft: &Draft,
    time: Micros,
    sizes: &dyn TextSizes,
    view: MapView,
) -> Option<SceneMap> {
    let (canvas_w, canvas_h) = canvas_size(draft);
    let half = canvas_w / 2.0;
    // Half the canvas height, in half widths.
    let tall = canvas_h / canvas_w;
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
            let model = matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(video)) if video.is_model()
            );
            // A 3D model stands in the scene whatever its clip says.
            if !clip.space.on && !model {
                continue;
            }
            let Some(stage) = flat_box(draft, &segment.id, time, sizes) else {
                continue;
            };
            // Swung round the point it turns about when that is off the
            // card.
            let swing = clip.space.swing();
            let z = clip.space.z + swing[2];
            // The stage box is in canvas pixels from the top left.
            let ends = match view {
                MapView::Top => {
                    let x = (stage.center_x - half) / half + swing[0];
                    let reach = stage.width / 2.0 / half;
                    // A positive turn takes the right edge away from the
                    // viewer.
                    let (sin, cos) = clip.space.rotation_y.to_radians().sin_cos();
                    [
                        [x - reach * cos, z + reach * sin],
                        [x + reach * cos, z - reach * sin],
                    ]
                }
                MapView::Side => {
                    // Down the map is down the canvas.
                    let down = (stage.center_y - canvas_h / 2.0) / half - swing[1];
                    let reach = stage.height / 2.0 / half;
                    // A positive tilt tips the top edge away.
                    let (sin, cos) = clip.space.rotation_x.to_radians().sin_cos();
                    [
                        [z - reach * sin, down - reach * cos],
                        [z + reach * sin, down + reach * cos],
                    ]
                }
            };
            let body = footprint(draft, &segment.id, time, sizes).map(|body| {
                let seen = |[x, y, z]: [f64; 3]| match view {
                    MapView::Top => [x, z],
                    MapView::Side => [z, -y],
                };
                MapBody {
                    outline: hull(&body.corners.map(seen)),
                    front: body.front.map(seen),
                }
            });
            if ends.iter().flatten().all(|value| value.is_finite()) {
                cards.push(MapCard {
                    segment_id: segment.id.clone(),
                    ends,
                    body,
                });
            }
        }
    }
    let segment_id = camera_clip(draft, time);
    if cards.is_empty() && segment_id.is_none() {
        return None;
    }
    let camera = camera_at(draft, time).unwrap_or(CameraAt::DEFAULT);
    let half_view = field_of_view(camera.lens) / 2.0;
    let (at, look, half_view, plane) = match view {
        MapView::Top => {
            let (sin, cos) = camera.pan.to_radians().sin_cos();
            (
                [camera.x, CAMERA_REACH + camera.z],
                // A positive pan looks right.
                [sin, -cos],
                half_view,
                [[-1.0, 0.0], [1.0, 0.0]],
            )
        }
        MapView::Side => {
            let (sin, cos) = camera.tilt.to_radians().sin_cos();
            (
                // Its height is in half canvas heights.
                [CAMERA_REACH + camera.z, -camera.y * tall],
                // A positive tilt looks up, away from the viewer.
                [-cos, -sin],
                // The frame is as much shorter than it is wide as the
                // canvas.
                (half_view.to_radians().tan() * tall).atan().to_degrees(),
                [[0.0, -tall], [0.0, tall]],
            )
        }
    };
    let camera = MapCamera {
        segment_id,
        at,
        look,
        half_view,
    };
    let focus = focus_at(draft, time)
        .filter(|focus| focus.blur > 0.0)
        .and_then(|focus| {
            // Depth is down the map from above, and across it from the side.
            let axis = match view {
                MapView::Top => 1,
                MapView::Side => 0,
            };
            Some([
                camera.edge_at(-1.0, axis, focus.depth)?,
                camera.edge_at(1.0, axis, focus.depth)?,
            ])
        });
    Some(SceneMap {
        view,
        cards,
        camera,
        plane,
        focus,
    })
}

impl MapCamera {
    /// Where the edge of the view on side `sign` (−1 or 1) crosses
    /// coordinate `axis` at `value`, when it is ahead of the camera.
    fn edge_at(&self, sign: f64, axis: usize, value: f64) -> Option<[f64; 2]> {
        let (sin, cos) = (sign * self.half_view).to_radians().sin_cos();
        let [lx, lz] = self.look;
        let ray = [lx * cos - lz * sin, lx * sin + lz * cos];
        let along = (value - self.at[axis]) / ray[axis];
        (along.is_finite() && along > 0.0)
            .then(|| [self.at[0] + ray[0] * along, self.at[1] + ray[1] * along])
    }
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
            .map(|card| (card.gap(point), card))
            .filter(|(gap, _)| *gap <= reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, card)| MapItem::Card(card.segment_id.clone()))
    }

    /// The box the map frames: every card and the canvas plane, and the
    /// camera when it stands near them (within [`MAP_CAMERA_REACH`] of
    /// that box). A camera far back, as a dolly zoom takes it, would make
    /// the cards too small to read or drag; the map pins it at its edge.
    #[must_use]
    pub fn framed(&self) -> [[f64; 2]; 2] {
        let scene = self.scene_bounds();
        if self.camera_framed() {
            grow(scene, self.camera.at)
        } else {
            scene
        }
    }

    /// Whether [`Self::framed`] holds the camera.
    #[must_use]
    pub fn camera_framed(&self) -> bool {
        let [low, high] = self.scene_bounds();
        let [x, y] = self.camera.at;
        let out = [
            (low[0] - x).max(x - high[0]).max(0.0),
            (low[1] - y).max(y - high[1]).max(0.0),
        ];
        out[0].hypot(out[1]) <= MAP_CAMERA_REACH
    }

    /// The box holding every card and the canvas plane.
    fn scene_bounds(&self) -> [[f64; 2]; 2] {
        self.cards
            .iter()
            .flat_map(MapCard::points)
            .chain(self.plane)
            .fold([self.plane[0], self.plane[0]], grow)
    }

    /// The smallest `[low, high]` box holding every card, the camera, and
    /// the canvas plane.
    #[must_use]
    pub fn bounds(&self) -> [[f64; 2]; 2] {
        let mut low = self.plane[0];
        let mut high = self.plane[0];
        let points = self
            .cards
            .iter()
            .flat_map(MapCard::points)
            .chain(self.plane)
            .chain([self.camera.at]);
        for point in points {
            low = [low[0].min(point[0]), low[1].min(point[1])];
            high = [high[0].max(point[0]), high[1].max(point[1])];
        }
        [low, high]
    }
}

/// How far past the cards and the canvas plane, in half canvas widths, the
/// camera may stand and still be framed: the default camera's distance and
/// a quarter more, so it always is.
pub const MAP_CAMERA_REACH: f64 = CAMERA_REACH * 1.25;

/// `bounds` grown to hold `point`.
fn grow(bounds: [[f64; 2]; 2], point: [f64; 2]) -> [[f64; 2]; 2] {
    let [low, high] = bounds;
    [
        [low[0].min(point[0]), low[1].min(point[1])],
        [high[0].max(point[0]), high[1].max(point[1])],
    ]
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
        let map = scene_map(&draft(-0.4, 0.0), Micros(0), &NoText, MapView::Top).unwrap();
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
        let map = scene_map(&draft(0.0, 90.0), Micros(0), &NoText, MapView::Top).unwrap();
        let [left, right] = map.cards[0].ends;
        assert!(
            near(left, [0.5, 0.5]) && near(right, [0.5, -0.5]),
            "{left:?} {right:?}"
        );
    }

    #[test]
    fn a_clip_turned_about_a_point_behind_it_is_drawn_where_it_swings() {
        // Middle at x 0.5 and depth 0.5, turning about a point half a
        // width behind: a quarter turn takes it to x 1, depth 0, end on.
        let mut card = draft(0.5, 90.0);
        card.tracks[0].segments[0].clip.space.pivot_z = -0.5;
        let map = scene_map(&card, Micros(0), &NoText, MapView::Top).unwrap();
        let [left, right] = map.cards[0].ends;
        assert!(
            near(left, [1.0, 0.5]) && near(right, [1.0, -0.5]),
            "{left:?} {right:?}"
        );
    }

    #[test]
    fn nothing_in_3d_and_no_camera_is_no_map() {
        let mut flat = draft(0.0, 0.0);
        flat.tracks[0].segments[0].clip.space.on = false;
        assert!(scene_map(&flat, Micros(0), &NoText, MapView::Top).is_none());
        // Past the clip's end there is nothing either.
        assert!(scene_map(&draft(0.0, 0.0), Micros(2_000_000), &NoText, MapView::Top).is_none());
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
        let map = scene_map(&draft, Micros(0), &NoText, MapView::Top).unwrap();
        assert_eq!(map.camera.segment_id, Some(SegmentId::new("cam")));
        assert!(near(map.camera.at, [-0.3, CAMERA_REACH + 0.5]));
        // Panned right, it looks right and ahead.
        assert!(map.camera.look[0] > 0.0 && map.camera.look[1] < 0.0);
        assert!(map.camera.half_view > 30.0, "a wide lens sees more");
        assert_eq!(map.focus, None, "all sharp, no focus drawn");
        // With a blur, the depth kept sharp is marked across the view.
        draft.materials.cameras[0].blur = 0.4;
        draft.materials.cameras[0].focus = -0.4;
        draft.tracks[0].segments[0].clip.space.rotation_y = 0.0;
        let map = scene_map(&draft, Micros(0), &NoText, MapView::Top).unwrap();
        let [left, right] = map.focus.expect("the focus");
        assert!((left[1] + 0.4).abs() < 1e-9 && (right[1] + 0.4).abs() < 1e-9);
        // Each end on an edge of the view, round where the camera stands.
        let away = CAMERA_REACH + 0.5 + 0.4;
        let half = away * map.camera.half_view.to_radians().tan();
        assert!(
            (left[0] - (-0.3 - half)).abs() < 1e-9 && (right[0] - (-0.3 + half)).abs() < 1e-9,
            "{left:?} {right:?}"
        );
        // From the side it stands upright at that depth.
        let side = scene_map(&draft, Micros(0), &NoText, MapView::Side).unwrap();
        let [top, bottom] = side.focus.expect("the focus");
        assert!((top[0] + 0.4).abs() < 1e-9 && (bottom[0] + 0.4).abs() < 1e-9);
        // Behind the camera, there is nothing to mark.
        draft.materials.cameras[0].focus = 9.0;
        let map = scene_map(&draft, Micros(0), &NoText, MapView::Top).unwrap();
        assert_eq!(map.focus, None);
        // A camera alone, with nothing in 3D, still makes a map.
        draft.tracks[1].segments[0].clip.space.on = false;
        let map = scene_map(&draft, Micros(0), &NoText, MapView::Top).unwrap();
        assert!(map.cards.is_empty());
    }

    #[test]
    fn from_the_side_a_card_is_a_line_at_its_height_and_tilt() {
        let mut flat = draft(-0.4, 0.0);
        let card = &mut flat.tracks[0].segments[0];
        // Up a quarter of the canvas height, tipped back a quarter turn.
        card.clip.transform.y = 0.5;
        card.clip.space.rotation_x = 90.0;
        let map = scene_map(&flat, Micros(0), &NoText, MapView::Side).unwrap();
        assert_eq!(map.view, MapView::Side);
        // Half size, 540 pixels high, so it reaches 0.28125 half widths
        // either way; its middle 270 pixels up, -0.28125 down the map;
        // tipped flat, its top edge away from the viewer.
        let [top, bottom] = map.cards[0].ends;
        let reach = 270.0 / 960.0;
        assert!(near(top, [-0.4 - reach, -0.28125]), "{top:?}");
        assert!(near(bottom, [-0.4 + reach, -0.28125]), "{bottom:?}");
        // The default camera on the right, looking left, seeing less up
        // than across on a wide canvas.
        assert!(near(map.camera.at, [CAMERA_REACH, 0.0]));
        assert!(near(map.camera.look, [-1.0, 0.0]));
        let across = field_of_view(50.0) / 2.0;
        assert!(map.camera.half_view < across && map.camera.half_view > across / 2.0);
        // The canvas plane is upright, as tall as the canvas.
        assert!(near(map.plane[0], [0.0, -0.5625]) && near(map.plane[1], [0.0, 0.5625]));
        let [low, high] = map.bounds();
        assert!(low[1] <= -0.5625 && high[0] >= CAMERA_REACH);
    }

    #[test]
    fn from_the_side_a_raised_camera_tilted_up_stands_high_and_looks_up() {
        let mut draft = draft(0.0, 0.0);
        draft.materials.cameras.push(MaterialCamera {
            id: "lens".into(),
            ..MaterialCamera::default()
        });
        let mut camera = Segment::new("cam", "lens", TimeRange::new(0, 2_000_000));
        camera.clip.space.on = true;
        camera.clip.transform.y = 0.4;
        camera.clip.space.rotation_x = 20.0;
        let mut row = Track::main("cameras");
        row.kind = TrackType::Camera;
        row.segments.push(camera);
        draft.tracks.insert(0, row);
        let map = scene_map(&draft, Micros(0), &NoText, MapView::Side).unwrap();
        // 0.4 half heights is 0.225 half widths, up the map.
        assert!(
            near(map.camera.at, [CAMERA_REACH, -0.225]),
            "{:?}",
            map.camera.at
        );
        // Looking left and up.
        assert!(map.camera.look[0] < 0.0 && map.camera.look[1] < 0.0);
    }

    #[test]
    fn the_map_frames_a_near_camera_and_leaves_a_far_one_out() {
        let mut map = scene_map(&draft(-0.4, 0.0), Micros(0), &NoText, MapView::Top).unwrap();
        // The default camera is always framed.
        assert!(map.camera_framed());
        assert_eq!(map.framed(), map.bounds());
        // Backed off as a dolly zoom takes it: the cards and the plane only.
        map.camera.at = [0.0, CAMERA_REACH * 2.5];
        assert!(!map.camera_framed());
        let [low, high] = map.framed();
        assert!(
            near(low, [-1.0, -0.4]) && near(high, [1.0, 0.0]),
            "{low:?} {high:?}"
        );
        assert!(map.bounds()[1][1] > high[1]);
    }

    #[test]
    fn a_press_picks_the_camera_first_then_the_nearest_card() {
        let mut map = scene_map(&draft(-0.4, 0.0), Micros(0), &NoText, MapView::Top).unwrap();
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
