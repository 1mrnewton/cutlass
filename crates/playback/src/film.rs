//! A clip's filmstrip: which picture each tile shows.
//!
//! The editor places the tiles. This maps each tile's timeline time through
//! the clip's speed to a source frame, and keys it by the clip's file. A
//! still shows its one picture in every tile, and so does a 3D model whose
//! picture the worker can draw. The pictures come from a
//! [`Thumbnails`] worker; a tile whose picture is not stored yet borrows
//! the stored one of its file nearest in time, and the caller asks for its
//! key. A cut of a multi-camera clip shows the frames of its angle's files.
//!
//! A tile that covers an eighth of a second or more of its file shows a
//! frame from a grid of times instead of the one at its exact left edge:
//! the largest step of an eighth of a second doubled that fits in what the
//! tile covers. Each step holds every time of the steps above it, so
//! zooming, trimming and a tile a little wider or narrower ask for frames
//! that are already made, here or in the cache on disk.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cutlass_editor::{FilmTile, film_tiles};
use cutlass_engine::{Thumb, ThumbKey, Thumbnails, TimelineMap};
use cutlass_model::{
    Draft, FrameRate, MaterialRef, MaterialVideo, MetaType, Micros, Segment, SegmentId, TimeRange,
};

use crate::media_paths::FindMedia;

/// One filmstrip tile of a clip, and its picture once stored.
#[derive(Clone, Debug)]
pub struct FilmCell {
    pub tile: FilmTile,
    pub key: ThumbKey,
    /// The tile's own picture, or while that is on its way the stored one
    /// of its file nearest in time.
    pub thumb: Option<Arc<Thumb>>,
    /// `thumb` is not this tile's own, so its key is still to be asked for.
    pub waiting: bool,
}

/// The finest step of the grid of times a tile's frame is taken from.
const FILM_STEP: i64 = 125_000;

/// The source time a tile shows for the frame at `source`, when the tile
/// covers `span` microseconds of its file: `source` moved back onto the
/// grid whose step is the largest doubling of [`FILM_STEP`] no longer than
/// `span`, or on to the grid time just ahead when it is all but there. A
/// tile that covers less than the finest step shows `source`.
fn film_time(source: Micros, span: i64) -> Micros {
    if span < FILM_STEP {
        return source;
    }
    let doublings = (span / FILM_STEP).ilog2();
    let step = FILM_STEP.checked_shl(doublings).unwrap_or(i64::MAX);
    // A tile's edge falls a hair short of a grid time as often as on it,
    // pixels being fractions; within a hundredth of a step it is on it.
    let near = source.0.saturating_add(step / 128);
    Micros(near - near.rem_euclid(step))
}

/// A clip with a picture file, and what of it each moment shows.
struct Reel<'a> {
    video: &'a MaterialVideo,
    path: PathBuf,
    map: TimelineMap,
    speed: f64,
}

impl<'a> Reel<'a> {
    fn of(draft: &'a Draft, media: &mut impl FindMedia, segment: &Segment) -> Option<Self> {
        let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str())
        else {
            return None;
        };
        Some(Self {
            video,
            path: media
                .again()
                .find(cutlass_engine::media_path(draft, segment))?,
            map: cutlass_engine::placement_of(draft, segment).ok()?,
            speed: speed_of(segment),
        })
    }
}

fn speed_of(segment: &Segment) -> f64 {
    if segment.speed.is_finite() && segment.speed > 0.0 {
        segment.speed
    } else {
        1.0
    }
}

/// The clips of the angle a cut of a multi-camera clip shows, in the times
/// of its inside, and the cut's own way into those times. `None` for any
/// other clip.
fn angle_reels<'a>(
    draft: &'a Draft,
    media: &mut impl FindMedia,
    segment: &Segment,
) -> Option<(TimelineMap, Vec<Reel<'a>>)> {
    let Some(MaterialRef::Draft(compound)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    let (cameras, inside) = (compound.multicam.as_ref()?, compound.draft.as_deref()?);
    let angle = cameras.shown(inside, segment.angle.as_deref())?;
    let row = inside.tracks.iter().find(|row| row.id == angle.track)?;
    let map = if segment.source_range.is_some() {
        cutlass_engine::placement_of(draft, segment).ok()?
    } else {
        // A compound clip with no range plays its inside from the start.
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let length = (segment.target.duration.0 as f64 * speed_of(segment)).round() as i64;
        let mut whole = segment.clone();
        whole.source_range = Some(TimeRange::new(0, length));
        cutlass_engine::placement_of(draft, &whole).ok()?
    };
    let (from, to) = (map.source.start, map.source.end());
    let reels = row
        .segments
        .iter()
        .filter(|clip| clip.visible && clip.target.start < to && from < clip.target.end())
        .filter_map(|clip| Reel::of(inside, media, clip))
        .collect();
    Some((map, reels))
}

/// The cells of clip `id`, `clip_width` pixels wide and `height` tall, that
/// meet `visible`, pixels from the clip's left edge. `pixel_size` is pixels
/// per microsecond. A tile is as wide as the file's upright picture at that
/// height. `media` finds a file stored relative to the project. A clip with
/// no picture file, a 3D model nothing here draws, or an unknown id, has no
/// filmstrip. A cut of a multi-camera clip has that of the angle it shows,
/// with no tile where that camera had stopped.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn film_cells(
    draft: &Draft,
    mut media: impl FindMedia,
    thumbnails: &Thumbnails,
    id: &SegmentId,
    clip_width: f64,
    height: f64,
    visible: Range<f64>,
    pixel_size: f64,
) -> Vec<FilmCell> {
    let Some(segment) = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == id)
    else {
        return Vec::new();
    };
    let (cut, mut reels) = match angle_reels(draft, &mut media, segment) {
        Some((map, reels)) => (Some(map), reels),
        None => (
            None,
            Reel::of(draft, &mut media, segment).into_iter().collect(),
        ),
    };
    // A 3D model's file has no frames to read, only a picture drawn of it.
    reels.retain(|reel| !reel.video.is_model() || thumbnails.draws(&reel.path));
    let Some(first) = reels.first() else {
        return Vec::new();
    };
    // The file's upright shape once the worker has opened it; the stored
    // material size until then.
    let (shape_w, shape_h) = thumbnails.shape(&first.path).unwrap_or((
        u32::try_from(first.video.width).unwrap_or(0),
        u32::try_from(first.video.height).unwrap_or(0),
    ));
    let aspect = if shape_w > 0 && shape_h > 0 {
        f64::from(shape_w) / f64::from(shape_h)
    } else {
        16.0 / 9.0
    };
    let rate = draft.frame_rate().unwrap_or(FrameRate::FPS_30);
    let tile_width = height * aspect;
    let cut_speed = cut.as_ref().map_or(1.0, |_| speed_of(segment));
    let mut cells = Vec::new();
    for tile in film_tiles(clip_width, tile_width, visible, pixel_size) {
        let time = Micros(segment.target.start.0.saturating_add(tile.offset.0));
        let (reel, time) = match &cut {
            Some(map) => {
                let Ok(time) = cutlass_engine::map_timeline(map, time) else {
                    continue;
                };
                // A tile's edge falls a microsecond short of a clip's as often
                // as on it, pixels being fractions; it is on it then.
                let near = Micros(time.0.saturating_add(1));
                let playing = reels
                    .iter()
                    .find(|reel| reel.map.target.start <= near && near < reel.map.target.end());
                let Some(reel) = playing else {
                    continue;
                };
                (reel, time.max(reel.map.target.start))
            }
            None => (first, time),
        };
        let Ok(source) = cutlass_engine::map_timeline(&reel.map, time) else {
            continue;
        };
        let still = reel.video.kind == MetaType::Photo.as_str() || reel.video.is_model();
        let source = if still {
            Micros(0)
        } else {
            // What a whole tile covers of the file, at the clip's speed. A
            // point more, so a tile sized to a step exactly is not counted
            // short.
            let span = (tile_width / pixel_size * cut_speed * reel.speed).round() + 1.0;
            let span = if span.is_finite() && span >= 0.0 && span < i64::MAX as f64 {
                span as i64
            } else {
                0
            };
            let source = film_time(source, span);
            rate.frame_index(source)
                .and_then(|frame| rate.frame_start(frame))
                .unwrap_or(source)
        };
        let key = ThumbKey {
            path: reel.path.clone(),
            time: source,
        };
        let own = thumbnails.get(&key);
        let waiting = own.is_none();
        let thumb = own.or_else(|| thumbnails.nearest(&key));
        cells.push(FilmCell {
            tile,
            key,
            thumb,
            waiting,
        });
    }
    cells
}

/// The file a stored media path names: itself when absolute, else inside
/// `project`.
#[must_use]
pub fn media_file(project: Option<&Path>, stored: Option<&str>) -> Option<PathBuf> {
    let stored = stored?;
    if Path::new(stored).is_absolute() {
        return Some(PathBuf::from(stored));
    }
    cutlass_engine::media_in_project(project?, stored)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use cutlass_engine::{ReaderFactory, Thumb, ThumbDrawer, ThumbKey, Thumbnails};
    use cutlass_model::{MaterialVideo, MetaType, Micros, Segment, SegmentId, TimeRange};

    use super::{FILM_STEP, film_cells, film_time, media_file};

    struct Models;

    impl ThumbDrawer for Models {
        fn draws(&self, path: &Path) -> bool {
            path == Path::new(&crate::rooted("car.glb"))
        }

        fn draw(&self, _: &ThumbKey) -> Option<Thumb> {
            None
        }
    }

    fn pattern() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png")
    }

    #[test]
    fn a_still_shows_its_one_picture_in_every_tile() {
        let mut draft = crate::color_session(4_000_000, 4_000_000).draft().clone();
        draft.materials.videos.push(MaterialVideo {
            id: "still".into(),
            kind: MetaType::Photo.as_str().to_owned(),
            path: pattern().display().to_string(),
            width: 64,
            height: 32,
            ..MaterialVideo::default()
        });
        let mut segment = Segment::new("photo", "still", TimeRange::new(0, 4_000_000));
        segment.source_range = Some(TimeRange::new(0, 4_000_000));
        draft.tracks[0].segments = vec![segment];
        let thumbnails = Thumbnails::start(ReaderFactory::default(), || {});
        // 1 pixel per 10 ms: the clip is 400 wide, a tile 2:1 at 40 tall.
        let cells = film_cells(
            &draft,
            None,
            &thumbnails,
            &SegmentId::new("photo"),
            400.0,
            40.0,
            0.0..400.0,
            0.0001,
        );
        assert_eq!(cells.len(), 5);
        assert!(cells.iter().all(|cell| cell.key.time == Micros(0)));
        assert!(cells.iter().all(|cell| cell.key.path == pattern()));
        assert_eq!(cells[1].tile.left, 80.0);
        // A 3D model's file is never asked for a frame. Where its picture is
        // drawn, every tile has that one.
        for video in &mut draft.materials.videos {
            video.path = crate::rooted("car.glb");
            video.kind = MaterialVideo::MODEL.to_owned();
        }
        let id = SegmentId::new("photo");
        let model = |thumbnails: &Thumbnails| {
            let all = 0.0..400.0;
            film_cells(&draft, None, thumbnails, &id, 400.0, 40.0, all, 0.0001)
        };
        assert!(model(&thumbnails).is_empty());
        let drawing = Thumbnails::start_drawing(
            ReaderFactory::default(),
            None,
            Some(Arc::new(Models)),
            || {},
        );
        let cells = model(&drawing);
        assert_eq!(cells.len(), 5);
        assert!(cells.iter().all(|cell| cell.key.time == Micros(0)));
        assert!(cells.iter().all(|cell| cell.waiting));
    }

    #[test]
    fn a_tile_shows_a_frame_from_a_grid_that_zooming_keeps() {
        // A tile that covers less than the finest step shows its own frame.
        assert_eq!(
            film_time(Micros(1_234_567), FILM_STEP - 1),
            Micros(1_234_567)
        );
        // From there the step is the finest doubled as often as fits.
        assert_eq!(film_time(Micros(1_234_567), 125_000), Micros(1_125_000));
        assert_eq!(film_time(Micros(1_234_567), 249_999), Micros(1_125_000));
        // A hair short of a grid time is that time, not a step before it.
        assert_eq!(film_time(Micros(3_999_999), 4_000_000), Micros(4_000_000));
        assert_eq!(film_time(Micros(3_900_000), 4_000_000), Micros(0));
        assert_eq!(film_time(Micros(1_234_567), 250_000), Micros(1_000_000));
        assert_eq!(film_time(Micros(1_234_567), 1_900_000), Micros(1_000_000));
        assert_eq!(film_time(Micros(1_234_567), 2_000_000), Micros(0));
        assert_eq!(film_time(Micros(0), 2_000_000), Micros(0));
        // A time before the file's start goes back, not toward zero.
        assert_eq!(film_time(Micros(-100_000), 250_000), Micros(-250_000));
        // A span no clip has does not overflow.
        assert_eq!(film_time(Micros(5), i64::MAX), Micros(0));

        // Every time of a coarse grid is a time of each finer one, so the
        // frames made at one zoom are the frames wanted at the next.
        for doubling in 0..12 {
            let coarse = FILM_STEP << (doubling + 1);
            let fine = FILM_STEP << doubling;
            for tile in 0..40 {
                let at = film_time(Micros(tile * coarse + coarse / 3), coarse);
                assert_eq!(film_time(at, fine), at, "{coarse} over {fine}");
            }
        }
    }

    #[test]
    fn a_movies_tiles_keep_their_frames_through_a_zoom_and_a_trim() {
        let mut draft = crate::color_session(60_000_000, 60_000_000).draft().clone();
        draft.materials.videos.push(MaterialVideo {
            id: "movie".into(),
            kind: MetaType::Video.as_str().to_owned(),
            path: crate::rooted("movie.mp4"),
            width: 1920,
            height: 1080,
            duration: Micros(60_000_000),
            ..MaterialVideo::default()
        });
        let mut segment = Segment::new("clip", "movie", TimeRange::new(0, 60_000_000));
        segment.source_range = Some(TimeRange::new(0, 60_000_000));
        draft.tracks[0].segments = vec![segment];
        let thumbnails = Thumbnails::start(ReaderFactory::default(), || {});
        let times = |draft: &cutlass_model::Draft, pixel_size: f64| -> Vec<i64> {
            let clip_width = 60_000_000.0 * pixel_size;
            film_cells(
                draft,
                None,
                &thumbnails,
                &SegmentId::new("clip"),
                clip_width,
                45.0,
                0.0..clip_width,
                pixel_size,
            )
            .into_iter()
            .map(|cell| cell.key.time.0)
            .collect()
        };
        // An 80-point tile covers 4 s here, so frames come every 4 s.
        let wide = times(&draft, 0.000_02);
        assert_eq!(&wide[..4], [0, 4_000_000, 8_000_000, 12_000_000]);
        // Zoomed in a little, a tile covers 3.2 s: the step is 2 s, and
        // every frame wanted is on that grid.
        let closer = times(&draft, 0.000_025);
        assert!(
            closer.iter().all(|time| time % 2_000_000 == 0),
            "{closer:?}"
        );
        // Zoomed to twice the size, half the frames were made already.
        let twice = times(&draft, 0.000_04);
        let made = twice.iter().filter(|time| wide.contains(time)).count();
        assert!(made * 2 >= twice.len() - 1, "{made} of {}", twice.len());

        // The clip's start trimmed by a third of a second: the tiles move,
        // and still show the frames they had.
        let mut trimmed = draft.clone();
        trimmed.tracks[0].segments[0].target = TimeRange::new(0, 59_650_000);
        trimmed.tracks[0].segments[0].source_range = Some(TimeRange::new(350_000, 59_650_000));
        let after = times(&trimmed, 0.000_02);
        let kept = after.iter().filter(|time| wide.contains(time)).count();
        assert!(
            kept + 1 >= after.len(),
            "{kept} of {}: {after:?}",
            after.len()
        );
    }

    #[test]
    fn a_cut_of_a_multi_camera_clip_shows_its_own_angles_file() {
        use cutlass_model::{Angle, Draft, MaterialDraft, Multicam, Track, TrackFlag};

        let clip = |id: &str, material: &str, start: i64, length: i64, from: i64| {
            let mut clip = Segment::new(id, material, TimeRange::new(start, length));
            clip.source_range = Some(TimeRange::new(from, length));
            clip
        };
        let mut inside = Draft::empty("inside");
        for (id, width) in [("wide", 1920), ("tall", 540)] {
            inside.materials.videos.push(MaterialVideo {
                id: id.into(),
                kind: MetaType::Video.as_str().to_owned(),
                path: crate::rooted(&format!("{id}.mp4")),
                width,
                height: 1080,
                duration: Micros(60_000_000),
                ..MaterialVideo::default()
            });
        }
        let mut one = Track::main("one");
        one.segments = vec![clip("a", "wide", 0, 20_000_000, 0)];
        // This camera started four seconds later, and stopped for two.
        let mut two = Track::main("two");
        two.flag = TrackFlag::SubVideo;
        two.segments = vec![
            clip("b", "tall", 4_000_000, 4_000_000, 1_000_000),
            clip("c", "tall", 10_000_000, 10_000_000, 30_000_000),
        ];
        inside.tracks = vec![one, two];
        let mut material = MaterialDraft::compound("cams".into(), "Cams", inside);
        let angle = |id: &str| Angle {
            id: id.to_owned(),
            track: id.into(),
            ..Angle::default()
        };
        material.multicam = Some(Multicam {
            angles: vec![angle("one"), angle("two")],
            ..Multicam::default()
        });
        let mut draft = Draft::empty("outer");
        draft.materials.drafts.push(material);
        let mut first = clip("first", "cams", 0, 4_000_000, 2_000_000);
        first.angle = Some("one".to_owned());
        let mut second = clip("second", "cams", 4_000_000, 8_000_000, 6_000_000);
        second.angle = Some("two".to_owned());
        draft.tracks[0].segments = vec![first, second];
        let thumbnails = Thumbnails::start(ReaderFactory::default(), || {});
        // 40 points a second. The tall camera's tiles are 20 points wide.
        let shown = |draft: &Draft, id: &str| -> Vec<(f64, String, i64)> {
            film_cells(
                draft,
                None,
                &thumbnails,
                &SegmentId::new(id),
                320.0,
                40.0,
                0.0..320.0,
                0.000_04,
            )
            .into_iter()
            .map(|cell| {
                let file = cell.key.path.display().to_string();
                (cell.tile.left, file, cell.key.time.0)
            })
            .collect()
        };
        let first = shown(&draft, "first");
        assert_eq!(first[0], (0.0, crate::rooted("wide.mp4"), 2_000_000));
        let second = shown(&draft, "second");
        assert!(
            second
                .iter()
                .all(|(_, file, _)| *file == crate::rooted("tall.mp4"))
        );
        // The cut starts two seconds into the first take, plays two of it,
        // shows nothing for two, and goes on with the second take.
        assert_eq!(second[0], (0.0, crate::rooted("tall.mp4"), 3_000_000));
        let lefts: Vec<f64> = second.iter().map(|(left, _, _)| *left).collect();
        assert!(!lefts.iter().any(|left| (80.0..160.0).contains(left)));
        let after = second.iter().find(|(left, _, _)| *left == 160.0);
        assert_eq!(after.unwrap().2, 30_000_000);

        // Switched, it shows the other camera; with no range, from the start.
        draft.tracks[0].segments[1].angle = Some("one".to_owned());
        draft.tracks[0].segments[1].source_range = None;
        let switched = shown(&draft, "second");
        assert_eq!(switched[0], (0.0, crate::rooted("wide.mp4"), 0));
        // An ordinary compound clip has none.
        draft.materials.drafts[0].multicam = None;
        assert!(shown(&draft, "second").is_empty());
    }

    #[test]
    fn a_colour_clip_or_an_unknown_id_has_no_filmstrip() {
        let draft = crate::color_session(1_000_000, 1_000_000).draft().clone();
        let thumbnails = Thumbnails::start(ReaderFactory::default(), || {});
        for id in ["segment", "missing"] {
            let cells = film_cells(
                &draft,
                None,
                &thumbnails,
                &SegmentId::new(id),
                400.0,
                40.0,
                0.0..400.0,
                0.0001,
            );
            assert!(cells.is_empty(), "{id}");
        }
    }

    #[test]
    fn a_stored_path_stays_inside_the_project() {
        let project = Path::new(env!("CARGO_MANIFEST_DIR"));
        let absolute = crate::rooted("clip.mov");
        assert_eq!(
            media_file(None, Some(&absolute)),
            Some(PathBuf::from(&absolute))
        );
        assert_eq!(media_file(None, Some("relative.mov")), None);
        assert_eq!(media_file(Some(project), None), None);
        assert_eq!(media_file(Some(project), Some("../escape.mov")), None);
        assert_eq!(
            media_file(Some(project), Some("Cargo.toml")),
            Some(project.canonicalize().unwrap().join("Cargo.toml"))
        );
    }
}
