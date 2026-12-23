use cutlass_model::{Angle, MaterialAudio, MaterialTransition, MaterialVideo};

use super::*;

const S: i64 = 1_000_000;

fn video(id: &str, width: i32, height: i32) -> MaterialVideo {
    let mut video = MaterialVideo::new(id);
    video.kind = "video".to_owned();
    video.path = format!("/footage/{id}.mp4");
    video.width = width;
    video.height = height;
    video.duration = Micros(20 * S);
    video.has_audio = true;
    video
}

fn clip(id: &str, material: &str, start: i64, length: i64) -> Segment {
    let mut clip = Segment::new(id, material, TimeRange::new(start, length));
    clip.source_range = Some(TimeRange::new(start, length));
    clip
}

/// `count` cameras of ten seconds on a canvas of `size`.
fn cameras(count: usize, size: (i32, i32)) -> MaterialDraft {
    let mut inside = Draft::empty("inside");
    inside.tracks.clear();
    inside.canvas_config.width = size.0;
    inside.canvas_config.height = size.1;
    let mut multicam = Multicam::default();
    for camera in 0..count {
        let file = format!("file-{camera}");
        inside.materials.videos.push(video(&file, 1920, 1080));
        let mut row = Track::main(TrackId::new(format!("row-{camera}")));
        row.segments
            .push(clip(&format!("clip-{camera}"), &file, 0, 10 * S));
        inside.tracks.push(row);
        multicam.angles.push(Angle {
            id: format!("angle-{camera}"),
            name: format!("Camera {}", camera + 1),
            track: TrackId::new(format!("row-{camera}")),
            ..Angle::default()
        });
    }
    inside.duration = Micros(10 * S);
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside);
    material.multicam = Some(multicam);
    material
}

fn inside(material: &mut MaterialDraft) -> &mut Draft {
    material.draft.as_deref_mut().unwrap()
}

/// Where the cell on the wall's row `place` is drawn, in pixels: its left,
/// top, width and height.
fn placed(wall: &AngleWall, place: usize) -> (f64, f64, f64, f64) {
    let canvas = &wall.draft.canvas_config;
    let (width, height) = (f64::from(canvas.width), f64::from(canvas.height));
    let clip = &wall.draft.tracks[place].segments[0];
    let cell = &wall.draft.materials.drafts[place]
        .draft
        .as_deref()
        .unwrap()
        .canvas_config;
    let (own_w, own_h) = (f64::from(cell.width), f64::from(cell.height));
    let fit = (width / own_w).min(height / own_h) * clip.uniform_scale.value;
    let (w, h) = (own_w * fit, own_h * fit);
    let x = width / 2.0 * (1.0 + clip.clip.transform.x) - w / 2.0;
    let y = height / 2.0 * (1.0 - clip.clip.transform.y) - h / 2.0;
    (x, y, w, h)
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.01
}

#[test]
fn one_to_ten_angles_fill_a_grid_and_the_tenth_is_on_a_second_page() {
    for (count, grid) in [
        (1, (1, 1)),
        (2, (2, 1)),
        (3, (2, 2)),
        (4, (2, 2)),
        (5, (3, 2)),
        (6, (3, 2)),
        (7, (3, 3)),
        (8, (3, 3)),
        (9, (3, 3)),
        (10, (3, 3)),
    ] {
        let material = cameras(count, (1920, 1080));
        let wall = angle_wall(&material, 0).unwrap();
        assert_eq!((wall.columns, wall.rows), grid, "{count}");
        assert_eq!(wall.cells.len(), count.min(9));
        assert_eq!(wall.pages, if count > 9 { 2 } else { 1 });
        let canvas = &wall.draft.canvas_config;
        assert!(canvas.width <= 1280 && canvas.height <= 720, "{canvas:?}");
        assert!(canvas.width >= 1270 || canvas.height >= 710, "{canvas:?}");
        assert_eq!((canvas.width % 2, canvas.height % 2), (0, 0));
        let (width, height) = (
            f64::from(canvas.width) / grid.0 as f64,
            f64::from(canvas.height) / grid.1 as f64,
        );
        for (place, cell) in wall.cells.iter().enumerate() {
            assert_eq!(cell.key, Some(place + 1));
            assert_eq!(cell.name, format!("Camera {}", place + 1));
            let (x, y, w, h) = placed(&wall, place);
            assert!(near(x, (place % grid.0) as f64 * width), "{count} {place}");
            assert!(near(y, (place / grid.0) as f64 * height), "{count} {place}");
            assert!(near(w, width) && near(h, height), "{count} {place}");
        }
    }
    let ten = cameras(10, (1920, 1080));
    let second = angle_wall(&ten, 1).unwrap();
    assert_eq!((second.columns, second.rows, second.page), (1, 1, 1));
    assert_eq!(second.cells.len(), 1);
    assert_eq!(second.cells[0].angle, "angle-9");
    assert_eq!(second.cells[0].key, Some(1), "keys start again on a page");
    // Only the shown page's files are in the wall.
    assert_eq!(second.draft.materials.drafts.len(), 1);
    assert_eq!(angle_wall(&ten, 99).unwrap(), second, "the last page");
    assert_eq!(wall_page(&ten, "angle-8"), 0);
    assert_eq!(wall_page(&ten, "angle-9"), 1);
    assert_eq!(wall_page(&ten, "gone"), 0);
}

#[test]
fn a_cell_keeps_the_shape_of_the_program() {
    for (size, count) in [
        ((1080, 1920), 4),
        ((1080, 1080), 2),
        ((3840, 1600), 5),
        ((0, 0), 3),
        ((i32::MAX, 1), 9),
        ((1, i32::MAX), 9),
        ((-5, 7), 2),
    ] {
        let wall = angle_wall(&cameras(count, size), 0).unwrap();
        let canvas = &wall.draft.canvas_config;
        assert!((2..=1280).contains(&canvas.width), "{size:?} {canvas:?}");
        assert!((2..=720).contains(&canvas.height), "{size:?} {canvas:?}");
        let cell = &wall.draft.materials.drafts[0].draft.as_deref().unwrap();
        let shape = f64::from(cell.canvas_config.width) / f64::from(cell.canvas_config.height);
        let wanted = if size.0 > 0 && size.1 > 0 {
            (f64::from(size.0) / f64::from(size.1)).clamp(0.25, 4.0)
        } else {
            16.0 / 9.0
        };
        assert!((shape / wanted - 1.0).abs() < 0.03, "{size:?} {shape}");
        // The cells still meet edge to edge.
        let (x, y, w, h) = placed(&wall, 1);
        assert!(near(x, w) && near(y, 0.0) && h > 0.0, "{size:?}");
    }
}

#[test]
fn a_cell_has_the_picture_as_placed_and_nothing_else_on_it() {
    let mut material = cameras(2, (1920, 1080));
    let inner = inside(&mut material);
    inner.materials.videos[1] = video("file-1", 720, 1280);
    inner.materials.videos[1].crop.upper_left_x = 0.25;
    inner.materials.transitions.push(MaterialTransition {
        id: "fade".into(),
        duration: Micros(S),
        ..MaterialTransition::default()
    });
    let turned = &mut inner.tracks[1].segments[0];
    turned.clip.rotation = 90.0;
    turned.clip.flip.horizontal = true;
    turned.uniform_scale.value = 1.5;
    turned.extra_material_refs.push("fade".into());
    turned.extra_material_refs.push("missing".into());
    turned.volume = 3.0;
    let kept = (turned.clip.clone(), turned.uniform_scale.clone());

    let wall = angle_wall(&material, 0).unwrap();
    let cell = wall.draft.materials.drafts[1].draft.as_deref().unwrap();
    assert_eq!(cell.tracks.len(), 1);
    assert!(cell.tracks[0].attribute.is_muted());
    let clip = &cell.tracks[0].segments[0];
    assert_eq!((clip.clip.clone(), clip.uniform_scale.clone()), kept);
    assert!(clip.extra_material_refs.is_empty());
    assert_eq!(cell.materials.videos.len(), 1);
    assert_eq!(cell.materials.videos[0].width, 720);
    assert!((cell.materials.videos[0].crop.upper_left_x - 0.25).abs() < 1e-9);
    assert!(cell.materials.transitions.is_empty());
    // The two cells and the wall are three drafts, none inside itself.
    let ids: HashSet<&str> = wall
        .draft
        .materials
        .drafts
        .iter()
        .filter_map(|cell| cell.draft.as_deref())
        .map(|cell| cell.id.as_str())
        .chain([wall.draft.id.as_str()])
        .collect();
    assert_eq!(ids.len(), 3);
}

#[test]
fn a_camera_that_stopped_says_so_between_its_clips() {
    let mut material = cameras(2, (1920, 1080));
    let row = &mut inside(&mut material).tracks[1];
    row.segments = vec![
        clip("early", "file-1", S, 2 * S),
        clip("late", "file-1", 5 * S, 9 * S),
    ];
    let wall = angle_wall(&material, 0).unwrap();
    assert_eq!(wall.draft.duration, Micros(14 * S), "to the last picture");
    let [whole, broken] = &wall.cells[..] else {
        panic!("two cells")
    };
    for (time, shows) in [
        (0, false),
        (S, true),
        (3 * S - 1, true),
        (3 * S, false),
        (5 * S, true),
        (14 * S, false),
    ] {
        assert_eq!(broken.shows_at(Micros(time)), shows, "{time}");
    }
    assert!(whole.shows_at(Micros(0)) && !whole.shows_at(Micros(-1)));
    // The same file twice is one material.
    let cell = wall.draft.materials.drafts[1].draft.as_deref().unwrap();
    assert_eq!(cell.materials.videos.len(), 1);
    assert_eq!(cell.tracks[0].segments.len(), 2);
}

#[test]
fn a_recorder_comes_last_with_no_number() {
    let mut material = cameras(3, (1920, 1080));
    let inner = inside(&mut material);
    inner.materials.audios.push(MaterialAudio {
        id: "tape".into(),
        path: "/footage/tape.wav".to_owned(),
        ..MaterialAudio::default()
    });
    inner.tracks[0].kind = cutlass_model::TrackType::Audio;
    inner.tracks[0].segments = vec![clip("tape-clip", "tape", 0, 10 * S)];
    let wall = angle_wall(&material, 0).unwrap();
    let ids: Vec<_> = wall
        .cells
        .iter()
        .map(|cell| (cell.angle.as_str(), cell.key, cell.picture, cell.sound))
        .collect();
    assert_eq!(
        ids,
        [
            ("angle-1", Some(1), true, true),
            ("angle-2", Some(2), true, true),
            ("angle-0", None, false, true),
        ]
    );
    assert_eq!(
        wall.draft.materials.drafts.len(),
        2,
        "nothing to draw of it"
    );
    assert!(!wall.cells[2].shows_at(Micros(S)));

    // Nothing but recorders is still a wall to choose the sound on.
    let mut only = material.clone();
    only.multicam.as_mut().unwrap().angles.truncate(1);
    let wall = angle_wall(&only, 0).unwrap();
    assert_eq!(wall.cells.len(), 1);
    assert!(wall.draft.tracks.is_empty());
}

#[test]
fn what_is_not_a_multi_camera_clip_has_no_wall() {
    let mut material = cameras(2, (1920, 1080));
    let mut gone = material.clone();
    inside(&mut gone).tracks.clear();
    assert_eq!(angle_wall(&gone, 0), None, "no row is left");
    let mut empty = material.clone();
    for row in &mut inside(&mut empty).tracks {
        row.segments.clear();
    }
    assert_eq!(angle_wall(&empty, 0), None, "no clip is left");
    let mut inner = material.clone();
    inner.draft = None;
    assert_eq!(angle_wall(&inner, 0), None);
    // A row that is gone, or names nothing, takes only its own cell along.
    inside(&mut material).tracks.remove(0);
    let wall = angle_wall(&material, 0).unwrap();
    assert_eq!(wall.cells.len(), 1);
    assert_eq!(wall.cells[0].key, Some(1));
    material.multicam = None;
    assert_eq!(angle_wall(&material, 0), None);
}

#[test]
fn switching_or_the_kept_sound_does_not_change_the_wall() {
    let mut material = cameras(4, (1920, 1080));
    let before = angle_wall(&material, 0).unwrap();
    let cams = material.multicam.as_mut().unwrap();
    cams.sound = Some("angle-3".to_owned());
    cams.follow = true;
    assert_eq!(angle_wall(&material, 0).unwrap(), before);
}

/// Two rows of cuts: the main one with cuts at 0, 4 and 8 s to 10 s, and a
/// row above with a cut of another clip from 2 to 6 s.
fn timeline() -> Draft {
    let mut draft = Draft::empty("outer");
    draft.materials.drafts.push(cameras(2, (1920, 1080)));
    let mut other = cameras(3, (1920, 1080));
    other.id = "other".into();
    draft.materials.drafts.push(other);
    for (id, start, length) in [("a", 0, 4), ("b", 4, 4), ("c", 8, 2)] {
        draft.tracks[0]
            .segments
            .push(clip(id, "cams", start * S, length * S));
    }
    let mut above = Track::main("above");
    above.flag = cutlass_model::TrackFlag::SubVideo;
    above.segments.push(clip("top", "other", 2 * S, 4 * S));
    draft.tracks.insert(0, above);
    draft
}

#[test]
fn the_viewer_follows_the_picked_clip_then_the_top_one() {
    let mut draft = timeline();
    let follows = |draft: &Draft, picked: &[&str], time: i64| {
        let picked: Vec<SegmentId> = picked.iter().map(|id| SegmentId::new(*id)).collect();
        followed_cut(draft, &picked, Micros(time))
            .map(|cut| (cut.segment_id.to_string(), cut.time.0, cut.playing))
    };
    let on = |id: &str, time: i64, playing| Some((id.to_owned(), time, playing));
    assert_eq!(follows(&draft, &[], S), on("a", S, true));
    assert_eq!(follows(&draft, &[], 3 * S), on("top", 3 * S, true));
    // Any cut of the picked clip will do: it is one camera take.
    assert_eq!(follows(&draft, &["a"], 3 * S), on("a", 3 * S, true));
    assert_eq!(follows(&draft, &["c"], 5 * S), on("b", 5 * S, true));
    assert_eq!(follows(&draft, &["top"], 5 * S), on("top", 5 * S, true));
    // Past its end the other one plays, so that is the one to switch.
    assert_eq!(follows(&draft, &["top"], 7 * S), on("b", 7 * S, true));
    // Where none plays, the picked one is held at its nearest end.
    assert_eq!(follows(&draft, &["b"], 99 * S), on("b", 8 * S - 1, false));
    assert_eq!(follows(&draft, &["b"], -1), on("b", 4 * S, false));
    assert_eq!(follows(&draft, &[], 99 * S), None);
    assert_eq!(follows(&draft, &["gone"], 99 * S), None);
    // A hidden row is not looked at, unless its clip is picked.
    draft.tracks[0].attribute = draft.tracks[0].attribute.with(TrackAttribute::HIDE, true);
    assert_eq!(follows(&draft, &[], 3 * S), on("a", 3 * S, true));
    assert_eq!(follows(&draft, &["top"], 3 * S), on("top", 3 * S, true));

    assert!(has_multicam(&draft));
    for material in &mut draft.materials.drafts {
        material.multicam = None;
    }
    assert!(!has_multicam(&draft));
    assert_eq!(follows(&draft, &["a"], S), None);
    assert!(!has_multicam(&Draft::empty("none")));
}

#[test]
fn a_switch_lands_on_the_shown_frame_and_leaves_no_sliver() {
    let mut draft = timeline();
    draft.fps = 25.0;
    let cut = draft.tracks[1].segments[1].clone();
    for (frame, at) in [
        (5 * S, 5 * S),
        (4 * S, 4 * S),
        (4 * S - 20_000, 4 * S),
        (4 * S + 39_999, 4 * S),
        (4 * S + 40_000, 4 * S + 40_000),
    ] {
        assert_eq!(switch_time(&draft, &cut, Micros(frame)), Micros(at));
    }
}
