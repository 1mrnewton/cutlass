use std::path::Path;

use cutlass_model::{
    Draft, MaterialColorConfig, MaterialDraft, MaterialId, Micros, Segment, SegmentId, TimeRange,
    Track, TrackFlag,
};
use cutlass_store::Folder;

use crate::shell::Shell;
use crate::shell::tests::{Temp, land_job, shell};

fn color(id: &str, argb: &str) -> MaterialColorConfig {
    MaterialColorConfig {
        id: id.into(),
        is_color_clip: true,
        solid_color: argb.to_owned(),
        ..MaterialColorConfig::default()
    }
}

/// A 64 × 32 project: a blue clip on the main row for two seconds, and
/// over it a compound clip `box` holding a red clip at half size, so the
/// blue shows around it.
fn project(dir: &Path) {
    Folder::new(boxed()).save(dir).unwrap();
}

/// The draft of [`project`].
fn boxed() -> Draft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 64;
    inside.canvas_config.height = 32;
    // A small rectangle on a sticker row, so the rest is see-through.
    inside
        .materials
        .shapes
        .push(cutlass_model::MaterialShape::preset(
            "rect".into(),
            cutlass_model::ShapeKind::Rectangle,
            20.0,
            12.0,
        ));
    let mut over = Track::main("over");
    over.kind = cutlass_model::TrackType::Sticker;
    over.flag = TrackFlag::None;
    over.segments
        .push(Segment::new("rect", "rect", TimeRange::new(0, 2_000_000)));
    inside.tracks.insert(0, over);
    inside.duration = Micros(2_000_000);

    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = 64;
    draft.canvas_config.height = 32;
    draft
        .materials
        .material_colors
        .push(color("blue", "0xFF336699"));
    draft.tracks[0]
        .segments
        .push(Segment::new("blue", "blue", TimeRange::new(0, 2_000_000)));
    draft.materials.drafts.push(MaterialDraft::compound(
        MaterialId::new("inside"),
        "Box",
        inside,
    ));
    let mut above = Track::main("above");
    above.flag = TrackFlag::None;
    let mut boxed = Segment::new("box", "inside", TimeRange::new(0, 2_000_000));
    boxed.source_range = Some(TimeRange::new(0, 2_000_000));
    above.segments.push(boxed);
    // Rows are kept top first.
    draft.tracks.insert(0, above);
    draft.duration = Micros(2_000_000);
    draft
}

/// [`project`] run on to four seconds, with a second compound clip `box2`
/// over its last two: a wider rectangle, so its inside is another one.
fn two_boxes(dir: &Path) {
    let mut draft = boxed();
    let mut inside = draft.materials.drafts[0].draft.as_deref().unwrap().clone();
    inside.id = "inside2".into();
    inside.materials.shapes[0] = cutlass_model::MaterialShape::preset(
        "rect".into(),
        cutlass_model::ShapeKind::Rectangle,
        30.0,
        12.0,
    );
    draft.materials.drafts.push(MaterialDraft::compound(
        MaterialId::new("inside2"),
        "Box 2",
        inside,
    ));
    let mut boxed = Segment::new("box2", "inside2", TimeRange::new(2_000_000, 2_000_000));
    boxed.source_range = Some(TimeRange::new(0, 2_000_000));
    draft.tracks[0].segments.push(boxed);
    let blue = draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
        .find(|segment| segment.id.as_str() == "blue")
        .unwrap();
    blue.target = TimeRange::new(0, 4_000_000);
    draft.duration = Micros(4_000_000);
    Folder::new(draft).save(dir).unwrap();
}

/// The files in `folder` whose name starts with `prefix`.
fn files(folder: &Path, prefix: &str) -> Vec<std::path::PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().and_then(|name| name.to_str());
            name.is_some_and(|name| name.starts_with(prefix))
        })
        .collect();
    files.sort();
    files
}

fn pre_process(desktop: &mut Shell, clip: &str) {
    desktop.select(Some(SegmentId::new(clip)));
    desktop.precompile_selected().unwrap();
    land_job(desktop);
    assert_eq!(desktop.notice(), "Pre-processed");
}

/// The preview's pixel at `(x, y)`.
fn pixel(desktop: &Shell, x: u32, y: u32) -> [u8; 3] {
    let picture = desktop.preview_bytes().unwrap();
    let at = ((y * picture.width + x) * 4) as usize;
    [picture.rgba[at], picture.rgba[at + 1], picture.rgba[at + 2]]
}

fn near(got: [u8; 3], want: [u8; 3]) -> bool {
    got.iter()
        .zip(want)
        .all(|(got, want)| got.abs_diff(want) <= 24)
}

#[test]
fn a_pre_processed_compound_plays_its_file_and_keeps_what_is_under_it() {
    let temp = Temp::new();
    project(&temp.path);
    let renders = temp.path.join("renders");
    let mut desktop = shell();
    desktop.set_renders_folder(renders.clone());
    desktop.open_folder(&temp.path).unwrap();
    desktop.seek(Micros(1_000_000));
    let shape = pixel(&desktop, 32, 16);
    assert!(
        !near(shape, [0x33, 0x66, 0x99]),
        "the shape is drawn: {shape:?}"
    );
    assert!(
        near(pixel(&desktop, 2, 2), [0x33, 0x66, 0x99]),
        "{:?}",
        pixel(&desktop, 2, 2)
    );

    // Only a compound or template clip is pre-processed.
    desktop.select(Some(SegmentId::new("blue")));
    assert!(!desktop.precompile_enabled());
    assert!(desktop.precompile_selected().is_err());
    desktop.select(Some(SegmentId::new("box")));
    assert!(desktop.precompile_enabled());
    assert!(!desktop.precompiled_selected());
    desktop.precompile_selected().unwrap();
    assert_eq!(
        desktop.job().map(|job| job.label),
        Some("Pre-process".to_owned())
    );
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), "Pre-processed");
    assert!(desktop.precompiled_selected());
    assert!(desktop.precompiled_session().is_some());

    // The preview plays the file: the box in the middle, the blue under
    // it still showing round it.
    assert!(
        near(pixel(&desktop, 32, 16), shape),
        "{:?}",
        pixel(&desktop, 32, 16)
    );
    assert!(
        near(pixel(&desktop, 2, 2), [0x33, 0x66, 0x99]),
        "{:?}",
        pixel(&desktop, 2, 2)
    );
    // The file stands in only for the preview: the draft is unchanged.
    let draft = desktop.draft().unwrap();
    let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
    assert_eq!(inside.materials.shapes.len(), 1);

    // An edit inside leaves the file behind; undo finds it again.
    desktop.open_compound().unwrap();
    let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
    desktop.select(Some(id));
    desktop.set_opacity(0.5).unwrap();
    desktop.close_compound().unwrap();
    desktop.select(Some(SegmentId::new("box")));
    assert!(!desktop.precompiled_selected());
    assert!(desktop.precompiled_session().is_none());
    desktop.undo().unwrap();
    desktop.select(Some(SegmentId::new("box")));
    assert!(desktop.precompiled_selected());
    // A file once drawn is taken again at once.
    desktop.precompile_selected().unwrap();
    assert!(desktop.job().is_none());
    assert_eq!(std::fs::read_dir(&renders).unwrap().count(), 1);
}

/// Its clips share one inside and show different rows of it, so one file
/// cannot stand in for them.
#[test]
fn a_multi_camera_clip_is_not_pre_processed_and_ignores_a_file_made_before() {
    let temp = Temp::new();
    project(&temp.path);
    let mut desktop = shell();
    desktop.set_renders_folder(temp.path.join("renders"));
    desktop.open_folder(&temp.path).unwrap();
    // A second, plain compound beside it, for what still works.
    desktop.select(Some(SegmentId::new("box")));
    desktop.precompile_selected().unwrap();
    land_job(&mut desktop);
    assert!(desktop.precompiled_session().is_some());

    // The same inside, named as angles: its file is still in the cache.
    let mut draft = desktop.draft().unwrap().clone();
    let material = &mut draft.materials.drafts[0];
    let row = material.draft.as_deref().unwrap().tracks[0].id.clone();
    let mut plain = material.clone();
    plain.id = MaterialId::new("plain");
    material.multicam = Some(cutlass_model::Multicam {
        angles: vec![cutlass_model::Angle {
            id: "a".to_owned(),
            track: row,
            ..cutlass_model::Angle::default()
        }],
        ..cutlass_model::Multicam::default()
    });
    // Closed first: an open project is locked.
    drop(desktop);
    Folder::new(draft.clone()).save(&temp.path).unwrap();
    let mut desktop = shell();
    desktop.set_renders_folder(temp.path.join("renders"));
    desktop.open_folder(&temp.path).unwrap();
    desktop.select(Some(SegmentId::new("box")));
    assert!(!desktop.precompile_enabled());
    assert!(desktop.precompile_selected().is_err());
    assert!(desktop.job().is_none());
    assert!(!desktop.precompiled_selected());
    assert!(desktop.precompiled_session().is_none());

    // A plain compound in the same project keeps its file.
    draft.materials.drafts.push(plain);
    let mut beside = Segment::new("beside", "plain", TimeRange::new(0, 2_000_000));
    beside.source_range = Some(TimeRange::new(0, 2_000_000));
    let mut row = Track::main("beside-row");
    row.flag = TrackFlag::None;
    row.segments.push(beside);
    draft.tracks.insert(0, row);
    drop(desktop);
    Folder::new(draft).save(&temp.path).unwrap();
    let mut desktop = shell();
    desktop.set_renders_folder(temp.path.join("renders"));
    desktop.open_folder(&temp.path).unwrap();
    desktop.select(Some(SegmentId::new("beside")));
    assert!(desktop.precompile_enabled());
    assert!(desktop.precompiled_selected());
    let session = desktop.precompiled_session().unwrap();
    let drafts = &session.draft().materials.drafts;
    let shapes = |index: usize| {
        let inside: &Draft = drafts[index].draft.as_deref().unwrap();
        inside.materials.shapes.len()
    };
    assert_eq!((shapes(0), shapes(1)), (1, 0));
}

/// A render made inside an open compound clip pushed the folder past its
/// budget, and the files of the level above went: Back showed a clip the
/// preview could no longer draw.
#[test]
fn a_render_inside_a_compound_keeps_what_the_level_above_plays() {
    let temp = Temp::new();
    two_boxes(&temp.path);
    let renders = temp.path.join("renders");
    let mut desktop = shell();
    desktop.set_renders_folder(renders.clone());
    // Room for nothing: all that stays is what the project plays.
    desktop.set_renders_budget(1);
    desktop.open_folder(&temp.path).unwrap();
    // What the second clip draws from its inside.
    desktop.seek(Micros(2_500_000));
    let live = pixel(&desktop, 32, 16);
    assert!(
        !near(live, [0x33, 0x66, 0x99]),
        "the box is drawn: {live:?}"
    );
    pre_process(&mut desktop, "box");
    pre_process(&mut desktop, "box2");
    assert_eq!(files(&renders, "compound-").len(), 2);
    // Only the first is looked at, so the second's file is not open yet.
    desktop.seek(Micros(1_000_000));
    assert!(!near(pixel(&desktop, 32, 16), [0x33, 0x66, 0x99]));
    assert!(desktop.precompiled_session().is_some());

    desktop.select(Some(SegmentId::new("box")));
    desktop.open_compound().unwrap();
    let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
    desktop.select(Some(id));
    desktop.render_selected(false).unwrap();
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), "Rendered");
    assert_eq!(desktop.rendered_spans().len(), 1, "the new render plays");
    assert_eq!(
        files(&renders, "compound-").len(),
        2,
        "the level above still plays both"
    );
    desktop.close_compound().unwrap();
    for time in [2_500_000, 3_000_000, 3_700_000] {
        desktop.seek(Micros(time));
        let got = pixel(&desktop, 32, 16);
        assert!(near(got, live), "at {time}: {got:?}, not {live:?}");
    }
}

/// A copy that names a file another Cutlass deleted for room is not held:
/// the clip is drawn from its inside again within a moment.
#[test]
fn a_pre_processed_file_that_goes_is_missed_and_the_clip_drawn_live() {
    use std::time::{Duration, Instant};

    let temp = Temp::new();
    project(&temp.path);
    let renders = temp.path.join("renders");
    let mut desktop = shell();
    desktop.set_renders_folder(renders.clone());
    desktop.open_folder(&temp.path).unwrap();
    pre_process(&mut desktop, "box");
    assert!(desktop.precompiled_session().is_some());
    for file in files(&renders, "compound-") {
        std::fs::remove_file(file).unwrap();
    }
    // Not asked of the disk on every frame.
    let soon = Instant::now() + super::FILE_LOOK - Duration::from_millis(100);
    assert!(desktop.precompiled_session_at(soon).is_some());
    let later = Instant::now() + super::FILE_LOOK;
    assert!(desktop.precompiled_session_at(later).is_none());
    assert!(desktop.precompiled_session().is_none());
}

/// A pre-processed clip a project plays is used, so it outlasts renders
/// left behind since: only choosing Pre-process again marked it before.
#[test]
fn a_pre_processed_file_played_counts_as_used() {
    use std::time::{Duration, SystemTime};

    let age = |file: &Path| {
        let used = std::fs::metadata(file).unwrap().modified().unwrap();
        SystemTime::now().duration_since(used).unwrap()
    };
    let temp = Temp::new();
    project(&temp.path);
    let renders = temp.path.join("renders");
    let mut desktop = shell();
    desktop.set_renders_folder(renders.clone());
    desktop.open_folder(&temp.path).unwrap();
    pre_process(&mut desktop, "box");
    drop(desktop);
    let file = files(&renders, "compound-").remove(0);
    let ten_days = Duration::from_secs(10 * 24 * 60 * 60);
    std::fs::File::options()
        .append(true)
        .open(&file)
        .unwrap()
        .set_modified(SystemTime::now() - ten_days)
        .unwrap();
    assert!(age(&file) >= ten_days);

    let mut again = shell();
    again.set_renders_folder(renders.clone());
    again.open_folder(&temp.path).unwrap();
    again.seek(Micros(1_000_000));
    again.preview_bytes().unwrap();
    assert!(age(&file) < Duration::from_secs(60), "{:?}", age(&file));
}
