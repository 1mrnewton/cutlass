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
    Folder::new(draft).save(dir).unwrap();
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
