//! A clip's track matte on the CPU path: what it keeps, what it cuts, and
//! the clip it is taken from, which is not drawn on its own.

use cutlass_engine::ReaderFactory;
use cutlass_model::{
    Draft, MaterialColorConfig, MaterialDraft, Matte, MatteMode, Micros, Point, Segment, TimeRange,
    Track, TrackAttribute,
};
use cutlass_renderer_software::SoftwareDevice;

use crate::frame::{Snapshot, frame};
use crate::media::OpenClips;

const SIDE: u32 = 16;
const ORANGE: [u8; 4] = [0xE0, 0x8A, 0x2C, 0xFF];
const BLUE: [u8; 4] = [0x2A, 0x5F, 0xB0, 0xFF];
const GREY: [u8; 4] = [0x80, 0x80, 0x80, 0xFF];

fn colour(draft: &mut Draft, id: &str, argb: &str) {
    draft.materials.material_colors.push(MaterialColorConfig {
        id: id.into(),
        is_color_clip: true,
        solid_color: argb.to_owned(),
        ..MaterialColorConfig::default()
    });
}

/// A grey canvas; the blue clip `under` fills it on the bottom row, the
/// orange clip `card` fills it on the row above, and on the top row
/// `window`, a white card half the canvas wide in its left half, from
/// `start` for a second. The card takes `window` as its matte.
fn scene(start: i64, matte: Option<Matte>) -> Draft {
    let mut draft = Draft::empty("d");
    draft.canvas_config.width = SIDE as i32;
    draft.canvas_config.height = SIDE as i32;
    draft.canvas_config.background = Some("#808080".to_owned());
    colour(&mut draft, "blue", "0xFF2A5FB0");
    colour(&mut draft, "orange", "0xFFE08A2C");
    colour(&mut draft, "white", "0xFFFFFFFF");
    draft.tracks[0]
        .segments
        .push(Segment::new("under", "blue", TimeRange::new(0, 1_000_000)));
    let mut card = Segment::new("card", "orange", TimeRange::new(0, 1_000_000));
    card.matte = matte;
    let mut cards = Track::main("cards");
    cards.segments.push(card);
    draft.tracks.insert(0, cards);
    let mut window = Segment::new("window", "white", TimeRange::new(start, 1_000_000));
    window.clip.space.on = true;
    window.clip.scale = Point::new(0.5, 1.0);
    window.clip.transform = Point::new(-0.5, 0.0);
    let mut windows = Track::main("windows");
    windows.segments.push(window);
    draft.tracks.insert(0, windows);
    draft
}

fn alpha() -> Option<Matte> {
    Some(Matte::new("window", MatteMode::Alpha, false))
}

fn pixels(draft: &Draft, time: i64) -> Vec<u8> {
    let mut device = SoftwareDevice::new();
    frame(
        &Snapshot::new(draft),
        Micros(time),
        &mut device,
        &ReaderFactory::new(),
        &mut OpenClips::new(),
        0,
    )
    .expect("frame")
    .rgba
}

fn at(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let index = ((y * SIDE + x) * 4) as usize;
    [
        rgba[index],
        rgba[index + 1],
        rgba[index + 2],
        rgba[index + 3],
    ]
}

/// The left half's pixel and the right half's.
fn halves(rgba: &[u8]) -> ([u8; 4], [u8; 4]) {
    (at(rgba, 2, SIDE / 2), at(rgba, SIDE - 3, SIDE / 2))
}

#[test]
fn an_alpha_matte_keeps_its_clip_only_inside_the_source() {
    let drawn = pixels(&scene(0, alpha()), 0);
    assert_eq!(halves(&drawn), (ORANGE, BLUE));
    assert!(
        drawn.chunks(4).all(|pixel| pixel != [0xFF; 4]),
        "the white source is not drawn on its own"
    );
}

#[test]
fn an_inverted_matte_keeps_the_outside() {
    let draft = scene(0, Some(Matte::new("window", MatteMode::Alpha, true)));
    assert_eq!(halves(&pixels(&draft, 0)), (BLUE, ORANGE));
}

#[test]
fn a_luma_matte_keeps_by_brightness() {
    let mut draft = scene(0, Some(Matte::new("window", MatteMode::Luma, false)));
    // A grey window keeps about half of the card, over the blue.
    colour(&mut draft, "dim", "0xFF808080");
    draft.tracks[0].segments[0].material_id = "dim".into();
    let (left, right) = halves(&pixels(&draft, 0));
    assert_eq!(right, BLUE);
    for (channel, (orange, blue)) in ORANGE.iter().zip(BLUE).enumerate().take(3) {
        let half = (u16::from(*orange) + u16::from(blue)) / 2;
        assert!(
            u16::from(left[channel]).abs_diff(half) <= 2,
            "channel {channel}: {left:?}"
        );
    }
}

#[test]
fn a_source_not_drawn_then_keeps_nothing_or_everything_inverted() {
    // The window starts after the frame: an empty matte.
    let empty = pixels(&scene(500_000, alpha()), 0);
    assert_eq!(halves(&empty), (BLUE, BLUE));
    let inverted = scene(500_000, Some(Matte::new("window", MatteMode::Alpha, true)));
    assert_eq!(halves(&pixels(&inverted, 0)), (ORANGE, ORANGE));
    // On a hidden row it is not drawn either.
    let mut hidden = scene(0, alpha());
    hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
    assert_eq!(halves(&pixels(&hidden, 0)), (BLUE, BLUE));
}

#[test]
fn a_matte_on_itself_or_on_no_clip_is_ignored() {
    for source in ["card", "gone"] {
        let draft = scene(0, Some(Matte::new(source, MatteMode::Alpha, false)));
        let drawn = pixels(&draft, 0);
        // The card is whole and the window, named by no clip, drawn.
        assert_eq!(halves(&drawn), ([0xFF; 4], ORANGE), "{source}");
    }
    let plain = pixels(&scene(0, None), 0);
    assert_eq!(halves(&plain), ([0xFF; 4], ORANGE));
    // Nothing is cut where the canvas shows through either.
    assert_ne!(at(&plain, 0, 0), GREY);
}

#[test]
fn a_matte_works_inside_a_compound() {
    let child = scene(0, alpha());
    let mut draft = Draft::empty("parent");
    draft.canvas_config.width = SIDE as i32;
    draft.canvas_config.height = SIDE as i32;
    draft.materials.drafts.push(MaterialDraft {
        id: "nest".into(),
        draft: Some(Box::new(child)),
        ..MaterialDraft::default()
    });
    let mut compound = Segment::new("compound", "nest", TimeRange::new(0, 1_000_000));
    compound.source_range = Some(TimeRange::new(0, 1_000_000));
    draft.tracks[0].segments.push(compound);
    assert_eq!(halves(&pixels(&draft, 0)), (ORANGE, BLUE));
}
