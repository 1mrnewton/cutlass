//! A body effect bound to a clip reads that clip's subject: the outline
//! lights a ring just outside the clip's shape, inside its own canvas, and
//! nowhere else.

#![cfg(test)]

use cutlass_effects::{Mask, MaskShape};
use cutlass_eval::{FrameLayers, GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{
    Draft, MaterialColorConfig, MaterialVideoEffect, Segment, TimeRange, Track, TrackType,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// A dark grey canvas with a mid grey colour clip cut to a rectangle in
/// the middle by its mask, and `effect` on an effect row bound to it when
/// there is one.
fn scene(effect: Option<&str>) -> Draft {
    let draft = unmasked(effect);
    let mut session = Session::open(draft);
    session
        .apply(
            0,
            &[Request::SetMask {
                art: None,
                segment_id: "square".into(),
                material_id: "mask".into(),
                mask: Some(Mask::new(MaskShape::Rectangle)),
            }],
        )
        .expect("mask");
    session.draft().clone()
}

fn unmasked(effect: Option<&str>) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#202020".to_owned());
    draft.materials.material_colors.push(MaterialColorConfig {
        id: "grey".into(),
        is_color_clip: true,
        solid_color: "0xFF606060".to_owned(),
        ..MaterialColorConfig::default()
    });
    draft.tracks[0]
        .segments
        .push(Segment::new("square", "grey", TimeRange::new(0, 2_000_000)));
    if let Some(effect) = effect {
        draft.materials.video_effects.push(MaterialVideoEffect {
            id: "fx".into(),
            effect_id: effect.to_owned(),
            ..MaterialVideoEffect::default()
        });
        let mut row = Track::main("effects");
        row.kind = TrackType::Effect;
        let mut segment = Segment::new("fx", "fx", TimeRange::new(0, 2_000_000));
        segment.render_index = TrackType::Effect.render_floor().unwrap_or(0);
        segment.bind_to(Some(&"square".into()));
        row.segments.push(segment);
        draft.tracks.push(row);
    }
    draft
}

fn layers(draft: &Draft) -> FrameLayers {
    cutlass_eval::layers_in(
        &Snapshot::new(draft),
        Micros(500_000),
        &mut SoftwareDevice::new(),
        &ReaderFactory::new(),
        &mut OpenClips::new(),
        0,
        None,
    )
    .expect("layers")
}

fn draw(renderer: &Renderer, draft: &Draft) -> Vec<u8> {
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer.draw_frame(&canvas, &layers(draft)).expect("draw");
    renderer.read(&canvas).expect("read")
}

fn at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * WIDTH + x) * 4) as usize;
    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
}

/// The body effect drawn on the bound clip's own canvas, if any.
fn body_of(frame: &FrameLayers) -> Option<&FrameLayers> {
    frame.layers.iter().find_map(|layer| match &layer.source {
        GpuSource::Nested(child) => child.layers.iter().find_map(|inner| match &inner.source {
            GpuSource::BodyEffect { subject, .. } => Some(subject.as_ref()),
            _ => None,
        }),
        _ => None,
    })
}

#[test]
fn a_bound_body_effect_reads_its_clip_as_the_subject() {
    let draft = scene(Some("recipe/neon-outline"));
    let frame = layers(&draft);
    let subject = body_of(&frame).expect("a body effect on the clip's canvas");
    assert_eq!((subject.width, subject.height), (WIDTH, HEIGHT));
    assert!(!subject.layers.is_empty(), "the square is its own subject");
    // A recipe that reads no subject stays a plain effect.
    assert!(body_of(&layers(&scene(Some("recipe/vignette")))).is_none());
}

#[test]
fn an_outline_rings_the_square_and_leaves_the_rest() {
    let Some(renderer) = renderer() else { return };
    let plain = draw(&renderer, &scene(None));
    let lit = draw(&renderer, &scene(Some("recipe/neon-outline")));
    // Where the rectangle starts and ends along the middle row and column.
    let grey = |x: u32, y: u32| at(&plain, x, y)[0] > 64;
    let left = (0..WIDTH).find(|x| grey(*x, 32)).expect("the rectangle");
    let right = (0..WIDTH)
        .rev()
        .find(|x| grey(*x, 32))
        .expect("the rectangle");
    let top = (0..HEIGHT).find(|y| grey(32, *y)).expect("the rectangle");
    let bottom = (0..HEIGHT)
        .rev()
        .find(|y| grey(32, *y))
        .expect("the rectangle");
    assert!(left >= 4 && top >= 4 && right + 4 < WIDTH && bottom + 4 < HEIGHT);
    // Just outside each side the line's cyan shows over the background.
    for (x, y) in [
        (left - 2, 32),
        (right + 2, 32),
        (32, top - 2),
        (32, bottom + 2),
    ] {
        let before = at(&plain, x, y);
        let after = at(&lit, x, y);
        assert!(
            after[2] > before[2] + 60 && after[1] > before[1] + 40,
            "({x},{y}) {before:?} -> {after:?}"
        );
    }
    // Far off, the background as it was.
    assert_eq!(at(&lit, 0, 0), at(&plain, 0, 0));
    // Inside the rectangle, its own grey.
    let inside = at(&lit, 32, 32);
    assert!(inside[0].abs_diff(at(&plain, 32, 32)[0]) <= 2, "{inside:?}");
}

#[test]
fn a_color_pop_keeps_colour_only_on_the_subject() {
    let Some(renderer) = renderer() else { return };
    let mut draft = scene(Some("recipe/color-pop"));
    draft.canvas_config.background = Some("#c03020".to_owned());
    draft.materials.material_colors[0].solid_color = "0xFF20A040".to_owned();
    let drawn = draw(&renderer, &draft);
    let square = at(&drawn, 32, 32);
    assert!(
        square[1] > square[0] + 60,
        "the square keeps its green: {square:?}"
    );
    // A bound effect works inside its clip, so the canvas round it keeps
    // its red.
    let world = at(&drawn, 0, 0);
    assert!(
        world[0] > world[1] + 100,
        "the background is untouched: {world:?}"
    );
}

#[test]
fn a_masked_outline_lights_only_inside_its_mask() {
    let Some(renderer) = renderer() else { return };
    let plain = draw(&renderer, &scene(None));
    let lit = draw(&renderer, &scene(Some("recipe/neon-outline")));
    // The effect cut to the same rectangle as the square: the ring just
    // outside the square is outside the mask too.
    let mut session = Session::open(scene(Some("recipe/neon-outline")));
    session
        .apply(
            0,
            &[Request::SetColorMask {
                segment_id: "fx".into(),
                material_id: "fx-mask".into(),
                mask: Some(Mask::new(MaskShape::Rectangle)),
            }],
        )
        .expect("mask");
    let masked = draw(&renderer, session.draft());
    let grey = |x: u32| at(&plain, x, 32)[0] > 64;
    let left = (0..WIDTH).find(|x| grey(*x)).expect("the rectangle");
    let ring = (left - 2, 32);
    assert!(
        at(&lit, ring.0, ring.1)[2] > at(&plain, ring.0, ring.1)[2] + 60,
        "unmasked, the ring shows"
    );
    assert_eq!(
        at(&masked, ring.0, ring.1),
        at(&plain, ring.0, ring.1),
        "masked, it does not"
    );
}

/// Each effect that lights a subject's edge is drawn in the colour picked
/// for it, and as it always was until one is.
#[test]
fn an_edge_effect_burns_in_the_colour_picked_for_it() {
    let Some(renderer) = renderer() else { return };
    let plain = draw(&renderer, &scene(None));
    for id in ["neon-outline", "electric-edge", "blue-flame", "body-fire"] {
        let draft = scene(Some(&format!("recipe/{id}")));
        let first = draw(&renderer, &draft);
        let recipe = cutlass_effects::bundled_recipe(&format!("recipe/{id}")).expect("bundled");
        let own = recipe
            .controls
            .iter()
            .find(|control| control.id == "colour")
            .expect("a colour");
        let painted = |colour: f32| {
            let mut session = Session::open(draft.clone());
            session
                .apply(
                    0,
                    &[Request::SetEffectControl {
                        segment_id: "fx".into(),
                        material_id: "fx-copy".into(),
                        control: "colour".to_owned(),
                        value: f64::from(colour),
                    }],
                )
                .expect("a colour is set");
            draw(&renderer, session.draft())
        };
        assert_eq!(painted(own.default), first, "{id} at its own colour");
        for (name, colour, channel) in [
            ("red", 16_711_680.0, 0),
            ("green", 65_280.0, 1),
            ("blue", 255.0, 2),
        ] {
            // The light added over the plain picture, each channel summed.
            let mut added = [0_i64; 3];
            for (lit, plain) in painted(colour).chunks(4).zip(plain.chunks(4)) {
                // Where the effect darkens the picture around the subject
                // there is no light to weigh.
                for c in 0..3 {
                    added[c] += i64::from(lit[c].saturating_sub(plain[c]));
                }
            }
            let other = (0..3).filter(|c| *c != channel).map(|c| added[c]).max();
            assert!(
                added[channel] > 500 && added[channel] > other.unwrap_or(0) * 3 / 2,
                "{id} in {name}: {added:?}"
            );
        }
    }
}
