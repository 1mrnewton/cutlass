//! A recipe effect bound to one clip changes that clip alone: its
//! see-through parts stay see-through, so the canvas round a small or
//! round picture keeps its own colour. An effect's controls take keys, so
//! a blur holds, a lens moves or a tint comes up.

#![cfg(test)]

use cutlass_eval::{FrameLayers, GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{Draft, ShapeKind, TrackType};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// A dark canvas with a mid grey disc `size` pixels across in the middle,
/// see-through round it, and `effect` on an effect row over it, bound to
/// the disc when `bound`.
fn scene(effect: &str, size: f64, bound: bool) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#202020".to_owned());
    let mut session = Session::open(draft);
    let mut requests = vec![
        Request::AddShape {
            track_id: "shapes".into(),
            segment_id: "disc".into(),
            material_id: "disc-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            kind: ShapeKind::Circle,
        },
        Request::SetShapeSize {
            segment_id: "disc".into(),
            width: size,
            height: size,
        },
        Request::SetShapeFill {
            segment_id: "disc".into(),
            color: "#808080".to_owned(),
            opacity: 1.0,
        },
        Request::AddEffect {
            track_id: "fx".into(),
            segment_id: "fx".into(),
            material_id: "fx-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            effect_id: effect.to_owned(),
        },
    ];
    if bound {
        requests.push(Request::BindEffect {
            segment_id: "fx".into(),
            clip: Some("disc".into()),
        });
    }
    session.apply(0, &requests).expect("scene");
    session.draft().clone()
}

fn layers(draft: &Draft, time: i64) -> FrameLayers {
    cutlass_eval::layers_in(
        &Snapshot::new(draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        &ReaderFactory::new(),
        &mut OpenClips::new(),
        0,
        None,
    )
    .expect("layers")
}

fn draw(renderer: &Renderer, draft: &Draft, time: i64) -> Vec<u8> {
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer
        .draw_frame(&canvas, &layers(draft, time))
        .expect("draw");
    renderer.read(&canvas).expect("read")
}

fn at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * WIDTH + x) * 4) as usize;
    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
}

#[test]
fn a_colour_recipe_bound_to_a_small_clip_leaves_the_canvas_round_it() {
    let Some(renderer) = renderer() else { return };
    let warm = draw(&renderer, &scene("recipe/golden-hour", 16.0, true), 500_000);
    let plain = draw(
        &renderer,
        &scene("recipe/golden-hour", 16.0, false),
        500_000,
    );
    let corner = at(&warm, 2, 2);
    for channel in 0..3 {
        assert!(
            corner[channel].abs_diff(0x20) <= 1,
            "the canvas round the clip stays dark grey, not {corner:?}"
        );
    }
    let middle = at(&warm, WIDTH / 2, HEIGHT / 2);
    assert!(
        middle[0] > middle[2] + 20,
        "the clip itself turns warm: {middle:?}"
    );
    // Unbound, the same recipe warms everything under it, canvas too.
    let whole = at(&plain, 2, 2);
    assert!(whole[0] > whole[2] + 5, "unbound it covers: {whole:?}");
}

/// The share of the disc's own pixels drawn at `time`: those that are not
/// the canvas.
fn shown(renderer: &Renderer, draft: &Draft, time: i64, size: f64) -> f64 {
    let frame = draw(renderer, draft, time);
    let half = size / 2.0 - 1.5;
    let (cx, cy) = (f64::from(WIDTH) / 2.0, f64::from(HEIGHT) / 2.0);
    let (mut inside, mut drawn) = (0, 0);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (dx, dy) = (f64::from(x) + 0.5 - cx, f64::from(y) + 0.5 - cy);
            if dx.hypot(dy) > half {
                continue;
            }
            inside += 1;
            if at(&frame, x, y)[0] > 0x40 {
                drawn += 1;
            }
        }
    }
    f64::from(drawn) / f64::from(inside)
}

#[test]
fn a_smoke_reveal_on_a_small_clip_runs_as_it_does_on_a_larger_one() {
    let Some(renderer) = renderer() else { return };
    // Smoke Reveal runs 1.4 s at speed 1.
    let times = [
        250_000, 350_000, 500_000, 650_000, 800_000, 950_000, 1_100_000, 1_250_000,
    ];
    let run = |size: f64| -> Vec<f64> {
        let draft = scene("recipe/smoke-reveal", size, true);
        times
            .iter()
            .map(|time| shown(&renderer, &draft, *time, size))
            .collect()
    };
    let (small, large) = (run(12.0), run(36.0));
    for shares in [&small, &large] {
        assert!(
            shares.windows(2).all(|pair| pair[1] + 0.02 >= pair[0]),
            "it only ever shows more: {shares:?}"
        );
        assert!(
            shares[0] < 0.5 && shares[shares.len() - 1] > 0.9,
            "{shares:?}"
        );
    }
    // Its noise is laid over its own box, so the small disc is not
    // whole while the larger one is still half hidden.
    for (a, b) in small.iter().zip(&large) {
        assert!(
            (a - b).abs() < 0.12,
            "small {small:?} against large {large:?}"
        );
    }
}

/// `draft` with keys on the effect clip's control `name` at each
/// `(offset, value)`.
fn keyed(draft: Draft, name: &str, keys: &[(i64, f64)]) -> Draft {
    let mut session = Session::open(draft);
    let requests: Vec<Request> = keys
        .iter()
        .map(|(offset, value)| Request::KeyValues {
            segment_id: "fx".into(),
            offset: Micros(*offset),
            values: vec![(format!("KFTypeEffectControl_{name}"), *value)],
        })
        .collect();
    session.apply(0, &requests).expect("keys");
    session.draft().clone()
}

/// How many pixels are neither the canvas nor the disc: the soft edge a
/// blur leaves.
fn soft_pixels(frame: &[u8]) -> usize {
    frame
        .chunks(4)
        .filter(|pixel| pixel[0] > 0x28 && pixel[0] < 0x78)
        .count()
}

#[test]
fn a_keyed_blur_amount_holds_between_its_keys_on_playback_and_export() {
    let Some(renderer) = renderer() else { return };
    let draft = keyed(
        scene("recipe/blur", 20.0, false),
        "blur",
        &[(0, 0.0), (500_000, 3.0), (2_000_000, 3.0)],
    );
    let sharp = soft_pixels(&draw(&renderer, &draft, 0));
    let held = draw(&renderer, &draft, 1_200_000);
    assert!(
        soft_pixels(&held) > sharp + 40,
        "keyed up, the disc is soft: {sharp} then {}",
        soft_pixels(&held)
    );
    // The same time drawn again, as export draws it, is the same frame.
    assert_eq!(held, draw(&renderer, &draft, 1_200_000));
}

#[test]
fn a_lens_follows_its_keyed_centre() {
    let draft = keyed(
        scene("recipe/lens", 20.0, false),
        "x",
        &[(0, -0.3), (1_000_000, 0.3)],
    );
    let lens_x = |time: i64| {
        layers(&draft, time)
            .layers
            .iter()
            .find_map(|layer| match &layer.source {
                GpuSource::Effect(steps, _) => Some(steps[0].values[2]),
                _ => None,
            })
            .expect("the lens")
    };
    assert!((lens_x(0) + 0.3).abs() < 1e-6);
    assert!(lens_x(500_000).abs() < 1e-6);
    assert!((lens_x(1_000_000) - 0.3).abs() < 1e-6);
}

#[test]
fn a_bound_tint_colours_its_clip_by_its_keyed_amount_and_leaves_the_canvas() {
    let Some(renderer) = renderer() else { return };
    let draft = keyed(
        scene("recipe/tint", 20.0, true),
        "amount",
        &[(0, 0.0), (1_000_000, 1.0)],
    );
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    let before = draw(&renderer, &draft, 0);
    let after = draw(&renderer, &draft, 1_000_000);
    let grey = at(&before, cx, cy);
    assert!(
        grey[0].abs_diff(grey[2]) <= 2,
        "no tint yet, the disc is grey: {grey:?}"
    );
    let warm = at(&after, cx, cy);
    assert!(
        warm[0] > warm[1] && warm[1] > warm[2] + 10,
        "keyed up, the disc takes the tint's amber: {warm:?}"
    );
    for frame in [&before, &after] {
        let corner = at(frame, 2, 2);
        for channel in 0..3 {
            assert!(
                corner[channel].abs_diff(0x20) <= 1,
                "the canvas round the clip stays dark grey, not {corner:?}"
            );
        }
    }
}

/// The rule an unbound effect keeps: it changes every row under its own
/// lane, the canvas too, and no row above it. So bars or a title meant to
/// stay clean go on a lane over the effect lane, and one effect lane over
/// everything it should touch covers all of it at once.
#[test]
fn an_unbound_effect_changes_the_rows_under_its_lane_and_none_above() {
    let Some(renderer) = renderer() else { return };
    let mut draft = scene("recipe/tint", 30.0, false);
    // The disc under the effect lane is now a wide plate.
    let mut session = Session::open(draft);
    session
        .apply(
            0,
            &[
                Request::SetShapeSize {
                    segment_id: "disc".into(),
                    width: 60.0,
                    height: 36.0,
                },
                Request::SetEffectControl {
                    segment_id: "fx".into(),
                    material_id: "fx-m".into(),
                    control: "amount".to_owned(),
                    value: 1.0,
                },
                Request::InsertTrackAt {
                    track_id: "over".into(),
                    kind: TrackType::Sticker,
                    index: 0,
                },
                Request::AddShape {
                    track_id: "over".into(),
                    segment_id: "badge".into(),
                    material_id: "badge-m".into(),
                    start: Micros(0),
                    duration: Micros(2_000_000),
                    kind: ShapeKind::Circle,
                },
                Request::SetShapeSize {
                    segment_id: "badge".into(),
                    width: 10.0,
                    height: 10.0,
                },
                Request::SetShapeFill {
                    segment_id: "badge".into(),
                    color: "#808080".to_owned(),
                    opacity: 1.0,
                },
            ],
        )
        .expect("rows");
    draft = session.draft().clone();
    let order: Vec<&str> = draft.tracks.iter().map(|track| track.id.as_str()).collect();
    assert_eq!(
        order[..3],
        ["over", "fx", "shapes"],
        "the badge's lane is over the effect's"
    );
    let frame = draw(&renderer, &draft, 500_000);
    let above = at(&frame, WIDTH / 2, HEIGHT / 2);
    assert!(
        above[0].abs_diff(above[2]) <= 2,
        "the badge over the effect stays grey: {above:?}"
    );
    let below = at(&frame, 6, HEIGHT / 2);
    assert!(
        below[0] > below[2] + 20,
        "the plate under it takes the tint: {below:?}"
    );
    let canvas = at(&frame, 1, 1);
    assert!(
        canvas[0] > canvas[2],
        "unbound, the canvas takes it too: {canvas:?}"
    );
}

/// A grey colour clip on the main row, a small grey badge over it, and a
/// full tint on an effect lane over both, aimed at the main video when
/// `main_only`.
fn over_main(main_only: bool) -> Draft {
    let mut session = Session::open({
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = WIDTH as i32;
        draft.canvas_config.height = HEIGHT as i32;
        draft
    });
    let mut requests = vec![
        Request::AddColor {
            track_id: "main".into(),
            segment_id: "plate".into(),
            material_id: "plate-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            color: "#808080".to_owned(),
        },
        Request::AddShape {
            track_id: "over".into(),
            segment_id: "badge".into(),
            material_id: "badge-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            kind: ShapeKind::Circle,
        },
        Request::SetShapeSize {
            segment_id: "badge".into(),
            width: 10.0,
            height: 10.0,
        },
        Request::SetShapeFill {
            segment_id: "badge".into(),
            color: "#808080".to_owned(),
            opacity: 1.0,
        },
        Request::InsertTrackAt {
            track_id: "fx".into(),
            kind: TrackType::Effect,
            index: 0,
        },
        Request::AddEffect {
            track_id: "fx".into(),
            segment_id: "fx".into(),
            material_id: "fx-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            effect_id: "recipe/tint".to_owned(),
        },
        Request::SetEffectControl {
            segment_id: "fx".into(),
            material_id: "fx-m".into(),
            control: "amount".to_owned(),
            value: 1.0,
        },
    ];
    if main_only {
        requests.push(Request::EffectOnMainVideo {
            segment_id: "fx".into(),
        });
    }
    session.apply(0, &requests).expect("scene");
    session.draft().clone()
}

/// Aimed at the main video, an effect on the top lane changes the main
/// row's clip and leaves what is drawn over it, as an overlay would be.
#[test]
fn an_effect_on_the_main_video_leaves_what_is_over_the_main_row() {
    let Some(renderer) = renderer() else { return };
    let draft = over_main(true);
    assert_eq!(
        draft.main_track().map(|track| track.id.as_str()),
        Some("main")
    );
    assert_eq!(
        draft.tracks[0].id.as_str(),
        "fx",
        "the effect lane is on top"
    );
    let frame = draw(&renderer, &draft, 500_000);
    let badge = at(&frame, WIDTH / 2, HEIGHT / 2);
    assert!(
        badge[0].abs_diff(badge[2]) <= 2,
        "the badge over the main row stays grey: {badge:?}"
    );
    let plate = at(&frame, 4, HEIGHT / 2);
    assert!(
        plate[0] > plate[2] + 20,
        "the main row's clip takes the tint: {plate:?}"
    );
    // Over every video, the same lane tints the badge too.
    let all = draw(&renderer, &over_main(false), 500_000);
    let badge = at(&all, WIDTH / 2, HEIGHT / 2);
    assert!(
        badge[0] > badge[2] + 20,
        "over all, the badge is tinted: {badge:?}"
    );
}

/// A blue plate with a white one over it, both filling the canvas, and
/// `effect` bound to the white one.
fn white_over_blue(effect: &str) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    let mut session = Session::open(draft);
    let mut requests = Vec::new();
    for (track, clip, color) in [("low", "blue", "#0000ff"), ("top", "white", "#ffffff")] {
        requests.push(Request::AddShape {
            track_id: track.into(),
            segment_id: clip.into(),
            material_id: format!("{clip}-m").into(),
            start: Micros(0),
            duration: Micros(4_000_000),
            kind: ShapeKind::Rectangle,
        });
        requests.push(Request::SetShapeSize {
            segment_id: clip.into(),
            width: f64::from(WIDTH),
            height: f64::from(HEIGHT),
        });
        requests.push(Request::SetShapeFill {
            segment_id: clip.into(),
            color: color.to_owned(),
            opacity: 1.0,
        });
    }
    requests.push(Request::AddEffect {
        track_id: "fx".into(),
        segment_id: "fx".into(),
        material_id: "fx-m".into(),
        start: Micros(0),
        duration: Micros(4_000_000),
        effect_id: effect.to_owned(),
    });
    requests.push(Request::BindEffect {
        segment_id: "fx".into(),
        clip: Some("white".into()),
    });
    session.apply(0, &requests).expect("two plates");
    session.draft().clone()
}

/// Every effect built on the reveal block, half way over another clip,
/// shows that clip where its own is still hidden, and never black. Playback
/// and export draw this same frame.
#[test]
fn a_reveal_half_way_shows_the_clip_below_and_not_black() {
    let Some(renderer) = renderer() else { return };
    let reveals: Vec<_> = cutlass_effects::bundled()
        .iter()
        .filter(|recipe| {
            recipe
                .passes
                .iter()
                .any(|pass| pass.block == cutlass_effects::Block::Reveal)
        })
        .collect();
    assert_eq!(reveals.len(), 21);
    for recipe in reveals {
        let run = recipe.run().expect("a reveal has a run");
        #[allow(clippy::cast_possible_truncation)]
        let half = (f64::from(run) * 500_000.0) as i64;
        let draft = white_over_blue(&recipe.effect_id());
        let frame = draw(&renderer, &draft, half);
        let (mut white, mut blue) = (0, 0);
        for pixel in frame.chunks(4) {
            // White gives way to blue, and pulled apart into colours it is
            // still bright in one of them: nothing is dark.
            assert!(
                pixel[..3].iter().any(|channel| *channel > 200) && pixel[3] == 255,
                "{} is dark at half way: {pixel:?}",
                recipe.id
            );
            white += u32::from(pixel[0] > 200);
            blue += u32::from(pixel[0] < 50 && pixel[2] > 200);
        }
        assert!(white > 100 && blue > 100, "{}: {white} {blue}", recipe.id);
        // Once it has run, the clip is whole.
        let done = draw(&renderer, &draft, 3_900_000);
        assert!(
            done.chunks(4).all(|pixel| pixel[0] > 250),
            "{} does not finish",
            recipe.id
        );
        // Reversed, it starts whole and has gone from over the lower clip
        // by the end of its run.
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::SetEffectControl {
                    segment_id: "fx".into(),
                    material_id: "fx-copy".into(),
                    control: "reverse".to_owned(),
                    value: 1.0,
                }],
            )
            .expect("reverse");
        let gone = draw(&renderer, session.draft(), 3_900_000);
        assert!(
            gone.chunks(4).all(|pixel| pixel[0] < 5 && pixel[2] > 250),
            "{} reversed leaves something",
            recipe.id
        );
        let whole = draw(&renderer, session.draft(), 0);
        assert!(
            whole.chunks(4).all(|pixel| pixel[0] > 240),
            "{} reversed does not start whole",
            recipe.id
        );
    }
}
