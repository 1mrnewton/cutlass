//! The transitions that move or light both pictures as they swap: Corner
//! Turn, Streak Whip, Window Flash, Smoke Swirl, Burnt Cut and Roll In.

#![cfg(test)]

use cutlass_effects::{Crossing, TransitionKind};
use cutlass_render::{Layer, Renderer, Rgba};

const CORNERS: [&str; 4] = [
    "corner-turn",
    "corner-turn-right",
    "corner-turn-up",
    "corner-turn-down",
];
const WHIPS: [&str; 4] = [
    "streak-whip",
    "streak-whip-right",
    "diagonal-whip",
    "diagonal-whip-down",
];
const WINDOWS: [&str; 4] = ["window-flash", "band-flash", "cross-flash", "half-flash"];
const ROLLS: [&str; 4] = [
    "roll-in-down",
    "roll-in-up",
    "roll-in-left",
    "roll-in-right",
];

/// Wide, tall and square.
const SHAPES: [(u32, u32); 3] = [(160, 90), (90, 160), (100, 100)];

const RED: [u8; 4] = [230, 20, 20, 255];
const BLUE: [u8; 4] = [20, 20, 230, 255];

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

fn at(id: &str, t: f32) -> Crossing {
    TransitionKind::every()
        .into_iter()
        .find(|kind| kind.key() == id)
        .and_then(TransitionKind::recipe)
        .unwrap_or_else(|| panic!("{id} ships"))
        .at(t)
}

fn draw(
    renderer: &Renderer,
    crossing: &Crossing,
    (width, height): (u32, u32),
    outgoing: &[u8],
    incoming: &[u8],
) -> Vec<u8> {
    let canvas = renderer.canvas(width, height).expect("canvas");
    let picture = |bytes| Rgba {
        width,
        height,
        bytes,
    };
    renderer
        .draw(
            &canvas,
            &[Layer::Crossing {
                crossing,
                outgoing: picture(outgoing),
                incoming: picture(incoming),
            }],
        )
        .expect("draw");
    renderer.read(&canvas).expect("read")
}

fn picture((width, height): (u32, u32), colour: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| colour(x, y))
        .collect()
}

fn flat(size: (u32, u32), colour: [u8; 4]) -> Vec<u8> {
    picture(size, |_, _| colour)
}

fn pixel(frame: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
}

/// The share of a frame's pixels that pass `test`.
fn share(frame: &[u8], test: impl Fn([u8; 4]) -> bool) -> f32 {
    let hits = frame
        .chunks(4)
        .filter(|c| test([c[0], c[1], c[2], c[3]]))
        .count();
    hits as f32 / (frame.len() / 4) as f32
}

/// A picture part see-through: clearer to the left, with clear bands.
fn part_clear(size: (u32, u32), seed: u32) -> Vec<u8> {
    picture(size, |x, y| {
        let alpha = if y % 40 < 6 {
            0
        } else {
            (x * 6 + seed * 30).min(255)
        };
        let value = |k: u32| u8::try_from((x * k + y * 3 + seed * 50) % 256 * alpha / 255).unwrap();
        [value(2), value(5), value(7), u8::try_from(alpha).unwrap()]
    })
}

#[test]
fn each_starts_and_ends_on_the_very_pictures_whatever_is_see_through() {
    let Some(renderer) = renderer() else { return };
    let size = (96, 72);
    let (outgoing, incoming) = (part_clear(size, 1), part_clear(size, 4));
    let ids = CORNERS
        .into_iter()
        .chain(WHIPS)
        .chain(WINDOWS)
        .chain(ROLLS)
        .chain(["smoke-swirl", "burnt-cut"]);
    for id in ids {
        let near = |a: &[u8], b: &[u8]| a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 1);
        let start = draw(&renderer, &at(id, 0.0), size, &outgoing, &incoming);
        assert!(near(&start, &outgoing), "{id} starts elsewhere");
        let end = draw(&renderer, &at(id, 1.0), size, &outgoing, &incoming);
        assert!(near(&end, &incoming), "{id} ends elsewhere");
        for t in [0.1, 0.3, 0.5, 0.7, 0.9] {
            let frame = draw(&renderer, &at(id, t), size, &outgoing, &incoming);
            // Colour never passes its own alpha, or it would glow where
            // the frame is laid over something.
            assert!(
                frame
                    .chunks(4)
                    .all(|c| c[..3].iter().all(|v| *v <= c[3].saturating_add(2))),
                "{id} at {t} is not premultiplied"
            );
        }
    }
}

#[test]
fn a_turning_corner_always_fills_the_frame() {
    let Some(renderer) = renderer() else { return };
    for size in SHAPES {
        // A thin green line round each picture. Were the walls short of
        // the frame, their edges would be stretched over the gap.
        let framed = |inside: [u8; 4]| {
            picture(size, move |x, y| {
                if x < 2 || y < 2 || x >= size.0 - 2 || y >= size.1 - 2 {
                    [0, 255, 0, 255]
                } else {
                    inside
                }
            })
        };
        let (outgoing, incoming) = (framed(RED), framed(BLUE));
        for id in CORNERS {
            for step in 1..16u8 {
                let t = f32::from(step) / 16.0;
                let mut crossing = at(id, t);
                // Without the blur, so the lines stay lines.
                crossing.cross[13] = 0.0;
                let frame = draw(&renderer, &crossing, size, &outgoing, &incoming);
                let label = format!("{id} at {t}, {size:?}");
                assert_eq!(share(&frame, |c| c[3] < 254), 0.0, "{label} has holes");
                let dark = |c: [u8; 4]| c[..3].iter().map(|v| u32::from(*v)).sum::<u32>() < 90;
                assert_eq!(share(&frame, dark), 0.0, "{label} has black in it");
                let green = share(&frame, |c| c[1] > 90);
                assert!(green < 0.13, "{label}: {green} is edge");
            }
        }
    }
}

#[test]
fn a_corner_turns_the_way_its_name_says() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 90);
    let (outgoing, incoming) = (flat(size, RED), flat(size, BLUE));
    // The incoming picture comes from the side the other leaves for last.
    for (id, new, old) in [
        ("corner-turn", (158, 45), (2, 45)),
        ("corner-turn-right", (2, 45), (158, 45)),
        ("corner-turn-up", (80, 88), (80, 2)),
        ("corner-turn-down", (80, 2), (80, 88)),
    ] {
        let half = draw(&renderer, &at(id, 0.5), size, &outgoing, &incoming);
        let new = pixel(&half, size.0, new.0, new.1);
        let old = pixel(&half, size.0, old.0, old.1);
        assert!(new[2] > 120 && new[0] < 40, "{id}: {new:?}");
        assert!(old[0] > 120 && old[2] < 40, "{id}: {old:?}");
    }
    // The wall turned further from the camera is darker.
    let later = draw(
        &renderer,
        &at("corner-turn", 0.6),
        size,
        &outgoing,
        &incoming,
    );
    assert!(pixel(&later, size.0, 2, 45)[0] + 20 < pixel(&later, size.0, 157, 45)[2]);
}

#[test]
fn a_whip_keeps_fine_streaks_along_its_way() {
    let Some(renderer) = renderer() else { return };
    let size = (320, 180);
    // Soft blobs, which an even blur would leave with no fine detail.
    let blobs = |seed: f32| {
        picture(size, move |x, y| {
            let wave = ((x as f32 * 0.03 + seed).sin() + (y as f32 * 0.04).cos()) * 50.0 + 120.0;
            let v = wave as u8;
            [v, v, v, 255]
        })
    };
    let (outgoing, incoming) = (blobs(0.0), blobs(2.0));
    // The mean jump from one pixel to the next, across or down.
    let jumps = |frame: &[u8], dx: u32, dy: u32| {
        let mut sum = 0.0;
        for y in 0..size.1 - 1 {
            for x in 0..size.0 - 1 {
                let a = pixel(frame, size.0, x, y)[0];
                sum += f32::from(a.abs_diff(pixel(frame, size.0, x + dx, y + dy)[0]));
            }
        }
        sum / (size.0 * size.1) as f32
    };
    for id in ["streak-whip", "streak-whip-right"] {
        let frame = draw(&renderer, &at(id, 0.45), size, &outgoing, &incoming);
        let (along, across) = (jumps(&frame, 1, 0), jumps(&frame, 0, 1));
        assert!(across > 3.0, "{id} has no streaks: {across}");
        assert!(across > along * 3.0, "{id}: {across} across, {along} along");
        // `rough` 0 is a plain smear.
        let mut plain = at(id, 0.45);
        plain.cross[13] = 0.0;
        let plain = draw(&renderer, &plain, size, &outgoing, &incoming);
        assert!(jumps(&plain, 0, 1) < across * 0.5);
    }
    // The swap is a cut at the fastest moment: the pictures never mix.
    let (red, blue) = (flat(size, RED), flat(size, BLUE));
    for id in WHIPS {
        let before = draw(&renderer, &at(id, 0.49), size, &red, &blue);
        assert!(share(&before, |c| c[0] > c[2]) > 0.999, "{id}");
        let after = draw(&renderer, &at(id, 0.51), size, &red, &blue);
        assert!(share(&after, |c| c[2] > c[0]) > 0.999, "{id}");
    }
}

#[test]
fn a_window_shows_a_ghost_then_flashes_then_shows_the_next_shot() {
    let Some(renderer) = renderer() else { return };
    let cream = |c: [u8; 4]| c[0] > 240 && c[1] > 230 && c[2] > 205 && c[2] < 225;
    for size in SHAPES {
        let (outgoing, incoming) = (flat(size, RED), flat(size, BLUE));
        // The share of the frame each window takes.
        for (id, low, high) in [
            ("window-flash", 0.23, 0.27),
            ("band-flash", 0.47, 0.53),
            ("cross-flash", 0.25, 0.55),
            ("half-flash", 0.47, 0.53),
        ] {
            let frame = |t| draw(&renderer, &at(id, t), size, &outgoing, &incoming);
            let inside = |share: f32| {
                assert!((low..high).contains(&share), "{id}, {size:?}: {share}");
            };
            inside(share(&frame(0.1), |c| {
                c[2] > 200 && c[0] > 90 && c[0] < 160
            }));
            inside(share(&frame(0.3), cream));
            let clear = frame(0.6);
            inside(share(&clear, |c| c == BLUE));
            assert!(share(&clear, |c| c == RED) > 1.0 - high - 0.05, "{id}");
            assert_eq!(share(&frame(0.9), cream), 1.0, "{id} flashes whole");
        }
    }
    // Over clips that leave part of the canvas empty, the flash stays on
    // them.
    let size = SHAPES[0];
    let small = |colour: [u8; 4]| picture(size, move |x, _| if x < 80 { colour } else { [0; 4] });
    let (outgoing, incoming) = (small(RED), small(BLUE));
    let frame = draw(
        &renderer,
        &at("window-flash", 0.9),
        size,
        &outgoing,
        &incoming,
    );
    assert!(cream(pixel(&frame, size.0, 40, 45)));
    assert_eq!(pixel(&frame, size.0, 120, 45), [0; 4]);
}

#[test]
fn smoke_hides_the_line_where_the_pictures_swap() {
    let Some(renderer) = renderer() else { return };
    for size in SHAPES {
        let (outgoing, incoming) = (flat(size, RED), flat(size, BLUE));
        let mut before = 0.0;
        for step in 1..20u8 {
            let t = f32::from(step) / 20.0;
            let frame = draw(&renderer, &at("smoke-swirl", t), size, &outgoing, &incoming);
            // No bare pixel of one picture touches a bare one of the other.
            let bare = |x, y| {
                let c = pixel(&frame, size.0, x, y);
                if c[0] > 200 && c[2] < 70 {
                    1
                } else if c[2] > 200 && c[0] < 70 {
                    2
                } else {
                    0
                }
            };
            for y in 0..size.1 - 1 {
                for x in 0..size.0 - 1 {
                    for pair in [bare(x + 1, y), bare(x, y + 1)] {
                        assert!(
                            bare(x, y) * pair != 2,
                            "a bare swap at {x}, {y}, t {t}, {size:?}"
                        );
                    }
                }
            }
            // The next picture only ever gains ground.
            let swapped = share(&frame, |c| c[2] > 200 && c[0] < 70);
            assert!(swapped + 0.03 >= before, "{swapped} after {before} at {t}");
            before = swapped;
        }
        let half = draw(
            &renderer,
            &at("smoke-swirl", 0.5),
            size,
            &outgoing,
            &incoming,
        );
        let white = share(&half, |c| c[..3].iter().all(|v| *v > 170));
        assert!(white > 0.12, "{white} smoke, {size:?}");
        // It comes from below.
        assert!(pixel(&half, size.0, size.0 / 2, size.1 - 1)[2] > 150);
        assert!(pixel(&half, size.0, 1, 0)[0] > 150);
    }
}

#[test]
fn a_burnt_cut_blows_out_the_next_shot_and_keeps_its_blacks() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 48);
    // The next shot is grey on the left and black on the right.
    let incoming = picture(size, |x, _| {
        if x < 32 {
            [110, 110, 110, 255]
        } else {
            [0, 0, 0, 255]
        }
    });
    let black = flat(size, [0, 0, 0, 255]);
    let frame =
        |t, outgoing: &[u8]| draw(&renderer, &at("burnt-cut", t), size, outgoing, &incoming);
    let hot = frame(0.18, &black);
    let grey = pixel(&hot, size.0, 16, 24);
    assert!(grey[0] > 200, "{grey:?}");
    assert!(grey[0] > grey[2] + 15, "warm: {grey:?}");
    assert_eq!(pixel(&hot, size.0, 48, 24), [0, 0, 0, 255], "fog");
    // It settles without turning back.
    let mut last = 255;
    for t in [0.2, 0.3, 0.45, 0.6, 0.8, 1.0] {
        let now = pixel(&frame(t, &black), size.0, 16, 24)[0];
        assert!(now <= last, "{now} after {last} at {t}");
        last = now;
    }
    assert_eq!(last, 110);
    // The old shot is ghosted into the dark half, then gone.
    let red = flat(size, RED);
    assert!(pixel(&frame(0.2, &red), size.0, 48, 24)[0] > 150);
    assert!(pixel(&frame(0.95, &red), size.0, 48, 24)[0] < 12);
}

#[test]
fn a_shot_rolls_in_over_the_still_one_and_lands_bright() {
    let Some(renderer) = renderer() else { return };
    let size = (120, 120);
    let outgoing = picture(size, |x, y| {
        let v = u8::try_from(40 + (x * 3 + y * 5) % 90).unwrap();
        [v, v, 60, 255]
    });
    let incoming = flat(size, [120, 120, 120, 255]);
    for (id, old, new) in [
        ("roll-in-down", (60, 116), (60, 4)),
        ("roll-in-up", (60, 4), (60, 116)),
        ("roll-in-left", (4, 60), (116, 60)),
        ("roll-in-right", (116, 60), (4, 60)),
    ] {
        let early = draw(&renderer, &at(id, 0.2), size, &outgoing, &incoming);
        let same =
            |(x, y): (u32, u32)| pixel(&early, size.0, x, y) == pixel(&outgoing, size.0, x, y);
        assert!(same(old), "{id} moved the old shot");
        assert!(!same(new), "{id} has not come in");
        let landed = draw(&renderer, &at(id, 0.76), size, &outgoing, &incoming);
        for (x, y) in [old, new, (60, 60)] {
            let c = pixel(&landed, size.0, x, y);
            assert!(c[0] > 160 && c[0] < 185, "{id} lands at {c:?}");
        }
    }
}
