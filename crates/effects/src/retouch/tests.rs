use cutlass_model::{Draft, MaterialEffect, MaterialId, Segment, TimeRange};

use super::*;

const SIZE: u32 = 400;

/// The face every test draws: its box and points in pixels.
const BOX: [f32; 4] = [100.0, 80.0, 300.0, 320.0];
const EYES: [(f32, f32); 2] = [(160.0, 170.0), (240.0, 170.0)];
const NOSE: (f32, f32) = (200.0, 220.0);
const MOUTH: [(f32, f32); 2] = [(170.0, 260.0), (230.0, 260.0)];

const SKIN: [f32; 3] = [0.80, 0.58, 0.47];
const BACKGROUND: [f32; 3] = [0.30, 0.35, 0.50];

fn face() -> RetouchFace {
    let unit = |(x, y): (f32, f32)| (x / SIZE as f32, y / SIZE as f32);
    RetouchFace {
        x0: BOX[0] / SIZE as f32,
        y0: BOX[1] / SIZE as f32,
        x1: BOX[2] / SIZE as f32,
        y1: BOX[3] / SIZE as f32,
        points: [EYES[0], EYES[1], NOSE, MOUTH[0], MOUTH[1]].map(unit),
        weight: 1.0,
    }
}

fn only(key: SkinKey, value: f32) -> Retouch {
    let mut skin = Skin::default();
    skin.set(key, value);
    Retouch {
        skin,
        faces: vec![face()],
    }
}

/// A little fixed noise, -1 to 1.
fn noise(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    (h >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
}

/// What to paint over the plain face.
#[derive(Clone, Copy, Default)]
struct Marks {
    /// A small dark spot on the left cheek.
    spot: bool,
    /// A thin dark line across the forehead.
    line: bool,
    /// A light patch on the right cheek.
    shine: bool,
    /// A red patch on the right cheek.
    red: bool,
    /// A dark patch under the left eye, or the same on the forehead.
    circle: Option<(f32, f32)>,
    /// A dark band along the left smile line, or the same on the forehead.
    fold: Option<(f32, f32)>,
}

const UNDER_EYE: (f32, f32) = (160.0, 195.6);
const FOREHEAD: (f32, f32) = (200.0, 115.0);
const SPOT: (f32, f32) = (140.0, 230.0);
const SHINE: (f32, f32) = (255.0, 240.0);

/// The fold's two ends, for the left side, as `on_smile_lines` places it.
fn fold_ends() -> [(f32, f32); 2] {
    let gap = EYES[1].0 - EYES[0].0;
    [
        (NOSE.0 - 0.33 * gap, NOSE.1),
        (MOUTH[0].0 - 0.12 * gap, MOUTH[0].1 + 0.06 * gap),
    ]
}

fn near_segment(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (abx, aby) = (b.0 - a.0, b.1 - a.1);
    let t = (((p.0 - a.0) * abx + (p.1 - a.1) * aby) / (abx * abx + aby * aby)).clamp(0.0, 1.0);
    (a.0 + abx * t - p.0).hypot(a.1 + aby * t - p.1)
}

/// A skin-coloured face with fine texture, dark eyes, on a blue-grey
/// background, with `marks` painted on; opaque.
fn picture(marks: Marks) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    let (cx, cy) = ((BOX[0] + BOX[2]) / 2.0, (BOX[1] + BOX[3]) / 2.0);
    let (ax, ay) = ((BOX[2] - BOX[0]) / 2.0, (BOX[3] - BOX[1]) / 2.0);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = (x as f32 + 0.5, y as f32 + 0.5);
            let inside = ((p.0 - cx) / ax).powi(2) + ((p.1 - cy) / ay).powi(2) < 1.0;
            let mut c = if inside {
                let grain = 1.0 + 0.04 * noise(x, y);
                SKIN.map(|v| v * grain)
            } else {
                BACKGROUND
            };
            let dark = |c: &mut [f32; 3], by: f32| *c = c.map(|v| v * by);
            for eye in EYES {
                if ((p.0 - eye.0) / 14.0).powi(2) + ((p.1 - eye.1) / 7.0).powi(2) < 1.0 {
                    c = [0.08, 0.08, 0.10];
                }
            }
            if marks.spot && (p.0 - SPOT.0).hypot(p.1 - SPOT.1) < 3.0 {
                dark(&mut c, 0.7);
            }
            if marks.line && (p.1 - 140.0).abs() < 1.0 && (170.0..230.0).contains(&p.0) {
                dark(&mut c, 0.87);
            }
            if marks.shine && (p.0 - SHINE.0).hypot(p.1 - SHINE.1) < 9.0 {
                c = c.map(|v| v * 1.13);
            }
            if marks.red && (p.0 - SHINE.0).hypot(p.1 - SHINE.1) < 10.0 {
                c = [c[0] * 1.06, c[1] * 0.86, c[2] * 0.95];
            }
            if let Some(at) = marks.circle
                && ((p.0 - at.0) / 20.0).powi(2) + ((p.1 - at.1) / 8.0).powi(2) < 1.0
            {
                dark(&mut c, 0.85);
            }
            if let Some(shift) = marks.fold {
                let [a, b] = fold_ends();
                let a = (a.0 + shift.0, a.1 + shift.1);
                let b = (b.0 + shift.0, b.1 + shift.1);
                if near_segment(p, a, b) < 2.0 {
                    dark(&mut c, 0.87);
                }
            }
            for v in c {
                bytes.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            bytes.push(255);
        }
    }
    bytes
}

fn touched(retouch: &Retouch, marks: Marks) -> (Vec<u8>, Vec<u8>) {
    let before = picture(marks);
    let mut after = before.clone();
    retouch.apply(&mut after, SIZE, SIZE);
    (before, after)
}

fn luma_at(bytes: &[u8], (x, y): (f32, f32)) -> f32 {
    let i = (y as usize * SIZE as usize + x as usize) * 4;
    luma([bytes[i], bytes[i + 1], bytes[i + 2]].map(|v| f32::from(v) / 255.0))
}

/// The mean light in a square of half side `r` about `at`.
fn mean_luma(bytes: &[u8], at: (f32, f32), r: i32) -> f32 {
    let mut sum = 0.0;
    let mut n = 0.0;
    for dy in -r..=r {
        for dx in -r..=r {
            sum += luma_at(bytes, (at.0 + dx as f32, at.1 + dy as f32));
            n += 1.0;
        }
    }
    sum / n
}

fn spread(bytes: &[u8], at: (f32, f32), r: i32) -> f32 {
    let mean = mean_luma(bytes, at, r);
    let mut sum = 0.0;
    let mut n = 0.0;
    for dy in -r..=r {
        for dx in -r..=r {
            sum += (luma_at(bytes, (at.0 + dx as f32, at.1 + dy as f32)) - mean).powi(2);
            n += 1.0;
        }
    }
    (sum / n).sqrt()
}

/// How dark the mark at `at` is against the skin `away` from it, as a
/// share kept after the touch-up.
fn kept(before: &[u8], after: &[u8], at: (f32, f32), away: (f32, f32), r: i32) -> f32 {
    let depth = |bytes: &[u8]| mean_luma(bytes, away, 2) - mean_luma(bytes, at, r);
    depth(after) / depth(before)
}

#[test]
fn no_face_no_slider_or_a_face_gone_leaves_the_picture() {
    let before = picture(Marks::default());
    let mut skin = Skin::default();
    skin.set(SkinKey::Smooth, 1.0);
    let gone = RetouchFace {
        weight: 0.0,
        ..face()
    };
    let flat = RetouchFace {
        x1: face().x0,
        ..face()
    };
    for retouch in [
        Retouch {
            skin,
            faces: Vec::new(),
        },
        Retouch {
            skin: Skin::default(),
            faces: vec![face()],
        },
        Retouch {
            skin,
            faces: vec![gone, flat],
        },
    ] {
        assert!(retouch.is_identity());
        let mut after = before.clone();
        retouch.apply(&mut after, SIZE, SIZE);
        assert_eq!(after, before);
    }
    // A buffer of the wrong size is left alone.
    let mut short = vec![9; 12];
    only(SkinKey::Smooth, 1.0).apply(&mut short, SIZE, SIZE);
    assert_eq!(short, vec![9; 12]);
}

#[test]
fn smooth_flattens_skin_texture_keeps_the_eyes_and_leaves_the_background() {
    let (before, after) = touched(&only(SkinKey::Smooth, 1.0), Marks::default());
    let cheek = (250.0, 250.0);
    let rough = spread(&before, cheek, 6);
    let smooth = spread(&after, cheek, 6);
    assert!(smooth < 0.4 * rough, "{rough} -> {smooth}");
    // The eye's edge against the skin keeps its contrast.
    let eye =
        |bytes: &[u8]| mean_luma(bytes, (EYES[0].0 + 22.0, EYES[0].1), 1) - luma_at(bytes, EYES[0]);
    assert!(
        eye(&after) > 0.9 * eye(&before),
        "{} -> {}",
        eye(&before),
        eye(&after)
    );
    // Outside the face's region nothing moves; past the face's own
    // ellipse, in the background, nothing either.
    let middle = ((BOX[0] + BOX[2]) / 2.0, (BOX[1] + BOX[3]) / 2.0 - 12.0);
    let (ax, ay) = (0.56 * 200.0, 0.66 * 240.0);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = (x as f32 + 0.5, y as f32 + 0.5);
            let i = ((y * SIZE + x) * 4) as usize;
            let out = ((p.0 - middle.0) / ax).powi(2) + ((p.1 - middle.1) / ay).powi(2) >= 1.0;
            let plain = |dx: i32, dy: i32| {
                let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                if !(0..SIZE as i32).contains(&xx) || !(0..SIZE as i32).contains(&yy) {
                    return true;
                }
                let j = ((yy as u32 * SIZE + xx as u32) * 4) as usize;
                before[j..j + 3] == picture_background()
            };
            let background = [
                (0, 0),
                (8, 0),
                (-8, 0),
                (0, 8),
                (0, -8),
                (6, 6),
                (-6, 6),
                (6, -6),
                (-6, -6),
            ]
            .iter()
            .all(|&(dx, dy)| plain(dx, dy));
            if out || background {
                assert_eq!(after[i..i + 4], before[i..i + 4], "{x}, {y}");
            }
        }
    }
}

fn picture_background() -> [u8; 3] {
    BACKGROUND.map(|v| (v * 255.0).round() as u8)
}

#[test]
fn clear_blemishes_heals_a_small_dark_spot() {
    let marks = Marks {
        spot: true,
        ..Marks::default()
    };
    let (before, after) = touched(&only(SkinKey::Blemishes, 1.0), marks);
    let share = kept(&before, &after, SPOT, (SPOT.0 + 12.0, SPOT.1), 1);
    assert!(share < 0.35, "{share}");
    // Plain skin with no spot hardly moves.
    let plain = (250.0, 250.0);
    assert!((mean_luma(&after, plain, 4) - mean_luma(&before, plain, 4)).abs() < 0.01);
}

#[test]
fn dewrinkle_lifts_a_thin_line() {
    let marks = Marks {
        line: true,
        ..Marks::default()
    };
    let (before, after) = touched(&only(SkinKey::Dewrinkle, 1.0), marks);
    let share = kept(&before, &after, (200.0, 140.0), (200.0, 150.0), 0);
    assert!(share < 0.6, "{share}");
}

#[test]
fn even_evens_a_light_patch() {
    let marks = Marks {
        shine: true,
        ..Marks::default()
    };
    let (before, after) = touched(&only(SkinKey::Even, 1.0), marks);
    // A light patch: the share of its lift left.
    let share = kept(&before, &after, SHINE, (SHINE.0 - 20.0, SHINE.1 + 20.0), 2);
    assert!(share < 0.7, "{share}");
}

#[test]
fn clear_turns_a_red_patch_toward_the_skin() {
    let marks = Marks {
        red: true,
        ..Marks::default()
    };
    let (before, after) = touched(&only(SkinKey::Clear, 1.0), marks);
    let redness = |bytes: &[u8], at: (f32, f32)| {
        let i = (at.1 as usize * SIZE as usize + at.0 as usize) * 4;
        let c = [bytes[i], bytes[i + 1], bytes[i + 2]].map(|v| f32::from(v) / 255.0);
        c[0] - c[1]
    };
    let skin = (SHINE.0 - 25.0, SHINE.1 + 15.0);
    let gap = |bytes: &[u8]| redness(bytes, SHINE) - redness(bytes, skin);
    assert!(
        gap(&after) < 0.5 * gap(&before),
        "{} -> {}",
        gap(&before),
        gap(&after)
    );
    // The light stays.
    assert!((luma_at(&after, SHINE) - luma_at(&before, SHINE)).abs() < 0.03);
}

#[test]
fn whitening_lightens_skin_not_the_eyes() {
    let (before, after) = touched(&only(SkinKey::Whiten, 1.0), Marks::default());
    let cheek = (250.0, 250.0);
    assert!(mean_luma(&after, cheek, 3) > mean_luma(&before, cheek, 3) + 0.05);
    assert!((luma_at(&after, EYES[0]) - luma_at(&before, EYES[0])).abs() < 0.01);
}

#[test]
fn dark_circles_lifts_under_the_eyes_and_nowhere_else() {
    let retouch = only(SkinKey::DarkCircles, 1.0);
    let (before, after) = touched(
        &retouch,
        Marks {
            circle: Some(UNDER_EYE),
            ..Marks::default()
        },
    );
    let share = kept(
        &before,
        &after,
        UNDER_EYE,
        (UNDER_EYE.0, UNDER_EYE.1 + 20.0),
        2,
    );
    assert!(share < 0.5, "{share}");
    let (before, after) = touched(
        &retouch,
        Marks {
            circle: Some(FOREHEAD),
            ..Marks::default()
        },
    );
    let share = kept(
        &before,
        &after,
        FOREHEAD,
        (FOREHEAD.0, FOREHEAD.1 + 20.0),
        2,
    );
    assert!(share > 0.97, "{share}");
}

#[test]
fn smile_lines_lift_the_fold_and_nowhere_else() {
    let retouch = only(SkinKey::SmileLines, 1.0);
    let [a, b] = fold_ends();
    let middle = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    let (before, after) = touched(
        &retouch,
        Marks {
            fold: Some((0.0, 0.0)),
            ..Marks::default()
        },
    );
    let share = kept(&before, &after, middle, (middle.0 - 12.0, middle.1), 0);
    assert!(share < 0.5, "{share}");
    // The same band moved up onto the forehead stays.
    let shift = (FOREHEAD.0 - middle.0, FOREHEAD.1 - middle.1);
    let (before, after) = touched(
        &retouch,
        Marks {
            fold: Some(shift),
            ..Marks::default()
        },
    );
    let share = kept(
        &before,
        &after,
        FOREHEAD,
        (FOREHEAD.0 - 12.0, FOREHEAD.1),
        0,
    );
    assert!(share > 0.97, "{share}");
}

#[test]
fn a_fading_face_is_touched_up_less() {
    let mut half = only(SkinKey::Whiten, 1.0);
    half.faces[0].weight = 0.5;
    let (before, full) = touched(&only(SkinKey::Whiten, 1.0), Marks::default());
    let (_, halved) = touched(&half, Marks::default());
    let cheek = (250.0, 250.0);
    let lift = |bytes: &[u8]| mean_luma(bytes, cheek, 3) - mean_luma(&before, cheek, 3);
    assert!(lift(&halved) > 0.3 * lift(&full) && lift(&halved) < 0.7 * lift(&full));
}

#[test]
fn the_uniform_holds_the_sliders_size_and_faces() {
    let mut retouch = only(SkinKey::Smooth, 0.5);
    retouch.skin.set(SkinKey::DarkCircles, 0.25);
    let mut many = vec![face(); MAX_RETOUCH_FACES + 2];
    many[0].weight = 0.0;
    retouch.faces = many;
    let bytes = retouch.uniform((640, 360));
    assert_eq!(bytes.len(), RETOUCH_UNIFORM_BYTES);
    let float = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!(float(1), 0.5);
    assert_eq!(float(7), 0.25);
    assert_eq!((float(8), float(9), float(10)), (640.0, 360.0, 8.0));
    assert_eq!(float(12), face().x0);
    assert_eq!(float(12 + 12), MOUTH[1].0 / SIZE as f32);
    assert_eq!(float(12 + 14), 1.0);
}

#[test]
fn sliders_are_read_from_the_clip_and_keys_win() {
    let mut draft = Draft::empty("D");
    let mut segment = Segment::new("a", "m", TimeRange::new(1_000, 2_000));
    for (id, kind, value) in [
        ("s", "skin_smooth", 0.4),
        ("w", "skin_whiten", 2.0),
        ("t", "temperature", 0.5),
    ] {
        draft.materials.effects.push(MaterialEffect {
            kind: kind.to_owned(),
            value: Some(value),
            ..MaterialEffect::new(MaterialId::new(id))
        });
        segment.extra_material_refs.push(MaterialId::new(id));
    }
    let skin = segment_skin(&draft, &segment);
    assert_eq!(skin.get(SkinKey::Smooth), 0.4);
    assert_eq!(skin.get(SkinKey::Whiten), 1.0, "held to 1");
    assert_eq!(skin.get(SkinKey::Clear), 0.0);
    assert_eq!(keyed_skin(skin, &segment, &[], Micros(1_500)), skin);
    let key = SkinKey::Smooth.keyframe();
    cutlass_model::put_key(&mut segment, key, Micros(0), 0.0);
    cutlass_model::put_key(&mut segment, key, Micros(2_000), 1.0);
    let keyed = keyed_skin(skin, &segment, &[], Micros(2_000));
    assert_eq!(keyed.get(SkinKey::Smooth), 0.5);
    for key in SkinKey::ALL {
        assert_eq!(SkinKey::from_kind(key.kind()), Some(key));
        assert!(cutlass_model::SKIN_KEYS.contains(&key.keyframe()));
    }
    assert_eq!(SkinKey::from_kind("temperature"), None);
    let mut bad = Skin::default();
    bad.set(SkinKey::Even, f32::NAN);
    assert!(bad.is_identity());
}
