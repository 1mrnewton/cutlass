//! What the rooms and the materials do to a surface, on a real GPU.

use cutlass_eval::{ModelPanel, ModelRig, ModelRoom};
use cutlass_model::ModelLook;

use super::tests::{
    HEIGHT, Picture, WIDTH, close, coded, draw, front, layer, read, renderer, square, squares,
};
use super::*;
use cutlass_eval::{GpuLayer, GpuSource};
use cutlass_glb::testing::{Glb, png};
use serde_json::{Value, json};

use crate::Renderer;

/// `model` from the front as `light`, turned and raised, lights it.
pub(super) fn under(model: &Arc<Model>, light: &str, angle: f64, height: f64) -> GpuLayer {
    layer(model, |_, segment| {
        segment.model = Some(ModelLook {
            light: light.into(),
            light_angle: angle,
            light_height: height,
            ..ModelLook::default()
        });
    })
}

/// `model` in a room no preset has.
fn inside(model: &Arc<Model>, room: &'static ModelRoom) -> GpuLayer {
    let mut layer = layer(model, |_, _| {});
    if let GpuSource::Model(held) = &mut layer.source {
        let mut other = ModelFrame::clone(held);
        other.light = ModelRig::turned(room, 0.0, 0.0);
        *held = Arc::new(other);
    }
    layer
}

/// The same light from everywhere.
const EVEN: ModelRoom = ModelRoom {
    id: "even",
    sky: [0.7; 3],
    horizon: [0.7; 3],
    floor: [0.7; 3],
    shine: 1.0,
    key: ModelPanel {
        round: 0.0,
        up: 0.0,
        half: [10.0, 10.0],
        corners: 0.0,
        fade: 0.0,
        light: [0.0; 3],
    },
    fills: &[],
};

/// Nothing but one lamp behind the viewer.
const LAMP: ModelRoom = ModelRoom {
    id: "lamp",
    sky: [0.0; 3],
    horizon: [0.0; 3],
    floor: [0.0; 3],
    shine: 1.0,
    key: ModelPanel {
        round: 0.0,
        up: 0.0,
        half: [5.0, 5.0],
        corners: 1.0,
        fade: 0.2,
        light: [30.0; 3],
    },
    fills: &[],
};

pub(super) fn surface(color: [f64; 3], metal: f64, rough: f64) -> Value {
    json!({"pbrMetallicRoughness": {
        "baseColorFactor": [color[0], color[1], color[2], 1.0],
        "metallicFactor": metal, "roughnessFactor": rough,
    }})
}

/// A ball of radius 1.
fn ball(material: Value) -> Arc<Model> {
    const STEPS: u32 = 72;
    let mut glb = Glb::new();
    let mut points = Vec::new();
    for ring in 0..=STEPS {
        for side in 0..=STEPS {
            let round = (f64::from(side) / f64::from(STEPS) - 0.5) * std::f64::consts::TAU;
            let up = (f64::from(ring) / f64::from(STEPS) - 0.5) * std::f64::consts::PI;
            points.push(
                [round.sin() * up.cos(), up.sin(), round.cos() * up.cos()].map(|part| part as f32),
            );
        }
    }
    let mut corners = Vec::new();
    for ring in 0..STEPS {
        for side in 0..STEPS {
            let at = ring * (STEPS + 1) + side;
            let over = at + STEPS + 1;
            corners.extend([at, at + 1, over + 1, at, over + 1, over]);
        }
    }
    let (places, normals) = (glb.floats(&points), glb.floats(&points));
    let corners = glb.indices(&corners);
    let material = glb.push("materials", material);
    let mesh = glb.mesh(json!([{
        "attributes": {"POSITION": places, "NORMAL": normals},
        "indices": corners,
        "material": material,
    }]));
    glb.root(json!({"mesh": mesh}));
    read(&glb)
}

fn sum(pixel: [u8; 4]) -> i32 {
    pixel[..3].iter().map(|part| i32::from(*part)).sum()
}

/// The mean brightness of the pixels of `picture` that `wanted` picks.
fn mean(picture: &Picture, wanted: impl Fn(u32, u32) -> bool) -> f64 {
    let (mut total, mut count) = (0, 0);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let pixel = picture.at(x, y);
            if pixel[3] == 255 && wanted(x, y) {
                total += sum(pixel);
                count += 1;
            }
        }
    }
    assert!(count > 100, "only {count} pixels");
    f64::from(total) / f64::from(count) / 3.0
}

const LIGHTS: [&str; 4] = ["studio", "soft", "hard", "flat"];

#[test]
fn metal_shows_the_room_and_is_not_black() {
    let Some(renderer) = renderer() else { return };
    for light in LIGHTS {
        for rough in [0.0, 0.3, 1.0] {
            let model = ball(surface([0.9, 0.9, 0.9], 1.0, rough));
            let picture = draw(&renderer, vec![under(&model, light, 0.0, 0.0)]);
            let bright = mean(&picture, |_, _| true);
            assert!(bright > 45.0, "{light}, {rough}: {bright}");
        }
    }
}

/// In an even light a perfect white surface, matt or metal, of any
/// roughness, is as bright as the light: none is lost or made up.
#[test]
fn a_white_surface_in_an_even_light_sends_all_of_it_back() {
    let Some(renderer) = renderer() else { return };
    let wanted = coded(0.7);
    for metal in [0.0, 1.0] {
        for rough in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let model = ball(surface([1.0; 3], metal, rough));
            let picture = draw(&renderer, vec![inside(&model, &EVEN)]);
            // All over the ball, its edge included.
            for y in (15..HEIGHT - 15).step_by(5) {
                for x in (90..230).step_by(5) {
                    let pixel = picture.at(x, y);
                    if pixel[3] == 255 {
                        let label = format!("metal {metal}, rough {rough} at {x}, {y}");
                        close(&label, pixel, [wanted, wanted, wanted, 255], 2);
                    }
                }
            }
        }
    }
}

#[test]
fn roughness_widens_a_highlight_and_dims_its_middle() {
    let Some(renderer) = renderer() else { return };
    let spot = |rough: f64| {
        let model = ball(surface([0.02; 3], 0.0, rough));
        let picture = draw(&renderer, vec![inside(&model, &LAMP)]);
        let row: Vec<i32> = (0..WIDTH).map(|x| sum(picture.at(x, HEIGHT / 2))).collect();
        let peak = *row.iter().max().expect("a row");
        // Where it is over half as bright as at its brightest.
        (peak, row.iter().filter(|&&light| light * 2 > peak).count())
    };
    let spots = [0.1, 0.3, 0.5, 0.7].map(spot);
    for pair in spots.windows(2) {
        let [sharp, wide] = pair else { continue };
        assert!(sharp.0 > wide.0 && sharp.1 < wide.1, "{spots:?}");
    }
    // The lamp reaches 5 degrees, so it is mirrored over 5 degrees of the
    // ball, 6 pixels of its 72 across.
    assert!((4..=9).contains(&spots[0].1), "{spots:?}");
}

#[test]
fn metalness_and_roughness_come_from_their_channels() {
    let Some(renderer) = renderer() else { return };
    // Red and alpha say nothing here.
    let mapped = |green: u8, blue: u8| {
        let mut glb = Glb::new();
        let map = glb.texture(&png(1, 1, &[255, green, blue, 7]).expect("a png"));
        let mut material = surface([0.9, 0.3, 0.1], 1.0, 1.0);
        material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index": map});
        let material = glb.push("materials", material);
        let mesh = square(&mut glb, 0.0, material);
        glb.root(json!({"mesh": mesh}));
        front(&renderer, &read(&glb)).middle()
    };
    for (green, blue) in [(255, 255), (102, 0), (51, 255), (255, 0)] {
        let (rough, metal) = (f64::from(green) / 255.0, f64::from(blue) / 255.0);
        let factors = read(&squares(&[(0.0, surface([0.9, 0.3, 0.1], metal, rough))]));
        let wanted = front(&renderer, &factors).middle();
        close(&format!("{green}, {blue}"), mapped(green, blue), wanted, 1);
    }
}

/// A square whose normal map leans by `lean` (right and up on the picture),
/// its coordinates mirrored if asked.
fn leaning(lean: [f64; 2], mirrored: bool, change: impl FnOnce(&mut Glb)) -> Arc<Model> {
    let mut glb = Glb::new();
    let up = (1.0 - lean[0] * lean[0] - lean[1] * lean[1]).sqrt();
    let texel = [lean[0], lean[1], up].map(|part| ((part * 0.5 + 0.5) * 255.0).round() as u8);
    // What a file keeps in alpha is not a slope.
    let texels = [texel[0], texel[1], texel[2], 40].repeat(16);
    let map = glb.texture(&png(4, 4, &texels).expect("a png"));
    let mut material = surface([0.7; 3], 0.0, 1.0);
    material["normalTexture"] = json!({"index": map});
    material["doubleSided"] = json!(true);
    let material = glb.push("materials", material);
    let mesh = square(&mut glb, 0.0, material);
    if mirrored {
        let uvs = glb.floats(&[[1.0_f32, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]);
        glb.json["meshes"][mesh]["primitives"][0]["attributes"]["TEXCOORD_0"] = json!(uvs);
    }
    glb.root(json!({"mesh": mesh}));
    change(&mut glb);
    read(&glb)
}

/// A flat square of the same stuff that itself leans that way.
fn leant(renderer: &Renderer, lean: [f64; 2]) -> [u8; 4] {
    let up = (1.0 - lean[0] * lean[0] - lean[1] * lean[1]).sqrt();
    let mut material = surface([0.7; 3], 0.0, 1.0);
    material["doubleSided"] = json!(true);
    let mut glb = squares(&[(0.0, material)]);
    let normals = glb.floats(&[[lean[0] as f32, lean[1] as f32, up as f32]; 4]);
    glb.json["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(normals);
    front(renderer, &read(&glb)).middle()
}

#[test]
fn a_normal_map_tilts_the_light_the_right_way_also_mirrored() {
    let Some(renderer) = renderer() else { return };
    let show = |model: &Arc<Model>| front(&renderer, model).middle();
    for lean in [[0.6, 0.0], [-0.6, 0.0], [0.0, 0.6], [0.0, -0.6], [0.4, 0.5]] {
        let wanted = leant(&renderer, lean);
        close("as mapped", show(&leaning(lean, false, |_| {})), wanted, 2);
        // Coordinates that run the other way turn the map's right to left.
        let other = [-lean[0], lean[1]];
        close(
            "its uvs mirrored",
            show(&leaning(other, true, |_| {})),
            wanted,
            2,
        );
        // A mirrored node carries the surface, bumps and all, to its other
        // side.
        let node = leaning(other, false, |glb| {
            glb.json["nodes"][0]["scale"] = json!([-1.0, 1.0, 1.0]);
        });
        close("its node mirrored", show(&node), wanted, 2);
        // From behind, a hollow is a bump.
        let turned = layer(
            &leaning([-lean[0], lean[1]], false, |_| {}),
            |_, segment| {
                segment.clip.space.rotation_y = 180.0;
            },
        );
        let behind = draw(&renderer, vec![turned]).middle();
        close(
            "from behind",
            behind,
            leant(&renderer, [-lean[0], -lean[1]]),
            2,
        );
    }
    // The studio's light is up on the left.
    let left = sum(show(&leaning([-0.6, 0.0], false, |_| {})));
    let right = sum(show(&leaning([0.6, 0.0], false, |_| {})));
    let up = sum(show(&leaning([0.0, 0.6], false, |_| {})));
    let down = sum(show(&leaning([0.0, -0.6], false, |_| {})));
    assert!(
        left > right + 30 && up > down + 60,
        "{left} {right} {up} {down}"
    );
}

#[test]
fn a_normal_maps_strength_flattens_and_deepens_it() {
    let Some(renderer) = renderer() else { return };
    let scaled = |scale: f64| {
        let model = leaning([0.0, -0.6], false, |glb| {
            glb.json["materials"][0]["normalTexture"]["scale"] = json!(scale);
        });
        front(&renderer, &model).middle()
    };
    close("flat", scaled(0.0), leant(&renderer, [0.0, 0.0]), 2);
    let slope = 0.6 / 0.8 * 0.5;
    let half = slope / f64::hypot(slope, 1.0);
    close("half", scaled(0.5), leant(&renderer, [0.0, -half]), 2);
}

/// The mirrored direction of a steep slope can run into the flat surface the
/// map is painted on. It still shows the room, not a black ring.
#[test]
fn metal_is_not_black_where_its_normal_map_is_steep() {
    let Some(renderer) = renderer() else { return };
    for lean in [[0.85, 0.0], [-0.85, 0.0], [0.0, 0.85], [0.0, -0.85]] {
        let model = leaning(lean, false, |glb| {
            let material = &mut glb.json["materials"][0]["pbrMetallicRoughness"];
            material["metallicFactor"] = json!(1.0);
            material["roughnessFactor"] = json!(0.1);
        });
        let seen = front(&renderer, &model).middle();
        assert!(sum(seen) > 200, "{lean:?}: {seen:?}");
    }
}

/// Stretched, a slope gets gentler along the stretch, as a real one would.
#[test]
fn a_stretched_part_bends_light_as_its_true_surface_does() {
    let Some(renderer) = renderer() else { return };
    let model = leaning([0.0, -0.6], false, |glb| {
        glb.json["nodes"][0]["scale"] = json!([1.0, 2.0, 1.0]);
    });
    let slope = 0.6 / 0.8 / 2.0;
    let gentle = slope / f64::hypot(slope, 1.0);
    let wanted = leant(&renderer, [0.0, -gentle]);
    close("stretched", front(&renderer, &model).middle(), wanted, 2);
}

/// Bumps finer than a pixel make a mirror look rough, not smooth, and do
/// not sparkle.
#[test]
fn fine_bumps_seen_from_afar_spread_the_shine() {
    let Some(renderer) = renderer() else { return };
    let side = 512_u32;
    let bumpy = |lean: f64| {
        let up = (1.0 - lean * lean).sqrt();
        let texels: Vec<u8> = (0..side * side)
            .flat_map(|at| {
                let sign = if (at % side + at / side).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let [x, z] = [lean * sign, up].map(|v| ((v * 0.5 + 0.5) * 255.0).round() as u8);
                [x, 128, z, 255]
            })
            .collect();
        let mut glb = Glb::new();
        let map = glb.texture(&png(side, side, &texels).expect("a png"));
        let mut material = surface([1.0; 3], 1.0, 0.1);
        material["normalTexture"] = json!({"index": map});
        let material = glb.push("materials", material);
        let mesh = square(&mut glb, 0.0, material);
        glb.root(json!({"mesh": mesh}));
        draw(&renderer, vec![inside(&read(&glb), &LAMP)])
    };
    // Straight on, a mirror shows the lamp behind the viewer in full.
    let (smooth, bumps) = (bumpy(0.0), bumpy(0.35));
    assert!(sum(smooth.middle()) > 700, "{:?}", smooth.middle());
    // The mean of the slopes is as much shorter than one as `up` is, and the
    // spread's square grows by twice that.
    let spread = 0.1_f64.powi(4) + 2.0 * (1.0 - (1.0 - 0.35_f64 * 0.35).sqrt());
    let as_rough = read(&squares(&[(
        0.0,
        surface([1.0; 3], 1.0, spread.powf(0.25)),
    )]));
    let wanted = draw(&renderer, vec![inside(&as_rough, &LAMP)]).middle();
    assert!(sum(wanted) < 660, "{wanted:?}");
    close("as rough", bumps.middle(), wanted, 6);
    for (x, y) in [(158, 88), (159, 91), (161, 90), (162, 92)] {
        close("no sparks", bumps.at(x, y), bumps.middle(), 6);
    }
}

#[test]
fn a_hollow_is_darker_by_its_map_and_its_strength() {
    let Some(renderer) = renderer() else { return };
    let shaded = |red: u8, strength: f64| {
        let mut glb = Glb::new();
        let map = glb.texture(&png(1, 1, &[red, 0, 0, 255]).expect("a png"));
        let mut material = surface([0.5; 3], 0.0, 1.0);
        material["occlusionTexture"] = json!({"index": map, "strength": strength});
        let material = glb.push("materials", material);
        let mesh = square(&mut glb, 0.0, material);
        glb.root(json!({"mesh": mesh}));
        front(&renderer, &read(&glb)).middle()
    };
    let bare = front(
        &renderer,
        &read(&squares(&[(0.0, surface([0.5; 3], 0.0, 1.0))])),
    );
    close("open", shaded(255, 1.0), bare.middle(), 1);
    close("ignored", shaded(0, 0.0), bare.middle(), 1);
    assert_eq!(shaded(0, 1.0), [0, 0, 0, 255]);
    let (half, less) = (sum(shaded(128, 1.0)), sum(shaded(128, 0.5)));
    assert!(half < less && less < sum(bare.middle()), "{half} {less}");
}

#[test]
fn a_glow_is_added_and_too_much_of_it_turns_white() {
    let Some(renderer) = renderer() else { return };
    let glowing = |factor: [f64; 3], strength: f64, map: [u8; 4]| {
        let mut glb = Glb::new();
        let map = glb.texture(&png(1, 1, &map).expect("a png"));
        let mut material = surface([0.0; 3], 0.0, 1.0);
        material["emissiveFactor"] = json!(factor);
        material["emissiveTexture"] = json!({"index": map});
        material["extensions"] =
            json!({"KHR_materials_emissive_strength": {"emissiveStrength": strength}});
        let material = glb.push("materials", material);
        let mesh = square(&mut glb, 0.0, material);
        glb.root(json!({"mesh": mesh}));
        draw(&renderer, vec![under(&read(&glb), "flat", 0.0, 0.0)]).middle()
    };
    // The map is a colour, and below the knee it is kept as it is.
    close(
        "a glow",
        glowing([1.0; 3], 1.0, [200, 100, 50, 255]),
        [200, 100, 50, 255],
        1,
    );
    close(
        "half of it",
        glowing([0.5, 0.0, 0.0], 1.0, [200, 100, 50, 255]),
        [coded(0.578 / 2.0), 0, 0, 255],
        2,
    );
    let red = |strength| glowing([1.0, 0.0, 0.0], strength, [255; 4]);
    let (one, ten, much) = (red(1.0), red(10.0), red(1e30));
    assert!(one[0] > 240 && one[1] < 60, "{one:?}");
    assert!(ten[1] > one[1] + 80, "{ten:?}");
    assert_eq!(much, [255; 4]);
}

#[test]
fn an_unlit_surface_ignores_the_room() {
    let Some(renderer) = renderer() else { return };
    let mut material = surface([0.6, 0.3, 0.1], 0.5, 0.2);
    material["extensions"] = json!({"KHR_materials_unlit": {}});
    // A file may still say it glows; unlit is the base colour alone.
    material["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
    let model = ball(material);
    let first = draw(&renderer, vec![under(&model, "studio", 0.0, 0.0)]);
    let wanted = [coded(0.6), coded(0.3), coded(0.1), 255];
    close("unlit", first.middle(), wanted, 1);
    for light in LIGHTS {
        let other = draw(&renderer, vec![under(&model, light, 120.0, -40.0)]);
        assert_eq!(other.rgba, first.rgba, "{light}");
    }
}

#[test]
fn a_colour_stays_itself_in_the_flat_light() {
    let Some(renderer) = renderer() else { return };
    for color in [
        [0.5, 0.5, 0.5],
        [0.6, 0.1, 0.05],
        [0.05, 0.2, 0.5],
        [0.2, 0.45, 0.1],
    ] {
        let wanted = color.map(coded);
        let wanted = [wanted[0], wanted[1], wanted[2], 255];
        for (metal, rough) in [(0.0, 0.2), (0.0, 1.0), (1.0, 0.6)] {
            let model = read(&squares(&[(0.0, surface(color, metal, rough))]));
            let shown = draw(&renderer, vec![under(&model, "flat", 0.0, 0.0)]);
            close(&format!("{color:?}, {metal}"), shown.middle(), wanted, 8);
        }
    }
}

#[test]
fn the_dials_move_the_bright_side_to_where_they_say() {
    let Some(renderer) = renderer() else { return };
    let model = ball(surface([0.6; 3], 0.0, 0.8));
    let (middle, centre) = (WIDTH / 2, HEIGHT / 2);
    for light in ["studio", "hard"] {
        let sides = |angle: f64, height: f64| {
            let picture = draw(&renderer, vec![under(&model, light, angle, height)]);
            let across = mean(&picture, |x, _| x > middle) - mean(&picture, |x, _| x < middle);
            let up = mean(&picture, |_, y| y < centre) - mean(&picture, |_, y| y > centre);
            (across, up)
        };
        // At rest up on the left; 90 degrees round, on the right.
        let rest = sides(0.0, 0.0);
        assert!(rest.0 < -8.0 && rest.1 > 8.0, "{light}: {rest:?}");
        let right = sides(90.0, 0.0);
        assert!(right.0 > 8.0, "{light}: {right:?}");
        // Raised, higher; lowered to below, from below.
        let (high, low) = (sides(0.0, 40.0), sides(0.0, -85.0));
        assert!(
            high.1 > rest.1 && low.1 < rest.1 - 20.0,
            "{light}: {high:?} {low:?}"
        );
        // Behind, the front is dark.
        let front = |angle| {
            let picture = draw(&renderer, vec![under(&model, light, angle, 0.0)]);
            mean(&picture, |_, _| true)
        };
        assert!(front(180.0) < front(0.0) - 20.0, "{light}");
        assert!((front(180.0) - front(-180.0)).abs() < 0.5);
    }
}

#[test]
fn no_two_presets_look_alike() {
    let Some(renderer) = renderer() else { return };
    let model = ball(surface([0.6, 0.3, 0.2], 0.0, 0.3));
    let pictures = LIGHTS.map(|light| draw(&renderer, vec![under(&model, light, 0.0, 0.0)]));
    for (at, one) in pictures.iter().enumerate() {
        for (past, other) in pictures[at + 1..].iter().enumerate() {
            let apart: u64 = one
                .rgba
                .iter()
                .zip(&other.rgba)
                .map(|(a, b)| u64::from(a.abs_diff(*b)))
                .sum();
            let apart = apart as f64 / one.shown() as f64 / 3.0;
            assert!(apart > 6.0, "{at} and {}: {apart}", at + 1 + past);
        }
    }
}

/// The light belongs to the scene: it does not turn with the model.
#[test]
fn the_room_stands_still_while_the_model_turns() {
    let Some(renderer) = renderer() else { return };
    let chrome = surface([0.9; 3], 1.0, 0.6);
    let model = ball(chrome);
    let tipped = layer(&model, |_, segment| segment.clip.space.rotation_y = 50.0);
    let (rest, tipped) = (front(&renderer, &model), draw(&renderer, vec![tipped]));
    for (x, y) in [(160, 90), (150, 70), (145, 100), (165, 60), (150, 115)] {
        close("chrome", tipped.at(x, y), rest.at(x, y), 3);
    }
}

#[test]
fn a_room_is_drawn_once_and_the_dials_draw_none() {
    let Some(renderer) = renderer() else { return };
    let model = ball(surface([0.6; 3], 0.0, 0.5));
    let made = || {
        let Some(Ok(meshes)) = renderer.model.ready() else {
            panic!("no mesh pass");
        };
        meshes.rooms.made()
    };
    draw(&renderer, vec![under(&model, "studio", 0.0, 0.0)]);
    assert_eq!(made(), 1);
    for angle in [10.0, 20.0, -170.0] {
        draw(&renderer, vec![under(&model, "studio", angle, angle / 4.0)]);
    }
    assert_eq!(made(), 1);
    for _ in 0..2 {
        for light in LIGHTS {
            draw(&renderer, vec![under(&model, light, 0.0, 0.0)]);
        }
    }
    assert_eq!(made(), 4);
}

/// A picture used as a colour and as numbers is kept once for each.
#[test]
fn one_picture_can_be_a_colour_and_a_map() {
    let Some(renderer) = renderer() else { return };
    let mut glb = Glb::new();
    let texture = glb.texture(&png(1, 1, &[128, 128, 128, 255]).expect("a png"));
    let mut material = surface([1.0; 3], 0.0, 1.0);
    material["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index": texture});
    material["occlusionTexture"] = json!({"index": texture});
    let material = glb.push("materials", material);
    let mesh = square(&mut glb, 0.0, material);
    glb.root(json!({"mesh": mesh}));
    let picture = draw(&renderer, vec![inside(&read(&glb), &EVEN)]);
    // The colour is sRGB, the shade is a plain half. The shine, 4 parts in
    // a hundred of a rough surface's, is not all shaded.
    let shade = 128.0 / 255.0;
    let wanted = coded(0.7 * 0.2159 * shade);
    let [red, ..] = picture.middle();
    assert!((wanted..wanted + 14).contains(&red), "{red} and {wanted}");
}
