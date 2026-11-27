//! Body effects: blocks that read the subject of the clip their effect is
//! bound to, the person or thing its matte keeps.
//!
//! The subject is a picture the size of the canvas whose alpha is how much
//! of each pixel the matte keeps, placed as the clip is. A draw with no
//! subject binds a blank picture one pixel wide, and every block here then
//! leaves the picture as it is. The blocks find the subject's edge by
//! looking round each pixel in rings ([`BODY`]'s `subject_near`), so a soft
//! matte gives a soft distance and nothing is kept between frames.
//!
//! The clip's own frame is marked in the subject too, faintly: its alpha
//! there is at least [`cutlass_effects::SUBJECT_FRAME`]. Outside the frame
//! nothing is lit, so a person the frame's edge cuts through gets no line
//! along that edge.

/// The subject's binding and the body blocks, after the effect module's
/// own WGSL and the drawn blocks' helpers it uses.
pub(crate) const BODY: &str = r"
// The subject of the clip a body effect is bound to: its alpha is how much
// of each pixel the matte keeps. A blank picture one pixel wide is none.
@group(0) @binding(4) var subject_map: texture_2d<f32>;

fn has_subject() -> bool {
    return textureDimensions(subject_map).x > 1u;
}

// The alpha the clip's frame is marked with where the subject is not.
const SUBJECT_FRAME: f32 = 2.0 / 255.0;

fn subject_raw(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(subject_map, linear_sampler, uv, 0.0).a;
}

fn subject_at(uv: vec2<f32>) -> f32 {
    return clamp((subject_raw(uv) - SUBJECT_FRAME) / (1.0 - SUBJECT_FRAME), 0.0, 1.0);
}

// Whether `uv` is inside the clip's frame, where its subject can be lit.
fn in_frame(uv: vec2<f32>) -> bool {
    return subject_raw(uv) >= SUBJECT_FRAME * 0.5;
}

// One shorter side, in uv, along each axis.
fn short_uv() -> vec2<f32> {
    return vec2<f32>(min(fx.size.x, fx.size.y)) / fx.size;
}

const NEAR_RINGS: i32 = 16;
const NEAR_TURNS: i32 = 12;

// How near `uv` is to the subject, looking `reach` shorter sides round it:
// 1 on the subject, falling to 0 at `reach` out, as 1 - distance / reach.
// The matte's soft edge moves the answer between rings, so the distance
// is finer than the rings are apart.
fn subject_near(uv: vec2<f32>, reach: f32) -> f32 {
    let here = subject_at(uv);
    if (here >= 0.5) {
        return 1.0;
    }
    if (reach <= 0.0) {
        return 0.0;
    }
    let axis = short_uv();
    let step = reach / f32(NEAR_RINGS);
    // Each pixel starts its turns somewhere else, so the rings leave no
    // pattern, only a fine grain.
    let spin = hash12(uv * fx.size) * TAU;
    var best = 0.0;
    for (var ring = 1; ring <= NEAR_RINGS; ring = ring + 1) {
        let r = step * f32(ring);
        // Nothing farther out can be nearer than what was found.
        if (best >= 1.0 - (r - step) / reach) {
            break;
        }
        for (var k = 0; k < NEAR_TURNS; k = k + 1) {
            let a = spin + (f32(k) + 0.5 * f32(ring & 1)) * TAU / f32(NEAR_TURNS);
            let s = subject_at(uv + vec2<f32>(cos(a), sin(a)) * r * axis);
            if (s > 0.02) {
                best = max(best, clamp(1.0 - (r - (s - 0.5) * step) / reach, 0.0, 1.0));
            }
        }
    }
    return best;
}

// Light laid over the picture that shows where the picture is clear too:
// a screen where the picture is, light of its own where it is not.
fn glowed(c: vec4<f32>, light: vec3<f32>) -> vec4<f32> {
    let l = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    let la = max(l.r, max(l.g, l.b));
    return vec4<f32>(c.rgb + l - c.rgb * l, c.a + la - c.a * la);
}

// How much of the subject is at `uv` for a blend that lays its picture by
// it: with no subject, the kept picture shows everywhere.
fn subject_share(uv: vec2<f32>, outside: bool) -> f32 {
    if (!has_subject()) {
        return select(1.0, 0.0, outside);
    }
    return subject_at(uv);
}

// amount, width, glow, time | pulse, crackle, red, green | blue, gap
fn subject_outline(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let here = subject_at(uv);
    let width = fx.a.y;
    let glow = fx.a.z;
    let t = fx.a.w;
    let pulse = fx.b.x;
    let crackle = fx.b.y;
    let tint = vec3<f32>(fx.b.z, fx.b.w, fx.c.x);
    let gap = fx.c.y;
    let one = 1.0 / min(fx.size.x, fx.size.y);
    // Electricity: where the edge is looked for jumps about a dozen times
    // a second, so the line crackles.
    var at = uv;
    if (crackle > 0.0) {
        let p = from_middle(uv);
        let jump = floor(t * 14.0);
        let wobble = vec2<f32>(
            vnoise3(vec3<f32>(p * 38.0, jump)) - 0.5,
            vnoise3(vec3<f32>(p * 38.0 + 7.0, jump)) - 0.5,
        );
        at = uv + wobble * crackle * (width * 3.0 + 0.006) * short_uv();
    }
    let half_width = max(width * 0.5, one);
    let glow_reach = (width + gap) * (1.0 + 4.0 * glow) + 4.0 * one;
    let reach = gap + 2.0 * half_width + glow_reach;
    let d = (1.0 - subject_near(at, reach)) * reach;
    let from_line = abs(d - gap - half_width);
    let line = 1.0 - smoothstep(half_width - one, half_width + one, from_line);
    // The glow falls off from the line's outer side and is gone at the
    // farthest the edge was looked for.
    let fall = max(glow_reach * 0.3, one);
    let gone = exp(-glow_reach / fall);
    let halo = max(exp(-max(d - gap - 2.0 * half_width, 0.0) / fall) - gone, 0.0) / (1.0 - gone)
        * glow * 0.6 * step(gap + half_width, d);
    let breathe = 1.0 - pulse * 0.8 * (0.5 + 0.5 * sin(t * TAU * 1.2));
    // The line's middle runs white hot.
    let core = mix(tint, vec3<f32>(1.0), line * 0.55);
    let light = core * (line + halo) * breathe * fx.a.x * (1.0 - here);
    return glowed(c, light);
}

// amount, size, time, breathe | red, green, blue, rainbow
fn subject_aura(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let here = subject_at(uv);
    let size = max(fx.a.y, 0.001);
    let t = fx.a.z;
    let swell = 1.0 - fx.a.w * 0.45 * (0.5 + 0.5 * sin(t * TAU * 0.5));
    let near = subject_near(uv, size);
    let reach = clamp(1.0 - (1.0 - near) / swell, 0.0, 1.0);
    let p = from_middle(uv);
    var tint = vec3<f32>(fx.b.x, fx.b.y, fx.b.z);
    if (fx.b.w > 0.0) {
        let round = atan2(p.y, p.x) / TAU + t * 0.12;
        tint = mix(tint, rainbow(fract(round)), fx.b.w);
    }
    // Wisps, so it is not a flat halo.
    let wisp = 0.7 + 0.6 * fbm3(vec3<f32>(p * 5.0, t * 0.35), 3);
    let light = tint * reach * reach * wisp * fx.a.x * (1.0 - here);
    return glowed(c, light);
}

// amount, height, time, seed | wild, cool
fn subject_flames(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let here = subject_at(uv);
    let height = max(fx.a.y, 0.001);
    let t = fx.a.z;
    let seed = fx.a.w;
    let wild = fx.b.x;
    let p = from_middle(uv);
    let axis = short_uv();
    let rise = t * 0.9;
    // A pixel burns when the subject is close below it: look down along a
    // path the hot air bends, nearer meaning hotter.
    var heat = 0.0;
    for (var i = 1; i <= 12; i = i + 1) {
        let k = f32(i) / 12.0;
        let down = k * height;
        let bend = (fbm3(vec3<f32>(p.x * 7.0 + seed, (p.y + down) * 3.0 + rise * 2.0, t * 0.6), 3) - 0.5)
            * 0.12 * wild * k;
        let s = subject_at(uv + vec2<f32>(bend, down) * axis);
        heat = max(heat, s * (1.0 - k));
    }
    // Tongues: rising noise cuts the heat into licks that flicker.
    let tongues = fbm3(vec3<f32>(p.x * 9.0 + seed, p.y * 4.0 + rise * 3.0, t * 0.8), 4);
    let flame = smoothstep(0.12, 0.85, heat * (0.35 + 1.15 * tongues));
    var colour = mix(vec3<f32>(0.55, 0.04, 0.0), vec3<f32>(1.0, 0.42, 0.04), smoothstep(0.15, 0.55, flame));
    colour = mix(colour, vec3<f32>(1.0, 0.92, 0.62), smoothstep(0.6, 1.0, flame));
    var blue = mix(vec3<f32>(0.04, 0.08, 0.55), vec3<f32>(0.2, 0.5, 1.0), smoothstep(0.15, 0.55, flame));
    blue = mix(blue, vec3<f32>(0.82, 0.95, 1.0), smoothstep(0.6, 1.0, flame));
    colour = mix(colour, blue, fx.b.y);
    // The flames lick a little over the subject's own edge.
    let light = colour * flame * fx.a.x * mix(1.0, 0.3, here);
    return glowed(c, light);
}

// amount, time, seed, count | rise, spread, red, green | blue
fn subject_sparks(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let here = subject_at(uv);
    let t = fx.a.y;
    let seed = fx.a.z;
    let count = fx.a.w;
    let rise = fx.b.x;
    let spread = max(fx.b.y, 0.001);
    // Sparks show near the subject, a little more above it than below,
    // as they float up off it.
    let near = subject_near(uv + vec2<f32>(0.0, spread * 0.5) * short_uv(), spread);
    if (near <= 0.0) {
        return c;
    }
    let p = from_middle(uv);
    var e = specks_layer(p + vec2<f32>(0.0, rise) * t, 26.0, seed, t, 0.28 * count, 0.07, 0.5, vec2<f32>(1.0, 0.55), 1.4, 6.0);
    e = e + specks_layer(p + vec2<f32>(0.01, rise * 1.6) * t, 14.0, seed + 5.0, t, 0.22 * count, 0.08, 0.6, vec2<f32>(1.0, 0.5), 1.2, 5.0) * 0.8;
    let tint = vec3<f32>(fx.b.z, fx.b.w, fx.c.x);
    let light = (vec3<f32>(1.0) - exp(-e * fx.a.x * 3.0 * tint)) * near * (1.0 - here * 0.7);
    return glowed(c, light);
}

// amount, distance, time, speed | red, green, blue, red2 | green2, blue2
fn subject_echo(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let here = subject_at(uv);
    let distance = fx.a.y;
    let t = fx.a.z;
    let turn = t * TAU * fx.a.w;
    let off = vec2<f32>(distance * (0.6 + 0.4 * sin(turn)), distance * 0.25 * cos(turn * 0.7)) * short_uv();
    let first = subject_at(uv + off);
    let second = subject_at(uv - off);
    let light = (vec3<f32>(fx.b.x, fx.b.y, fx.b.z) * first + vec3<f32>(fx.b.w, fx.c.x, fx.c.y) * second)
        * fx.a.x * (1.0 - here);
    return glowed(c, light);
}
";

#[cfg(test)]
mod tests {
    use cutlass_effects::{Block, MAX_VALUES, Step};
    use cutlass_gpu::Placement;

    use crate::{Layer, Renderer, Rgba};

    const SIDE: u32 = 64;
    const GREY: u8 = 40;

    fn renderer() -> Option<Renderer> {
        let renderer = Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    fn step(block: Block, set: &[(usize, f32)]) -> Step {
        let mut values = [0.0; MAX_VALUES];
        for (slot, param) in values.iter_mut().zip(block.params()) {
            *slot = param.default;
        }
        for (index, value) in set {
            values[*index] = *value;
        }
        Step::new(block, values)
    }

    /// A `SIDE` square of one opaque grey, or clear.
    fn flat(alpha: u8) -> Vec<u8> {
        let level = if alpha == 0 { 0 } else { GREY };
        [level, level, level, alpha].repeat((SIDE * SIDE) as usize)
    }

    /// A white disc of `radius` pixels in the middle, clear round it.
    fn disc(radius: f32) -> Vec<u8> {
        let mut bytes = vec![0_u8; (SIDE * SIDE * 4) as usize];
        let middle = SIDE as f32 / 2.0;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let d =
                    ((x as f32 + 0.5 - middle).powi(2) + (y as f32 + 0.5 - middle).powi(2)).sqrt();
                let a = (radius - d + 0.5).clamp(0.0, 1.0);
                let at = ((y * SIDE + x) * 4) as usize;
                let v = (a * 255.0).round() as u8;
                bytes[at..at + 4].copy_from_slice(&[v, v, v, v]);
            }
        }
        bytes
    }

    fn picture(bytes: &[u8]) -> Layer<'_> {
        Layer::Rgba(
            Rgba {
                width: SIDE,
                height: SIDE,
                bytes,
            },
            Placement::canvas(SIDE, SIDE),
        )
    }

    /// The whole canvas marked faintly as the clip's frame.
    fn frame() -> Layer<'static> {
        static OPAQUE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        let bytes = OPAQUE.get_or_init(|| [0, 0, 0, 255].repeat((SIDE * SIDE) as usize));
        Layer::Rgba(
            Rgba {
                width: SIDE,
                height: SIDE,
                bytes,
            },
            Placement {
                opacity: f64::from(cutlass_effects::SUBJECT_FRAME),
                ..Placement::canvas(SIDE, SIDE)
            },
        )
    }

    /// `under` with `steps` run over it, reading `subject` when there is
    /// one.
    fn draw(renderer: &Renderer, under: &[u8], subject: Option<&[u8]>, steps: &[Step]) -> Vec<u8> {
        let canvas = renderer.canvas(SIDE, SIDE).expect("canvas");
        let effect = match subject {
            Some(subject) => Layer::BodyEffect {
                steps,
                subject: vec![frame(), picture(subject)],
                mask: None,
            },
            None => Layer::Effect(steps, None),
        };
        renderer
            .draw(&canvas, &[picture(under), effect])
            .expect("draw");
        renderer.read(&canvas).expect("read")
    }

    fn at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
        let i = ((y * SIDE + x) * 4) as usize;
        [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
    }

    fn body_steps() -> Vec<Step> {
        vec![
            step(Block::SubjectOutline, &[]),
            step(Block::SubjectAura, &[]),
            step(Block::SubjectFlames, &[]),
            step(Block::SubjectSparks, &[(3, 2.0)]),
            step(Block::SubjectEcho, &[]),
        ]
    }

    #[test]
    fn body_blocks_with_no_subject_leave_the_picture_alone() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        for one in body_steps() {
            let got = draw(&renderer, &grey, None, &[one]);
            assert!(
                got.iter().zip(&grey).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{:?} drew without a subject",
                one.block
            );
            // A subject that keeps nothing is no subject either.
            let got = draw(&renderer, &grey, Some(&flat(0)), &[one]);
            assert!(
                got.iter().zip(&grey).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{:?} drew round an empty subject",
                one.block
            );
        }
    }

    #[test]
    fn an_outline_lights_a_ring_just_outside_the_subject() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let subject = disc(16.0);
        // A 3 pixel line, no glow, no gap.
        let outline = step(Block::SubjectOutline, &[(1, 3.0 / 64.0), (2, 0.0)]);
        let got = draw(&renderer, &grey, Some(&subject), &[outline]);
        let middle = SIDE / 2;
        // Inside the subject and far from it, the picture as it was.
        assert!(at(&got, middle, middle)[0].abs_diff(GREY) <= 1);
        assert!(at(&got, 2, 2)[0].abs_diff(GREY) <= 1);
        // Just outside the edge, on all four sides, the line's light.
        for (x, y) in [
            (middle + 17, middle),
            (middle - 18, middle),
            (middle, middle + 17),
            (middle, middle - 18),
        ] {
            let lit = at(&got, x, y);
            assert!(lit[1] > 150 && lit[2] > 150, "({x},{y}) {lit:?}");
        }
    }

    #[test]
    fn an_outline_shows_on_a_clear_picture() {
        let Some(renderer) = renderer() else { return };
        let clear = flat(0);
        let outline = step(Block::SubjectOutline, &[(1, 3.0 / 64.0), (2, 0.0)]);
        let got = draw(&renderer, &clear, Some(&disc(16.0)), &[outline]);
        let lit = at(&got, SIDE / 2 + 17, SIDE / 2);
        assert!(lit[3] > 150, "the line brings its own alpha: {lit:?}");
        assert_eq!(at(&got, 2, 2)[3], 0);
    }

    #[test]
    fn an_aura_fades_out_from_the_subject() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let aura = step(Block::SubjectAura, &[(1, 0.25), (3, 0.0)]);
        let got = draw(&renderer, &grey, Some(&disc(12.0)), &[aura]);
        let middle = SIDE / 2;
        let near = at(&got, middle + 14, middle)[0];
        let farther = at(&got, middle + 22, middle)[0];
        assert!(near > farther && farther >= GREY, "{near} {farther}");
        assert!(near > GREY + 30, "{near}");
        assert!(at(&got, middle, middle)[0].abs_diff(GREY) <= 1);
    }

    #[test]
    fn flames_rise_off_the_top_of_the_subject_not_below_it() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let flames = step(Block::SubjectFlames, &[(1, 0.3), (2, 1.5)]);
        let got = draw(&renderer, &grey, Some(&disc(12.0)), &[flames]);
        let middle = SIDE / 2;
        let above: u32 = (middle - 18..middle - 12)
            .map(|y| u32::from(at(&got, middle, y)[0]))
            .sum();
        let below: u32 = (middle + 13..middle + 19)
            .map(|y| u32::from(at(&got, middle, y)[0]))
            .sum();
        assert!(above > below + 60, "above {above}, below {below}");
        assert!(
            below <= u32::from(GREY) * 6 + 6,
            "nothing burns under it: {below}"
        );
    }

    #[test]
    fn a_blend_by_the_subject_keeps_the_original_only_on_it() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let invert = step(Block::Invert, &[]);
        let mut on_subject = step(Block::Blend, &[(0, 5.0), (1, 1.0)]);
        on_subject.with = Some(0);
        let got = draw(&renderer, &grey, Some(&disc(16.0)), &[invert, on_subject]);
        let middle = SIDE / 2;
        assert!(
            at(&got, middle, middle)[0].abs_diff(GREY) <= 2,
            "the subject as it was"
        );
        assert!(at(&got, 2, 2)[0] > 200, "the rest inverted");
        let mut off_subject = on_subject;
        off_subject.values[0] = 6.0;
        let got = draw(&renderer, &grey, Some(&disc(16.0)), &[invert, off_subject]);
        assert!(at(&got, middle, middle)[0] > 200, "the subject inverted");
        assert!(at(&got, 2, 2)[0].abs_diff(GREY) <= 2, "the rest as it was");
        // With no subject the kept picture shows everywhere.
        let got = draw(&renderer, &grey, None, &[invert, on_subject]);
        assert!(at(&got, 2, 2)[0].abs_diff(GREY) <= 2);
        assert!(at(&got, middle, middle)[0].abs_diff(GREY) <= 2);
    }

    #[test]
    fn nothing_is_lit_outside_the_clips_frame() {
        let Some(renderer) = renderer() else { return };
        assert_eq!(cutlass_effects::SUBJECT_FRAME, 2.0 / 255.0);
        assert!(super::BODY.contains("const SUBJECT_FRAME: f32 = 2.0 / 255.0;"));
        // The clip's frame is the middle half across; the subject fills
        // its lower part, cut by the frame's sides and the canvas bottom.
        let inside = |x: u32| (16..48).contains(&x);
        let mut subject = vec![0_u8; (SIDE * SIDE * 4) as usize];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let a = if !inside(x) {
                    0
                } else if y >= 32 {
                    255
                } else {
                    2
                };
                let at = ((y * SIDE + x) * 4) as usize;
                subject[at..at + 4].copy_from_slice(&[0, 0, 0, a]);
            }
        }
        let grey = flat(255);
        let canvas = renderer.canvas(SIDE, SIDE).expect("canvas");
        let steps = [step(Block::SubjectOutline, &[(1, 0.05)])];
        renderer
            .draw(
                &canvas,
                &[
                    picture(&grey),
                    Layer::BodyEffect {
                        steps: &steps,
                        subject: vec![picture(&subject)],
                        mask: None,
                    },
                ],
            )
            .expect("draw");
        let got = renderer.read(&canvas).expect("read");
        // Above the subject, inside the frame, the line shows.
        assert!(at(&got, 32, 29)[2] > GREY + 60, "{:?}", at(&got, 32, 29));
        // Beside it, past the frame's edge, nothing is lit.
        for x in [12, 14, 49, 51] {
            assert_eq!(at(&got, x, 48), at(&grey, x, 48), "x {x}");
        }
    }

    #[test]
    fn steps_that_read_a_subject_say_so() {
        assert!(cutlass_effects::steps_read_subject(&body_steps()[..1]));
        let mut blend = step(Block::Blend, &[(0, 5.0)]);
        assert!(cutlass_effects::steps_read_subject(&[blend]));
        blend.values[0] = 4.0;
        assert!(!cutlass_effects::steps_read_subject(&[
            blend,
            step(Block::Invert, &[])
        ]));
    }
}
