// A glass shape over the picture under it. Inside the shape the picture
// (frosted first when the shape is) is read where light passing down
// through a pane of curved glass would have come from: flat in the
// middle, so read in place there, and rounding down to the outline, where
// the slope bends each ray inward by Snell's law. Red, green and blue
// bend by slightly different amounts, so colours part at the rim. A light
// from one side catches the rim, most where the edge faces it and a
// little on the far side, and the curve brightens toward the outline.
// Outside the shape the picture is left as it was.

@group(0) @binding(0) var before: texture_2d<f32>;
@group(0) @binding(1) var after: texture_2d<f32>;
@group(0) @binding(2) var field: texture_2d<f32>;
@group(0) @binding(3) var<uniform> glass: Glass;

struct Glass {
    // Canvas pixel to the shape's box (-1 to 1, y up): rows a b c / d e f
    // / g h i, each in xyz.
    to_box0: vec4<f32>,
    to_box1: vec4<f32>,
    to_box2: vec4<f32>,
    // The shape's box back to a canvas pixel, the same way.
    to_canvas0: vec4<f32>,
    to_canvas1: vec4<f32>,
    to_canvas2: vec4<f32>,
    // Field width, height, reach, and half the shape's shorter side.
    field_size: vec4<f32>,
    // Half the shape's width and height, its edge share, and its bend.
    shape: vec4<f32>,
    // Shine, split, and the direction toward the light on the canvas
    // (y down).
    look: vec4<f32>,
}

struct Out {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Out {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    var out: Out;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

// The index of glass, and how much red and blue differ from it at most.
const INDEX: f32 = 1.45;
const SPREAD: f32 = 0.06;
// How deep the pane is at full bend, in edges: a deeper pane moves what
// is behind its rim further.
const DEPTH: f32 = 2.5;
// The steepest the curve is taken to be, so the outline itself bends a
// ray a finite way.
const STEEPEST: f32 = 1.45;

// Through rows r0 r1 r2, `point` as (x, y) and whether it is in front of
// the camera.
fn through(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, point: vec2<f32>) -> vec3<f32> {
    let p = vec3<f32>(point, 1.0);
    let w = dot(r2.xyz, p);
    if (!(w > 0.0)) {
        return vec3<f32>(0.0);
    }
    return vec3<f32>(dot(r0.xyz, p) / w, dot(r1.xyz, p) / w, 1.0);
}

fn field_at(x: i32, y: i32) -> vec4<f32> {
    return textureLoad(field, vec2<i32>(x, y), 0);
}

// The field between its four nearest pixels at box point `box`; nothing
// off the picture.
fn field_between(box: vec2<f32>) -> vec4<f32> {
    let reach = glass.field_size.z;
    let x = box.x / reach;
    let y = box.y / reach;
    if (x < -1.0 || x > 1.0 || y < -1.0 || y > 1.0) {
        return vec4<f32>(0.0, 0.5, 0.5, 0.0);
    }
    let w = glass.field_size.x;
    let h = glass.field_size.y;
    let px = clamp((x + 1.0) * 0.5 * w - 0.5, 0.0, w - 1.0);
    let py = clamp((1.0 - y) * 0.5 * h - 0.5, 0.0, h - 1.0);
    let x0 = i32(px);
    let y0 = i32(py);
    let x1 = min(x0 + 1, i32(w) - 1);
    let y1 = min(y0 + 1, i32(h) - 1);
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(field_at(x0, y0), field_at(x1, y0), fx);
    let bottom = mix(field_at(x0, y1), field_at(x1, y1), fx);
    return mix(top, bottom, fy);
}

fn after_at(x: i32, y: i32) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(after));
    return textureLoad(after, clamp(vec2<i32>(x, y), vec2<i32>(0), size - 1), 0);
}

// The frosted picture between its four nearest pixels at canvas point
// `at`, held at its edges.
fn after_between(at: vec2<f32>) -> vec4<f32> {
    let p = at - 0.5;
    let base = floor(p);
    let f = p - base;
    let x0 = i32(base.x);
    let y0 = i32(base.y);
    let top = mix(after_at(x0, y0), after_at(x0 + 1, y0), f.x);
    let bottom = mix(after_at(x0, y0 + 1), after_at(x0 + 1, y0 + 1), f.x);
    return mix(top, bottom, f.y);
}

// How far, in the shape's own pixels, a ray through a surface that slopes
// at `incidence` radians is moved under glass `depth` deep with index `n`.
fn shifted(incidence: f32, n: f32, depth: f32) -> f32 {
    let refracted = asin(clamp(sin(incidence) / n, -1.0, 1.0));
    return depth * tan(incidence - refracted);
}

// The frosted picture read `shift` shape pixels inward from box point
// `box`, then back on the canvas.
fn read_shifted(box: vec2<f32>, inward: vec2<f32>, shift: f32, fallback: vec2<f32>) -> vec4<f32> {
    let moved = box + inward * shift / glass.shape.xy;
    let at = through(glass.to_canvas0, glass.to_canvas1, glass.to_canvas2, moved);
    if (at.z < 0.5) {
        return after_between(fallback);
    }
    return after_between(at.xy);
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let pixel = in.position.xy;
    let was = textureLoad(before, vec2<i32>(pixel), 0);
    let box = through(glass.to_box0, glass.to_box1, glass.to_box2, pixel);
    if (box.z < 0.5) {
        return was;
    }
    let sample = field_between(box.xy);
    let cover = sample.a;
    if (cover <= 0.0) {
        return was;
    }
    let most = glass.field_size.w;
    let distance = sample.r * most;
    var inward = sample.gb * 2.0 - 1.0;
    let length_in = length(inward);
    inward = select(vec2<f32>(0.0), inward / max(length_in, 1e-4), length_in > 0.05);

    // Where on the curve this point is: 0 at the outline, 1 where the
    // pane goes flat, and the curve's slope there. The curve is a
    // squircle, (1 - (1 - t)^4)^(1/4), which meets the flat middle
    // smoothly.
    let bevel = max(glass.shape.z * most, 0.5);
    let t = clamp(distance / bevel, 0.0, 1.0);
    let u = 1.0 - t;
    let slope = u * u * u / pow(max(1.0 - u * u * u * u, 1e-6), 0.75);
    let incidence = min(atan(slope), STEEPEST);

    // Bent: each channel read where its ray came from.
    let bend = glass.shape.w;
    let split = glass.look.y;
    let depth = bevel * bend * DEPTH;
    let red = shifted(incidence, INDEX - SPREAD * split, depth);
    let green = shifted(incidence, INDEX, depth);
    let blue = shifted(incidence, INDEX + SPREAD * split, depth);
    let r = read_shifted(box.xy, inward, red, pixel);
    let g = read_shifted(box.xy, inward, green, pixel);
    let b = read_shifted(box.xy, inward, blue, pixel);
    var colour = vec4<f32>(r.r, g.g, b.b, g.a);

    // A little richer through the glass, as the lens gathers colour.
    let shine = glass.look.x;
    let lift = 1.0 + 0.15 * max(bend, shine);
    let grey = dot(colour.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    colour = vec4<f32>(clamp(mix(vec3<f32>(grey), colour.rgb, lift), vec3<f32>(0.0), vec3<f32>(colour.a)), colour.a);

    // Light on the rim. Which way the outline faces on the canvas: the
    // box's outward direction taken through to canvas pixels.
    let here = through(glass.to_canvas0, glass.to_canvas1, glass.to_canvas2, box.xy);
    let out_box = box.xy - inward * (1.0 / glass.shape.xy);
    let there = through(glass.to_canvas0, glass.to_canvas1, glass.to_canvas2, out_box);
    var facing = 0.0;
    if (here.z > 0.5 && there.z > 0.5 && length_in > 0.05) {
        let outward = there.xy - here.xy;
        let along = length(outward);
        if (along > 1e-5) {
            facing = dot(outward / along, glass.look.zw);
        }
    }
    let toward = max(facing, 0.0);
    let away = max(-facing, 0.0);
    let lit = max(pow(toward, 1.5), 0.6 * pow(away, 1.5));
    let rim_width = clamp(0.06 * bevel, 1.5, 5.0);
    let rim = 1.0 - smoothstep(0.0, rim_width, distance);
    let glow = u * u * u;
    let light = clamp(shine * (rim * (0.35 + 0.65 * lit) + glow * 0.3 * (0.4 + 0.6 * lit)), 0.0, 1.0);
    // A faint dark line just inside the rim, so the edge reads on a light
    // picture too.
    let inner = smoothstep(rim_width, rim_width * 1.8, distance) * (1.0 - smoothstep(rim_width * 1.8, rim_width * 3.0, distance));
    let darker = 1.0 - 0.12 * shine * inner;
    let alpha = colour.a + light * (1.0 - colour.a);
    let lit_rgb = colour.rgb * darker + light * (vec3<f32>(alpha) - colour.rgb * darker);
    let glassy = vec4<f32>(lit_rgb, alpha);
    return mix(was, glassy, clamp(cover, 0.0, 1.0));
}
