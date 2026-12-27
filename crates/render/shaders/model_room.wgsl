// The room a 3D model stands in, as the light that comes from each direction
// of it. Every pass draws one face of a cube map: the face is the triangle
// drawn, a third of the vertex index, and the level is the instance.
//
// `fs_room` draws the room itself, `fs_smaller` halves it, and `fs_shine` and
// `fs_glow` gather from it what a rough mirror and a matt surface facing each
// direction get.

struct Panel {
    // Its sides and its middle; w: how far it reaches, and how it fades.
    right: vec4<f32>,
    up: vec4<f32>,
    toward: vec4<f32>,
    // w: how round its corners are.
    light: vec4<f32>,
};

struct Room {
    // w of the sky: how many panels there are.
    sky: vec4<f32>,
    horizon: vec4<f32>,
    floor: vec4<f32>,
    panels: array<Panel, 7>,
};

@group(0) @binding(0) var<uniform> room: Room;
@group(0) @binding(1) var larger: texture_cube<f32>;
@group(0) @binding(2) var smooth_sampler: sampler;

const PI = 3.14159265;
// Turned by this from one sample to the next, points on a disc never line up.
const GOLDEN = 2.39996323;
// The last level of the mirrored room; it is as rough as surfaces get.
const LAST = 5.0;
// Texels along a face of the room as it is drawn first.
const FULL = 256.0;

struct Point {
    @builtin(position) position: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) face: u32,
    @location(2) @interpolate(flat) level: f32,
};

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) level: u32) -> Point {
    let corner = vertex % 3u;
    let x = f32((corner << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(corner & 2u) * 2.0 - 1.0;
    var out: Point;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // Down a face, as its texels run.
    out.at = vec2<f32>(x, -y);
    out.face = vertex / 3u;
    out.level = f32(level);
    return out;
}

// The direction a point of a face is in: how cube maps are laid out.
fn direction(face: u32, at: vec2<f32>) -> vec3<f32> {
    switch face {
        case 0u: { return normalize(vec3<f32>(1.0, -at.y, -at.x)); }
        case 1u: { return normalize(vec3<f32>(-1.0, -at.y, at.x)); }
        case 2u: { return normalize(vec3<f32>(at.x, 1.0, at.y)); }
        case 3u: { return normalize(vec3<f32>(at.x, -1.0, -at.y)); }
        case 4u: { return normalize(vec3<f32>(at.x, -at.y, 1.0)); }
        default: { return normalize(vec3<f32>(-at.x, -at.y, -1.0)); }
    }
}

// How much of `panel` is seen toward `d`, 0 to 1.
fn shown(panel: Panel, d: vec3<f32>) -> f32 {
    let ahead = dot(d, panel.toward.xyz);
    if ahead <= 0.0 {
        return 0.0;
    }
    // On the panel's own plane, one step ahead.
    let at = abs(vec2<f32>(dot(d, panel.right.xyz), dot(d, panel.up.xyz))) / ahead;
    let half = vec2<f32>(panel.right.w, panel.up.w);
    let least = min(half.x, half.y);
    let corner = least * panel.light.w;
    let past = at - half + corner;
    let outside = length(max(past, vec2<f32>(0.0))) + min(max(past.x, past.y), 0.0) - corner;
    // From the edge inward, never sharper than two texels.
    let soft = max(least * panel.toward.w, 4.0 / FULL);
    return smoothstep(0.0, 1.0, clamp(-outside / soft, 0.0, 1.0));
}

@fragment
fn fs_room(in: Point) -> @location(0) vec4<f32> {
    let d = direction(in.face, in.at);
    // The horizon is a band, not a line, so a mirror shows no hard edge.
    let away = 1.0 - exp(-6.0 * abs(d.y));
    var light = mix(room.horizon.rgb, select(room.floor.rgb, room.sky.rgb, d.y > 0.0), away);
    for (var index = 0u; index < u32(room.sky.w); index++) {
        let panel = room.panels[index];
        light += panel.light.rgb * shown(panel, d);
    }
    return vec4<f32>(light, 1.0);
}

// A texel of the next level lies where four of the larger one meet.
@fragment
fn fs_smaller(in: Point) -> @location(0) vec4<f32> {
    return textureSampleLevel(larger, smooth_sampler, direction(in.face, in.at), 0.0);
}

// Two directions square to `n` and to each other.
fn beside(n: vec3<f32>) -> mat2x3<f32> {
    let other = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7);
    let a = normalize(cross(other, n));
    return mat2x3<f32>(a, cross(n, a));
}

// The level of the room whose texels are about as large as what one of
// `count` samples stands for, when it is taken `density` thick.
fn level_of(density: f32, count: f32) -> f32 {
    let sample = 1.0 / max(count * density, 1e-6);
    let texel = 4.0 * PI / (6.0 * FULL * FULL);
    return max(0.5 * log2(sample / texel) + 0.5, 0.0);
}

// What a surface of this level's roughness, seen straight on, mirrors:
// micro-facets of the GGX kind turn the view to every side of it.
@fragment
fn fs_shine(in: Point) -> @location(0) vec4<f32> {
    let n = direction(in.face, in.at);
    if in.level < 0.5 {
        return textureSampleLevel(larger, smooth_sampler, n, 0.0);
    }
    // The level's share to the power 1.25 is the roughness, and that squared
    // the width of the facets' spread. The levels lie so that the shine of a
    // small lamp, read between two of them, is near what it should be.
    let spread = pow(in.level / LAST, 2.5);
    let square = spread * spread;
    let sides = beside(n);
    let count = 512u;
    var light = vec3<f32>(0.0);
    var weight = 0.0;
    for (var index = 0u; index < count; index++) {
        let part = (f32(index) + 0.5) / f32(count);
        let turn = f32(index) * GOLDEN;
        let up2 = (1.0 - part) / (1.0 + (square - 1.0) * part);
        let up = sqrt(up2);
        let out = sqrt(max(1.0 - up2, 0.0));
        let facet = sides * (out * vec2<f32>(cos(turn), sin(turn))) + n * up;
        let toward = 2.0 * up * facet - n;
        let falls = dot(n, toward);
        if falls > 0.0 {
            let bottom = up2 * (square - 1.0) + 1.0;
            let density = square / (PI * bottom * bottom) / 4.0;
            let level = level_of(density, f32(count));
            light += textureSampleLevel(larger, smooth_sampler, toward, level).rgb * falls;
            weight += falls;
        }
    }
    return vec4<f32>(light / max(weight, 1e-6), 1.0);
}

// What falls on a matt surface: the light of its half of the room, each
// direction by how squarely it falls. 1 all round is 1 here.
@fragment
fn fs_glow(in: Point) -> @location(0) vec4<f32> {
    let n = direction(in.face, in.at);
    let sides = beside(n);
    let count = 1024u;
    var light = vec3<f32>(0.0);
    for (var index = 0u; index < count; index++) {
        let part = (f32(index) + 0.5) / f32(count);
        let turn = f32(index) * GOLDEN;
        let falls = sqrt(1.0 - part);
        let toward = sides * (sqrt(part) * vec2<f32>(cos(turn), sin(turn))) + n * falls;
        let level = level_of(falls / PI, f32(count));
        light += textureSampleLevel(larger, smooth_sampler, toward, level).rgb;
    }
    return vec4<f32>(light / f32(count), 1.0);
}
