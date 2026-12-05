// A clip's move blur: each pixel the even mean of taps spaced evenly in
// time along the path its point takes while the shutter is open, as the
// CPU path draws it. Map k takes a canvas point to the one that shows,
// now, what it shows k of the eight steps through the shutter; between
// steps the path is straight. A tap reads the clip bilinearly between
// pixel centres, in whole byte values, nothing past the canvas's edge;
// there are enough taps that neighbours on the longest step are under a
// pixel apart, at most the most given. A pixel that hardly moves is
// copied. The mean is rounded to the nearest byte, halves up.

const STEPS: u32 = 8u;

struct Smear {
    // Each step's map, three rows (the fourth entry unused).
    maps: array<vec4<f32>, 27>,
    // Width, height, the most taps.
    params: vec4<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> smear: Smear;

fn finite(value: f32) -> bool {
    return abs(value) < 3.0e38;
}

// Where canvas point `at` is at step k: itself where the map would put it
// behind the camera.
fn point(k: u32, at: vec2<f32>) -> vec2<f32> {
    let a = smear.maps[k * 3u];
    let b = smear.maps[k * 3u + 1u];
    let c = smear.maps[k * 3u + 2u];
    let w = c.x * at.x + c.y * at.y + c.z;
    if (!(finite(w) && w > 1.0e-6)) {
        return at;
    }
    let u = (a.x * at.x + a.y * at.y + a.z) / w;
    let v = (b.x * at.x + b.y * at.y + b.z) / w;
    if (finite(u) && finite(v)) {
        return vec2<f32>(u, v);
    }
    return at;
}

fn texel(x: i32, y: i32) -> vec4<f32> {
    let width = i32(smear.params.x);
    let height = i32(smear.params.y);
    if (x < 0 || y < 0 || x >= width || y >= height) {
        return vec4<f32>(0.0);
    }
    return round(textureLoad(source, vec2<i32>(x, y), 0) * 255.0);
}

fn bilinear(at: vec2<f32>) -> vec4<f32> {
    let f = at - vec2<f32>(0.5);
    let corner = floor(f);
    let t = f - corner;
    let x0 = i32(corner.x);
    let y0 = i32(corner.y);
    let a = texel(x0, y0);
    let b = texel(x0 + 1, y0);
    let c = texel(x0, y0 + 1);
    let d = texel(x0 + 1, y0 + 1);
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = smear.params.x;
    let height = smear.params.y;
    if (id.x >= width || id.y >= height) {
        return;
    }
    let x = i32(id.x);
    let y = i32(id.y);
    let centre = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
    var points: array<vec2<f32>, 9>;
    for (var k = 0u; k <= STEPS; k = k + 1u) {
        points[k] = point(k, centre);
    }
    var longest = 0.0;
    for (var k = 0u; k < STEPS; k = k + 1u) {
        longest = max(longest, length(points[k + 1u] - points[k]));
    }
    let span = longest * f32(STEPS);
    if (span != span || span < 1.0 / 64.0) {
        textureStore(output, vec2<i32>(x, y), texel(x, y) / 255.0);
        return;
    }
    let taps = u32(clamp(ceil(span) + 1.0, 2.0, f32(smear.params.z)));
    var sum = vec4<f32>(0.0);
    for (var tap = 0u; tap < taps; tap = tap + 1u) {
        let along = (f32(tap) + 0.5) / f32(taps) * f32(STEPS);
        let piece = min(u32(floor(along)), STEPS - 1u);
        let part = along - f32(piece);
        let start = points[piece];
        let end = points[piece + 1u];
        sum = sum + bilinear(start + (end - start) * part);
    }
    let mean = clamp(floor(sum / f32(taps) + vec4<f32>(0.5)), vec4<f32>(0.0), vec4<f32>(255.0));
    textureStore(output, vec2<i32>(x, y), mean / 255.0);
}
