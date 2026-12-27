// The next smaller copy of a texture: each texel the mean of what it covers.
// `fs_color` is for colours, in linear light, `fs_data` for plain numbers and
// `fs_normals` for the slopes of a normal map.

@group(0) @binding(0) var larger: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

struct Cover {
    start: vec2<f32>,
    end: vec2<f32>,
    // The texels it touches.
    first: vec2<i32>,
    last: vec2<i32>,
};

fn cover(position: vec2<f32>) -> Cover {
    let size = vec2<i32>(textureDimensions(larger));
    // An odd side does not halve evenly: a texel then covers two and a part.
    let step = vec2<f32>(size) / vec2<f32>(max(size / 2, vec2<i32>(1)));
    var out: Cover;
    out.start = floor(position) * step;
    out.end = out.start + step;
    out.first = vec2<i32>(out.start);
    out.last = min(vec2<i32>(ceil(out.end)), size);
    return out;
}

// How much of the texel at `x`, `y` is covered.
fn share(cover: Cover, x: i32, y: i32) -> f32 {
    let at = vec2<f32>(vec2<i32>(x, y));
    let sides = min(cover.end, at + 1.0) - max(cover.start, at);
    return max(sides.x, 0.0) * max(sides.y, 0.0);
}

// Colour counts as much as it shows, or the unseen colour of clear texels
// would creep in at the edges of a cut-out.
@fragment
fn fs_color(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let under = cover(position.xy);
    var seen = vec3<f32>(0.0);
    var plain = vec3<f32>(0.0);
    var alpha = 0.0;
    var area = 0.0;
    for (var y = under.first.y; y < under.last.y; y++) {
        for (var x = under.first.x; x < under.last.x; x++) {
            let part = share(under, x, y);
            let texel = textureLoad(larger, vec2<i32>(x, y), 0);
            seen += texel.rgb * texel.a * part;
            plain += texel.rgb * part;
            alpha += texel.a * part;
            area += part;
        }
    }
    let color = select(plain / max(area, 1e-6), seen / max(alpha, 1e-6), alpha > 1e-6);
    return vec4<f32>(color, alpha / max(area, 1e-6));
}

@fragment
fn fs_data(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let under = cover(position.xy);
    var sum = vec4<f32>(0.0);
    var area = 0.0;
    for (var y = under.first.y; y < under.last.y; y++) {
        for (var x = under.first.x; x < under.last.x; x++) {
            let part = share(under, x, y);
            sum += textureLoad(larger, vec2<i32>(x, y), 0) * part;
            area += part;
        }
    }
    return sum / max(area, 1e-6);
}

// The mean slope, and in alpha how much the slopes under it differ: 1 when
// they are all one. The mean of directions is shorter than each; alpha is 1
// less the root of what it lacks, which keeps small differences in 8 bits.
// The surface is then drawn rougher by as much, or fine bumps would turn to
// a smooth mirror, or to sparks, far away.
@fragment
fn fs_normals(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let under = cover(position.xy);
    var sum = vec3<f32>(0.0);
    var area = 0.0;
    for (var y = under.first.y; y < under.last.y; y++) {
        for (var x = under.first.x; x < under.last.x; x++) {
            let part = share(under, x, y);
            let texel = textureLoad(larger, vec2<i32>(x, y), 0);
            let slope = texel.xyz * 2.0 - 1.0;
            let lacks = (1.0 - texel.a) * (1.0 - texel.a);
            sum += slope / max(length(slope), 1e-6) * (1.0 - lacks) * part;
            area += part;
        }
    }
    let mean = sum / max(area, 1e-6);
    let size = length(mean);
    let slope = select(vec3<f32>(0.0, 0.0, 1.0), mean / max(size, 1e-6), size > 1e-3);
    return vec4<f32>(slope * 0.5 + 0.5, 1.0 - sqrt(clamp(1.0 - size, 0.0, 1.0)));
}
