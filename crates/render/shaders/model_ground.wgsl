// The soft shadow a 3D model lays on the ground under it. `model.wgsl` draws
// the model from straight below onto a small square, and here that is spread
// (`vs`, `fs_soft`), then laid on the ground where the camera sees it
// (`vs_ground`, `fs_ground`).

struct Soft {
    // In texels of the square: how far the shadow of what touches the ground
    // spreads, how much farther for each texel of height, the farthest, and
    // how far the wide part spreads at least.
    spread: vec4<f32>,
    // How fast height thins it, for each texel; how much the wide part
    // counts; and how dark the darkest is.
    look: vec4<f32>,
};

@group(0) @binding(0) var<uniform> soft: Soft;
// Red: how much of the texel the model is over. Green: that times how high
// its lowest surface is there, in texels.
@group(0) @binding(1) var under: texture_2d<f32>;

// The square's corners as clip positions, along its rows.
@group(0) @binding(2) var<uniform> corners: array<vec4<f32>, 4>;
@group(0) @binding(3) var shade: texture_2d<f32>;
@group(0) @binding(4) var shade_sampler: sampler;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

// How much of what is spread over a disc `radius` wide, thinning toward its
// edge, falls on a texel `far` away, squared: all of them add up to 1.
fn falls(far: f32, radius: f32) -> f32 {
    let inside = max(1.0 - far / (radius * radius), 0.0);
    return inside * inside * 0.9549297 / (radius * radius);
}

@fragment
fn fs_soft(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(position.xy);
    let size = vec2<i32>(textureDimensions(under));
    let reach = i32(ceil(max(soft.spread.z, soft.spread.w)));
    let first = max(at - reach, vec2<i32>(0));
    let last = min(at + reach, size - 1);
    var close = 0.0;
    var wide = 0.0;
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            let held = textureLoad(under, vec2<i32>(x, y), 0).rg;
            if held.r <= 0.0 {
                continue;
            }
            let high = held.g / held.r;
            let away = vec2<f32>(vec2<i32>(x, y) - at);
            let far = dot(away, away);
            let thin = soft.look.x * high;
            let dark = min(held.r, 1.0) / (1.0 + thin * thin);
            let radius = min(soft.spread.x + soft.spread.y * high, soft.spread.z);
            close += dark * falls(far, radius);
            wide += dark * falls(far, max(radius, soft.spread.w));
        }
    }
    let open = (1.0 - min(close, 1.0)) * (1.0 - soft.look.y * min(wide, 1.0));
    return vec4<f32>(soft.look.z * (1.0 - open), 0.0, 0.0, 1.0);
}

struct Ground {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ground(@builtin(vertex_index) index: u32) -> Ground {
    var out: Ground;
    out.position = corners[index];
    out.uv = vec2<f32>(f32(index & 1u), f32(index >> 1u));
    return out;
}

// The square is far smaller than the ground is on the canvas: read through a
// cubic curve its texels do not show, where straight lines between them would.
@fragment
fn fs_ground(in: Ground) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(shade));
    let at = in.uv * size - 0.5;
    let whole = floor(at);
    let f = at - whole;
    let g = 1.0 - f;
    let a = g * g * g / 6.0;
    let b = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    let c = (4.0 - 6.0 * g * g + 3.0 * g * g * g) / 6.0;
    let d = f * f * f / 6.0;
    let near = (whole - 0.5 + b / (a + b)) / size;
    let next = (whole + 1.5 + d / (c + d)) / size;
    let row = a + b;
    let dark = mix(
        mix(
            textureSampleLevel(shade, shade_sampler, next, 0.0).r,
            textureSampleLevel(shade, shade_sampler, vec2<f32>(near.x, next.y), 0.0).r,
            row.x
        ),
        mix(
            textureSampleLevel(shade, shade_sampler, vec2<f32>(next.x, near.y), 0.0).r,
            textureSampleLevel(shade, shade_sampler, near, 0.0).r,
            row.x
        ),
        row.y
    );
    return vec4<f32>(0.0, 0.0, 0.0, dark);
}
