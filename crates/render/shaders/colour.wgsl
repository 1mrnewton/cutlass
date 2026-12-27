
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var other: texture_2d<f32>;
@group(0) @binding(2) var<uniform> colour_params: ColourParams;
@group(0) @binding(3) var colour_lut: texture_3d<f32>;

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

fn here(in: Out) -> vec2<i32> {
    return vec2<i32>(in.position.xy);
}

// The colour at the bytes the CPU rounds it to, for a pass that writes
// bytes. Left to the card, a value near the middle of two bytes becomes
// either: Direct3D lets the card be 0.6 of a step off, and NVIDIA takes the
// lower byte more often than rounding does.
fn bytes(c: vec4<f32>) -> vec4<f32> {
    return floor(clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + vec4<f32>(0.5)) / 255.0;
}

@fragment
fn fs_chroma(in: Out) -> @location(0) vec4<f32> {
    return bytes(chroma_key(textureLoad(source, here(in), 0)));
}

@fragment
fn fs_grade(in: Out) -> @location(0) vec4<f32> {
    return bytes(grade_pixel(textureLoad(source, here(in), 0)));
}

@fragment
fn fs_lut(in: Out) -> @location(0) vec4<f32> {
    return bytes(lut_pixel(textureLoad(source, here(in), 0)));
}

@fragment
fn fs_adjust(in: Out) -> @location(0) vec4<f32> {
    let toned = adjust_toned(textureLoad(source, here(in), 0));
    return bytes(adjust_finish(toned.rgb, toned.a, vec2<u32>(in.position.xy)));
}

@fragment
fn fs_tone(in: Out) -> @location(0) vec4<f32> {
    return adjust_toned(textureLoad(source, here(in), 0));
}

// The mean of `2r + 1` colours along `axis`, the edge colour repeated past
// the edge; alpha is the pixel's own.
fn box_mean(at: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let radius = i32(colour_params.frame.w);
    let last = vec2<i32>(textureDimensions(source)) - vec2<i32>(1);
    var sum = vec3<f32>(0.0);
    for (var k = -radius; k <= radius; k = k + 1) {
        let near = clamp(at + axis * k, vec2<i32>(0), last);
        sum = sum + textureLoad(source, near, 0).rgb;
    }
    return vec4<f32>(sum / f32(2 * radius + 1), textureLoad(source, at, 0).a);
}

@fragment
fn fs_box_across(in: Out) -> @location(0) vec4<f32> {
    return box_mean(here(in), vec2<i32>(1, 0));
}

@fragment
fn fs_box_down(in: Out) -> @location(0) vec4<f32> {
    return box_mean(here(in), vec2<i32>(0, 1));
}

@fragment
fn fs_clarity(in: Out) -> @location(0) vec4<f32> {
    let base = textureLoad(source, here(in), 0);
    let soft = textureLoad(other, here(in), 0).rgb;
    let weight = colour_midtones(colour_luma(base.rgb));
    return vec4<f32>(base.rgb + colour_params.v[3].y * weight * (base.rgb - soft), base.a);
}

@fragment
fn fs_sharpen(in: Out) -> @location(0) vec4<f32> {
    let base = textureLoad(source, here(in), 0);
    let soft = textureLoad(other, here(in), 0).rgb;
    return vec4<f32>(base.rgb + 1.5 * colour_params.v[3].z * (base.rgb - soft), base.a);
}

@fragment
fn fs_finish(in: Out) -> @location(0) vec4<f32> {
    let toned = textureLoad(source, here(in), 0);
    return bytes(adjust_finish(toned.rgb, toned.a, vec2<u32>(in.position.xy)));
}
