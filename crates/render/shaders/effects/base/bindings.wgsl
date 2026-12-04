struct Effect {
    // The kernel: a block's code, or one of a block's own draws past
    // them; then a small number it reads, such as a blur's direction (0
    // across, 1 down).
    code: vec2<u32>,
    // The size of the picture this draw writes, in pixels.
    size: vec2<f32>,
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
    e: vec4<f32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<uniform> fx: Effect;
// A second picture a draw may read: a working picture of its block's, or
// the picture again when the draw reads one only.
@group(0) @binding(3) var other: texture_2d<f32>;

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
