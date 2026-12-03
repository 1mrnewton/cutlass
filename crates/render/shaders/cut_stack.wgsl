
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var<uniform> stack: MaskStack;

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

@fragment
fn fs_stack(in: Out) -> @location(0) vec4<f32> {
    let c = textureLoad(picture, vec2<i32>(in.position.xy), 0);
    return c * mask_stack(stack, atlas, in.position.xy);
}
