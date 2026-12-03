
@group(0) @binding(0) var outgoing_picture: texture_2d<f32>;
@group(0) @binding(1) var incoming_picture: texture_2d<f32>;
// Kind, t as bits, width, height.
@group(0) @binding(2) var<uniform> params: vec4<u32>;

fn tr_load(which: u32, texel: vec2<i32>) -> vec4<f32> {
    if (which == 0u) {
        return textureLoad(outgoing_picture, texel, 0);
    }
    return textureLoad(incoming_picture, texel, 0);
}

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(f32(params.z), f32(params.w));
    return transition(params.x, bitcast<f32>(params.y), vec2<i32>(position.xy), size);
}
