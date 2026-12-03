
@group(0) @binding(0) var picture: texture_2d<f32>;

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

fn here(in: Out) -> vec4<f32> {
    return textureLoad(picture, vec2<i32>(in.position.xy), 0);
}

@fragment
fn fs_decode(in: Out) -> @location(0) vec4<f32> {
    return light_of(here(in));
}

@fragment
fn fs_encode(in: Out) -> @location(0) vec4<f32> {
    return encoded_of(here(in));
}

@fragment
fn fs_encode_out(in: Out) -> @location(0) vec4<f32> {
    return held(encoded_of(here(in)));
}

@fragment
fn fs_copy_out(in: Out) -> @location(0) vec4<f32> {
    return held(here(in));
}
