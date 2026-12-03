
@group(0) @binding(0) var<uniform> relight: Relight;
@group(0) @binding(1) var relight_picture: texture_2d<f32>;
@group(0) @binding(2) var relight_depth_map: texture_2d<f32>;
@group(0) @binding(3) var relight_axes: texture_2d<f32>;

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
fn fs(in: Out) -> @location(0) vec4<f32> {
    return relight_pixel(u32(in.position.x), u32(in.position.y));
}
