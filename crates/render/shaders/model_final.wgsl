// A finished model picture, premultiplied linear light, as the canvas holds
// pictures: sRGB-coded, premultiplied after the coding.

@group(0) @binding(0) var light: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn coded(linear: vec3<f32>) -> vec3<f32> {
    let low = linear * 12.92;
    let high = 1.055 * pow(max(linear, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, linear <= vec3<f32>(0.0031308));
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let held = textureLoad(light, vec2<i32>(position.xy), 0);
    if held.a <= 0.0 {
        return vec4<f32>(0.0);
    }
    let straight = clamp(held.rgb / held.a, vec3<f32>(0.0), vec3<f32>(1.0));
    let alpha = min(held.a, 1.0);
    return vec4<f32>(coded(straight) * alpha, alpha);
}
