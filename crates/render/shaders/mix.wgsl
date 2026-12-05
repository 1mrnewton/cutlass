
@group(0) @binding(0) var top_picture: texture_2d<f32>;
@group(0) @binding(1) var below_picture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> mode: vec4<u32>;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(position.xy);
    let source = textureLoad(top_picture, texel, 0);
    let backdrop = textureLoad(below_picture, texel, 0);
    if (mode.x == ERASE) {
        return backdrop * (1.0 - source.a);
    }
    // A track matte: kept by the source's coverage, or by its brightness
    // over the premultiplied colour; two more keeps the rest instead.
    if (mode.x >= MATTE && mode.x < MATTE + 4u) {
        let code = mode.x - MATTE;
        var keep = source.a;
        if ((code & 1u) == 1u) {
            keep = dot(source.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        }
        if ((code & 2u) == 2u) {
            keep = 1.0 - keep;
        }
        return backdrop * clamp(keep, 0.0, 1.0);
    }
    return blend(mode.x, source, backdrop);
}
