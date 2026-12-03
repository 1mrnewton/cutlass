
struct PackageParams {
    // Paint (0 keep, 1 invert, 2 contrast, 3 pixelate), the block side.
    paint: vec4<u32>,
    // Target pixels per canvas pixel, across and down.
    scale: vec4<f32>,
    // Each alpha byte after the fade, four to a row.
    faded: array<vec4<u32>, 64>,
};

fn package_contrast(c: vec3<f32>) -> vec3<f32> {
    return clamp(128.0 + (c - 128.0) * 2.0, vec3<f32>(0.0), vec3<f32>(255.0));
}

fn package_pixel(p: vec2<u32>) -> vec4<f32> {
    var at = vec2<i32>(p);
    if (package_params.paint.x == 3u) {
        // The block is laid out on the full canvas.
        let size = vec2<i32>(textureDimensions(package_picture));
        let scale = package_params.scale.xy;
        let full = vec2<u32>(floor((vec2<f32>(p) + 0.5) / scale));
        let block = package_params.paint.y;
        let origin = (full / block) * block;
        at = clamp(vec2<i32>(floor((vec2<f32>(origin) + 0.5) * scale)), vec2<i32>(0), size - 1);
    }
    let c = floor(textureLoad(package_picture, at, 0) * 255.0 + 0.5);
    let a = u32(c.a);
    let alpha = f32(package_params.faded[a / 4u][a % 4u]);
    var rgb = c.rgb;
    if (package_params.paint.x == 1u) {
        rgb = 255.0 - rgb;
    } else if (package_params.paint.x == 2u) {
        rgb = package_contrast(rgb);
    }
    return vec4<f32>(rgb, alpha) / 255.0;
}
