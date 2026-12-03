fn edges(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let px = 1.0 / fx.size;
    let tl = luma(fetch(uv + vec2<f32>(-px.x, -px.y)).rgb);
    let t = luma(fetch(uv + vec2<f32>(0.0, -px.y)).rgb);
    let tr = luma(fetch(uv + vec2<f32>(px.x, -px.y)).rgb);
    let l = luma(fetch(uv + vec2<f32>(-px.x, 0.0)).rgb);
    let r = luma(fetch(uv + vec2<f32>(px.x, 0.0)).rgb);
    let bl = luma(fetch(uv + vec2<f32>(-px.x, px.y)).rgb);
    let b = luma(fetch(uv + vec2<f32>(0.0, px.y)).rgb);
    let br = luma(fetch(uv + vec2<f32>(px.x, px.y)).rgb);
    let gx = tr + 2.0 * r + br - tl - 2.0 * l - bl;
    let gy = bl + 2.0 * b + br - tl - 2.0 * t - tr;
    let line = clamp(length(vec2<f32>(gx, gy)) * 2.0, 0.0, 1.0);
    let rgb = straight(c);
    let inked = rgb * (1.0 - line * fx.a.x);
    // Alone, each outline keeps the colour under it, lit up.
    let alone = min(rgb * 1.5 + vec3<f32>(0.2), vec3<f32>(1.0)) * line;
    return premultiplied(mix(inked, alone, fx.a.y), c.a);
}
