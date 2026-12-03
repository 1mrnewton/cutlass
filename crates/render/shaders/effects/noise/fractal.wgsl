// Where a noise block's pattern is at `uv`: the frame from its middle in
// shorter sides, turned by `angle` (degrees), widened by `stretch`, slid
// by `at` (shorter sides), in shapes `size` shorter sides across, moved
// far off by the seed so each seed shows a different stretch of it.
fn noise_place(uv: vec2<f32>, size: f32, stretch: f32, angle: f32, at: vec2<f32>, seed: f32) -> vec2<f32> {
    var p = turn(from_middle(uv), -radians(angle));
    p = vec2<f32>(p.x / max(stretch, 0.01), p.y);
    let away = (hash22(vec2<f32>(seed, 7.31)) * 2.0 - vec2<f32>(1.0)) * 97.0;
    return (p + at) / max(size, 0.001) + away;
}

// A noise block's grey at `uv`, 0 to 1, from its pattern values in the
// order kind, size, detail, time, seed, x, y, stretch, angle.
fn noise_grey(uv: vec2<f32>, kind: f32, size: f32, detail: f32, time: f32, seed: f32, at: vec2<f32>, stretch: f32, angle: f32) -> f32 {
    let p = noise_place(uv, size, stretch, angle, at, seed);
    return fractal(p, time, i32(round(detail)), u32(round(kind)));
}

// Fractal noise laid on the picture. a: amount, kind, size, detail. b:
// time, seed, x, y. c: stretch, angle, contrast, brightness. d: invert,
// mode (0 the noise, 1 screen, 2 multiply, 3 overlay, 4 add, 5 alpha).
fn fractal_noise(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let n = noise_grey(uv, fx.a.y, fx.a.z, fx.a.w, fx.b.x, fx.b.y, fx.b.zw, fx.c.x, fx.c.y);
    var g = clamp((n - 0.5) * fx.c.z + 0.5 + fx.c.w, 0.0, 1.0);
    g = mix(g, 1.0 - g, fx.d.x);
    let grey = vec3<f32>(g);
    var r = c;
    switch (u32(round(fx.d.y))) {
        case 0u: { r = premultiplied(grey, c.a); }
        case 1u: { r = screened(c, grey); }
        case 2u: { r = multiplied(c, grey); }
        case 3u: { r = overlaid(c, grey); }
        case 4u: { r = premultiplied(straight(c) + grey, c.a); }
        default: { r = c * g; }
    }
    return mix(c, r, fx.a.x);
}
