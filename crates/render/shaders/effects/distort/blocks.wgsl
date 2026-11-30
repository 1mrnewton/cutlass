fn blocks(uv: vec2<f32>) -> vec4<f32> {
    let tall = max(fx.a.y * min(fx.size.x, fx.size.y), 2.0);
    let cell = floor(uv * fx.size / vec2<f32>(tall * 2.5, tall));
    let cx = u32(cell.x + 1000.0);
    let cy = u32(cell.y + 1000.0);
    let seed = u32(fx.a.w);
    if (rand(cx, cy, seed) >= fx.a.x) {
        return fetch(uv);
    }
    let push = vec2<f32>(rand(cx, cy, seed + 1u), rand(cx, cy, seed + 2u)) * 2.0 - vec2<f32>(1.0);
    let c = fetch(uv + push * fx.a.z * vec2<f32>(1.0, 0.3));
    if (rand(cx, cy, seed + 3u) < fx.b.x) {
        return vec4<f32>(c.b, c.r, c.g, c.a);
    }
    return c;
}
