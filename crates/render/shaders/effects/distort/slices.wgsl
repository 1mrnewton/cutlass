fn slices(uv: vec2<f32>) -> vec4<f32> {
    let count = max(floor(fx.a.x), 1.0);
    let band = u32(floor(uv.y * count));
    let seed = u32(fx.a.z);
    if (rand(band, 1u, seed) < 0.5) {
        return fetch(uv);
    }
    let shift = (rand(band, 2u, seed) * 2.0 - 1.0) * fx.a.y;
    return fetch(uv + vec2<f32>(shift, 0.0));
}
