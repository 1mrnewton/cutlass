fn pixelate(uv: vec2<f32>) -> vec4<f32> {
    let cell = fx.a.x * min(fx.size.x, fx.size.y);
    if (cell < 1.0) {
        return fetch(uv);
    }
    let pixel = (floor(uv * fx.size / cell) + vec2<f32>(0.5)) * cell;
    return fetch(pixel / fx.size);
}
