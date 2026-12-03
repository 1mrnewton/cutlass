fn tile(uv: vec2<f32>) -> vec4<f32> {
    let count = max(floor(fx.a.xy + vec2<f32>(0.5)), vec2<f32>(1.0));
    return fetch(fract(uv * count));
}
