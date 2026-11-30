fn stretch(uv: vec2<f32>) -> vec4<f32> {
    let scale = max(fx.a.xy, vec2<f32>(0.0001));
    let back = (uv - vec2<f32>(0.5)) / scale + vec2<f32>(0.5);
    let outside = any(back < vec2<f32>(0.0)) || any(back > vec2<f32>(1.0));
    if (outside && fx.a.z >= 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return fetch(back);
}
