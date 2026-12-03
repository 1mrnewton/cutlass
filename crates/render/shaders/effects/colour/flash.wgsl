fn flash(uv: vec2<f32>) -> vec4<f32> {
    return mix(fetch(uv), vec4<f32>(fx.a.yzw, 1.0), fx.a.x);
}
