fn transform(uv: vec2<f32>) -> vec4<f32> {
    let scale = fx.a.x;
    let turn = radians(fx.a.w);
    let d = (uv - vec2<f32>(0.5) - fx.a.yz) * fx.size;
    let c = cos(turn);
    let s = sin(turn);
    let back = vec2<f32>(c * d.x + s * d.y, -s * d.x + c * d.y) / scale;
    return fetch(back / fx.size + vec2<f32>(0.5));
}
