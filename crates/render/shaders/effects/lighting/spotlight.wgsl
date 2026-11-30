fn spotlight(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let d = length(from_point(uv, fx.a.yz));
    let lit = 1.0 - smoothstep(fx.a.w, fx.a.w + fx.b.x + 0.0001, d);
    return vec4<f32>(c.rgb * (1.0 - fx.a.x * (1.0 - lit)), c.a);
}
