fn scanlines(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let line = u32(floor(uv.y * fx.a.y));
    if ((line & 1u) == 1u) {
        return vec4<f32>(c.rgb * (1.0 - fx.a.x), c.a);
    }
    return c;
}
