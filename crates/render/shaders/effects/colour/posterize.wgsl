fn posterize(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let steps = max(floor(fx.a.x + 0.5), 2.0) - 1.0;
    return premultiplied(floor(straight(c) * steps + vec3<f32>(0.5)) / steps, c.a);
}
