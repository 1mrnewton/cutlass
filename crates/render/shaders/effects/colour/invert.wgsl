fn invert(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let rgb = straight(c);
    return premultiplied(mix(rgb, vec3<f32>(1.0) - rgb, fx.a.x), c.a);
}
