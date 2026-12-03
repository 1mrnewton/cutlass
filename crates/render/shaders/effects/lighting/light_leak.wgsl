fn light_leak(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let p = from_point(uv, fx.a.yz);
    let d = length(p) / max(fx.a.w, 0.0001);
    let light = fx.b.xyz * fx.a.x * exp(-d * d * 2.0);
    // Screen: light only ever brightens.
    let rgb = vec3<f32>(1.0) - (vec3<f32>(1.0) - straight(c)) * (vec3<f32>(1.0) - light);
    return premultiplied(rgb, c.a);
}
