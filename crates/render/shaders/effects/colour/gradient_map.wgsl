fn gradient_map(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let rgb = straight(c);
    let level = clamp(luma(rgb), 0.0, 1.0);
    let palette = u32(fx.a.y + 0.5);
    var mapped = mix(vec3<f32>(fx.a.z, fx.a.w, fx.b.x), fx.b.yzw, level);
    if (palette == 1u) {
        var heat = array<vec3<f32>, 6>(
            vec3<f32>(0.0, 0.0, 0.0),
            vec3<f32>(0.1, 0.1, 0.8),
            vec3<f32>(0.8, 0.1, 0.6),
            vec3<f32>(1.0, 0.5, 0.0),
            vec3<f32>(1.0, 0.95, 0.2),
            vec3<f32>(1.0, 1.0, 1.0),
        );
        let at = level * 5.0;
        let index = min(u32(floor(at)), 4u);
        mapped = mix(heat[index], heat[index + 1u], at - f32(index));
    } else if (palette == 2u) {
        let hue = level * 0.85;
        mapped = clamp(
            abs(fract(vec3<f32>(hue) + vec3<f32>(1.0, 0.6666667, 0.3333333)) * 6.0 - vec3<f32>(3.0))
                - vec3<f32>(1.0),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    }
    return premultiplied(mix(rgb, mapped, fx.a.x), c.a);
}
