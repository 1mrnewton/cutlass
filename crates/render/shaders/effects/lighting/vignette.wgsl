fn vignette(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    // How far out this pixel is, 1 at the corner: measured in the frame's
    // own shape, or with `round` in a true circle.
    let shape = mix(vec2<f32>(1.0), fx.size / min(fx.size.x, fx.size.y), fx.a.z);
    let d = length((uv - vec2<f32>(0.5)) * shape) / length(shape * 0.5);
    let dark = smoothstep(fx.a.y, fx.a.y + 0.5, d) * fx.a.x;
    return vec4<f32>(c.rgb * (1.0 - dark), c.a);
}
