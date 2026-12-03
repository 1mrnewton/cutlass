// amount, time, seed, count | rise, sway, height, red | green, blue
fn embers(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let count = fx.a.w;
    let rise = fx.b.x;
    let tint = vec3<f32>(fx.b.w, fx.c.x, fx.c.y);
    let p = from_middle(uv);
    // Hot air: the whole field is bent by slow rising clouds.
    let push = (vec2<f32>(
        fbm3(vec3<f32>(p * 1.6 + seed, t * 0.3), 3),
        fbm3(vec3<f32>(p * 1.6 + seed + 30.0, t * 0.3), 3),
    ) - 0.5) * 0.16 * fx.b.y;
    let q = p + push;
    var e = specks_layer(q + vec2<f32>(0.0, rise * 0.6) * t, 30.0, seed, t, 0.22 * count, 0.06, 0.6, vec2<f32>(1.0, 0.6), 1.2, 5.0) * 0.8;
    e = e + specks_layer(q + vec2<f32>(0.02, rise) * t, 17.0, seed + 5.0, t, 0.2 * count, 0.07, 0.7, vec2<f32>(1.0, 0.55), 1.2, 4.0);
    e = e + specks_layer(q + vec2<f32>(-0.02, rise * 1.7) * t, 8.0, seed + 11.0, t, 0.16 * count, 0.08, 0.9, vec2<f32>(1.0, 0.6), 1.0, 3.0) * 0.8;
    // Thicker low down, gone by the top.
    let height = fx.b.z;
    e = e * smoothstep(0.5 - height, 0.5 - height + 0.9, uv.y) * 1.3;
    // Faint ones are deep red, bright ones go orange, then yellow-white.
    return screened(c, vec3<f32>(1.0) - exp(-e * fx.a.x * 3.2 * tint));
}
