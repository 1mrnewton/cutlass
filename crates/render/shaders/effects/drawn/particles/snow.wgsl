// amount, time, seed, count | fall, wind, red, green | blue
fn snow(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let count = fx.a.w;
    let way = vec2<f32>(fx.b.y, fx.b.x) * t;
    let p = from_middle(uv);
    let round = vec2<f32>(1.0);
    var v = specks_layer(p - way * 0.45, 40.0, seed, t, 0.5 * count, 0.09, 0.6, round, 1.0, 0.0) * 0.9;
    v = v + specks_layer(p - way * 0.75, 24.0, seed + 3.0, t, 0.45 * count, 0.1, 0.65, round, 1.2, 0.0) * 1.1;
    v = v + specks_layer(p - way * 1.3, 13.0, seed + 9.0, t, 0.4 * count, 0.11, 0.8, round, 1.4, 0.0) * 1.1;
    v = v + specks_layer(p - way * 2.4, 5.0, seed + 17.0, t, 0.3 * count, 0.14, 1.0, round, 1.4, 0.0) * 0.5;
    return screened(c, vec3<f32>(fx.b.z, fx.b.w, fx.c.x) * v * fx.a.x);
}
