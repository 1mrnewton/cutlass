// amount, time, seed, count | drift_x, drift_y, beam, beam_angle |
// beam_width, red, green, blue
fn motes(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let count = fx.a.w;
    let drift = fx.b.xy;
    let beam = fx.b.z;
    let p = from_middle(uv);
    let round = vec2<f32>(1.0);
    // Far to near: small sharp slow motes, then bigger, softer, faster.
    var v = specks_layer(p + drift * t * 0.5, 34.0, seed, t, 0.30 * count, 0.075, 0.6, round, 1.0, 1.3) * 1.5;
    v = v + specks_layer(p + drift * t * 0.9, 21.0, seed + 7.0, t, 0.28 * count, 0.08, 0.7, round, 1.0, 1.1) * 1.8;
    v = v + specks_layer(p + drift * t * 1.6, 11.0, seed + 13.0, t, 0.22 * count, 0.085, 0.85, round, 1.0, 0.8) * 1.4;
    v = v + specks_layer(p + drift * t * 2.8, 4.5, seed + 23.0, t, 0.2 * count, 0.14, 1.0, round, 1.0, 0.5) * 0.4;
    var lit = 1.0;
    if (beam > 0.0) {
        // Only the dust inside a slanting shaft of light shows.
        let q = turn(p, fx.b.w);
        let width = fx.c.x;
        let shaft = (1.0 - smoothstep(width * 0.4, width, abs(q.x + 0.1)))
            * (0.75 + 0.25 * fbm(vec2<f32>(q.x * 6.0, t * 0.1), 2));
        lit = mix(1.0, shaft, beam);
        v = v + shaft * beam * 0.08;
    }
    return screened(c, fx.c.yzw * v * lit * fx.a.x);
}
