// The picture smears sideways, turns white with a few dark scratches, then
// breaks into dense black and white streaks with ragged ends. `other` is
// the picture blurred sideways. a: amount, progress, time, seed. b: length,
// density, column.
fn streak_tear(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.y;
    if (fx.a.x <= 0.0 || progress <= 0.0) {
        return c;
    }
    let p = from_middle(uv);
    let seed = fx.a.w;
    // New every two frames of a 30 frame second.
    let beat = floor(fx.a.z * 15.0 + 0.01);
    // Bands pushed apart, some of them.
    let band = hash22(vec2<f32>(floor(p.y * 9.0), beat * 1.3 + seed));
    let shove = (band.x - 0.5) * step(0.5, band.y) * 0.3 * progress;
    let smear = bspline(true, uv + vec2<f32>(shove / frame_shape().x, 0.0));
    // The streaks: noise stretched along x, each thin row slid its own way
    // so the ends are ragged, over patches that gather black and white.
    let row = floor(p.y * 90.0);
    let slide = hash12(vec2<f32>(row, beat + seed * 1.9)) * 1.2;
    let stretch = 1.9 / max(fx.b.x, 0.1);
    let grain = fbm(vec2<f32>(p.x * stretch + slide + 40.0, p.y * 44.0 + beat * 31.0 + seed * 7.0), 4);
    let patches = vnoise(vec2<f32>(p.x * 1.3, p.y * 3.0) + vec2<f32>(beat * 7.0 + 40.0, seed * 3.0 + 40.0));
    let dense = smoothstep(0.55, 0.8, progress);
    let cut = mix(0.3, 0.5, dense) + (fx.b.y - 1.0) * 0.12;
    let bar = smoothstep(cut - 0.05, cut + 0.05, grain + (patches - 0.5) * 0.36);
    let torn = smoothstep(0.3, 0.6, progress);
    let flat = smear.rgb / max(smear.a, 0.001);
    var rgb = mix(flat, vec3<f32>(0.93, 0.93, 0.9) * bar, torn);
    // One tall dark column, in place while the rest jumps.
    let middle = (hash12(vec2<f32>(seed, 3.7)) - 0.5) * 0.6 * frame_shape().x;
    let column = 1.0 - smoothstep(0.05, 0.1, abs(p.x - middle));
    let breaks = 1.0 - bar * step(0.85, progress) * step(0.8, hash12(vec2<f32>(floor(p.y * 30.0), beat + 2.0)));
    rgb = rgb * (1.0 - 0.997 * column * breaks * fx.b.z * smoothstep(0.05, 0.3, progress));
    let alpha = mix(smear.a, c.a, torn);
    return mix(c, vec4<f32>(rgb * alpha, alpha), fx.a.x);
}
