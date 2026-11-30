// amount, time, seed, hold | band, pulse
fn flicker(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let beat = floor(film_frame(t) / max(fx.a.w, 1.0));
    // Most frames are nearly clean, a few dip hard.
    let quick = pow(hash12(vec2<f32>(beat * 1.37, seed * 9.1)), 2.5);
    let slow = 0.5 + 0.5 * sin(t * 2.1 + seed) * sin(t * 0.77 + seed * 2.0);
    var dip = mix(quick, slow, fx.b.y * 0.5);
    // A soft band of shade rolling up the picture.
    let roll = 0.5 + 0.5 * sin((uv.y * 1.3 + t * 0.9 + seed) * TAU);
    dip = dip + fx.b.x * 0.5 * roll * (0.4 + 0.6 * hash12(vec2<f32>(beat, seed + 4.0)));
    return multiplied(c, vec3<f32>(1.0 - clamp(dip * fx.a.x, 0.0, 1.0)));
}
