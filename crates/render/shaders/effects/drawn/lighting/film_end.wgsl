// The end of a film roll washing over the picture: it dims, then light
// comes through in uneven upright bands, deep red, orange, yellow and near
// white, and goes back through red. a: amount, progress, seed, bands. b:
// warmth, dark.
fn film_end(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.y;
    if (fx.a.x <= 0.0 || progress <= 0.0 || progress >= 1.0) {
        return c;
    }
    let p = from_middle(uv);
    let seed = fx.a.z;
    // The bands lean and sway a little and slide as the roll runs out.
    let x = p.x + 0.04 * sin(p.y * 2.6 + seed) + progress * 0.7 + seed * 5.3 + 20.0;
    let bands = 0.6 * vnoise(vec2<f32>(x * 4.0 * fx.a.w, seed)) + 0.4 * vnoise(vec2<f32>(x * 15.0 * fx.a.w, seed + 8.0));
    let drift = fbm(vec2<f32>(p.x * 1.3, p.y * 0.7) + vec2<f32>(progress * 2.0 + 20.0, seed * 2.3 + 20.0), 3);
    let side = abs(p.x) / (frame_shape().x * 0.5);
    let edge = 1.0 - 0.4 * fx.b.y * smoothstep(0.45, 1.0, side);
    // Most light a little past half way.
    let swell = smoothstep(0.02, 0.55, progress) * (1.0 - smoothstep(0.6, 1.0, progress));
    let heat = swell * (0.3 + 0.75 * bands + 0.55 * drift) * edge;
    let burnt = pow(max(heat, 0.0), 3.0) * 26.0 * fx.a.x;
    // Redder as it comes and as it goes.
    let red = 0.6 * max(1.0 - smoothstep(0.12, 0.36, progress), smoothstep(0.6, 0.85, progress));
    let tint = pow(vec3<f32>(1.0, 0.26 * (1.0 - red), 0.055 * (1.0 - red)), vec3<f32>(max(fx.b.x, 0.0)));
    let light = vec3<f32>(1.0) - exp(-burnt * tint);
    let dim = smoothstep(0.0, 0.18, progress) * (1.0 - smoothstep(0.75, 1.0, progress));
    let shade = 1.0 - 0.65 * fx.b.y * min(fx.a.x, 1.0) * dim;
    return screened(multiplied(c, vec3<f32>(shade)), light + vec3<f32>(dither(uv, progress)) * swell);
}
