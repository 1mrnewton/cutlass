// amount, time, seed, x | y, width, spread, height | rise, curl, red, green |
// blue
fn smoke(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let width = fx.b.y;
    let curl = fx.c.y;
    let p = (uv - vec2<f32>(fx.a.w, fx.b.x)) * frame_shape();
    // How far above the source this pixel is.
    let h = -p.y;
    let sd = fx.a.z * 11.3;
    let up = t * 0.35 * fx.c.x;
    // The whole plume sways, more the higher it gets.
    let sway = (fbm3(vec3<f32>(h * 1.4 - up * 0.7, sd, t * 0.08), 3) - 0.5) * 0.9 * curl * h;
    var q = vec2<f32>(p.x - sway, h);
    // Curls: the smoke is pushed about by clouds that rise with it.
    let push = vec2<f32>(
        fbm3(vec3<f32>(q * 2.6 + vec2<f32>(0.0, -up * 2.0) + sd, t * 0.15), 4),
        fbm3(vec3<f32>(q * 2.6 + vec2<f32>(40.0, -up * 2.0) + sd, t * 0.15), 4),
    ) - 0.5;
    q = q + push * 0.3 * curl * (0.3 + h);
    let wide = width + fx.b.z * max(h, 0.0);
    let across = q.x / wide;
    let body = exp(-across * across * 2.2);
    // Wisps: stretched upwards, streaming up.
    let n = fbm3(vec3<f32>(q.x * 4.5 / (0.6 + h), q.y * 2.2 - up * 2.4, t * 0.1 + sd), 5);
    let wisps = smoothstep(0.3, 0.72, n);
    let height = fx.b.w;
    let fade = smoothstep(0.0, 0.06, h) * (1.0 - smoothstep(height * 0.35, height, h));
    // Thinner as it spreads.
    let thin = width / wide * 2.2 + 0.25;
    let tint = vec3<f32>(fx.c.z, fx.c.w, fx.d.x);
    return screened(c, tint * clamp(body * wisps * fade * min(thin, 1.0) * fx.a.x * 1.28, 0.0, 1.0));
}
