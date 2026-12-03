// amount, progress, time, seed | from_x, from_y, to_x, to_y |
// streak, rays, ghosts, red | green, blue
fn flare(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = fx.a.x;
    if (amount <= 0.0) {
        return c;
    }
    let progress = fx.a.y;
    let time = fx.a.z;
    let seed = fx.a.w;
    let streak = fx.c.x;
    let rays = fx.c.y;
    let ghosts = fx.c.z;
    let tint = vec3<f32>(fx.c.w, fx.d.x, fx.d.y);
    let shape = frame_shape();
    let k = progress * progress * (3.0 - 2.0 * progress);
    let light = mix(fx.b.xy, fx.b.zw, k) * shape;
    let mid = 0.5 * shape;
    let p = uv * shape;
    let d = p - light;
    let r = length(d);
    // The light itself and its glow.
    var sum = tint * (0.0035 / (r * r + 0.0035) * 0.9 + exp(-r * 7.0) * 0.45);
    // The streak of a wide-screen lens: thin, long, a little blue.
    let blue = vec3<f32>(0.55, 0.7, 1.0);
    sum = sum + blue * exp(-abs(d.y) * 110.0) * exp(-abs(d.x) * 1.5) * 0.8 * streak;
    sum = sum + blue * exp(-abs(d.y) * 25.0) * exp(-abs(d.x) * 4.0) * 0.25 * streak;
    // Rays: uneven spokes that turn slowly.
    let a = atan2(d.y, d.x) + time * 0.05;
    let spoke = pow(vnoise(vec2<f32>(a * 7.0, seed * 3.0)), 3.0)
        + 0.5 * pow(vnoise(vec2<f32>(a * 19.0, seed * 5.0 + 3.0)), 4.0);
    sum = sum + tint * spoke * exp(-r * 4.5) * 0.7 * rays;
    // A faint rainbow ring round the light.
    sum = sum + rainbow(r * 6.0 + 0.1) * (1.0 - smoothstep(0.0, 0.025, abs(r - 0.36))) * 0.07 * ghosts;
    // Ghosts: discs and rings strung along the line through the middle
    // of the frame, where a real lens puts them.
    let axis = mid - light;
    for (var i = 0; i < 8; i = i + 1) {
        let fi = f32(i);
        let h = hash22(vec2<f32>(fi * 3.1 + 1.0, seed * 7.7));
        let along = 0.3 + fi * 0.3 + (h.x - 0.5) * 0.16;
        let rad = 0.012 + 0.07 * h.y * h.y + 0.012 * fi * step(5.0, fi);
        let gd = length(p - (light + axis * along));
        let disc = 1.0 - smoothstep(rad * 0.9, rad, gd);
        let rim = 0.35 + 0.65 * smoothstep(rad * 0.45, rad, gd);
        sum = sum + mix(tint, rainbow(h.x + fi * 0.21), 0.7) * disc * rim * (0.05 + 0.1 * h.y) * ghosts;
    }
    let flick = 0.93 + 0.07 * vnoise(vec2<f32>(time * 9.0, seed));
    return screened(c, sum * amount * flick);
}
