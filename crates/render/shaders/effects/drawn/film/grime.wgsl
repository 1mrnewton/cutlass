fn grime_dust(at: vec2<f32>, cell: f32, big: f32, density: f32, sd: f32) -> f32 {
    let g = at / cell;
    let id = floor(g);
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cl = id + vec2<f32>(f32(dx), f32(dy));
            if (hash12(cl * 1.7 + sd * 3.1) > density) {
                continue;
            }
            let h = hash22(cl + sd * 17.3);
            let h2 = hash22(cl * 2.3 + sd * 5.9 + 11.0);
            var q = (g - cl - h) * cell;
            let r = mix(0.7, big, pow(h2.x, 4.0));
            q = turn(q, h2.y * TAU) * vec2<f32>(1.0, 0.6 + 0.8 * h.x);
            let d = length(q) + (vnoise(q * 0.8 + cl * 7.0) - 0.5) * r;
            sum = sum + (1.0 - smoothstep(r - 0.8, r + 0.6, d)) * (0.5 + 0.5 * h2.y);
        }
    }
    return sum;
}

// amount, time, seed, count | hold, stains, edges, specks | blotches,
// red, green, blue
fn grime(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let seed = fx.a.z;
    let count = fx.a.w;
    let stains = fx.b.y;
    let frame = film_frame(fx.a.y);
    let beat = floor(frame / max(fx.b.x, 1.0));
    let at = film_at(uv);
    let full = frame_shape() * 1080.0;
    let sd = seed * 13.7 + beat * 7.31;
    var dark = 0.0;
    // Stains: the inside a little darker, the rim clearly darker, like
    // a dried water mark. These stay put.
    let fine = fbm(at * 0.009 + seed * 2.1, 4);
    let s = fbm(at * 0.0022 + seed * 5.3, 5) + (fine - 0.5) * 0.22;
    dark = dark + smoothstep(0.58, 0.63, s) * 0.14 * stains * (0.5 + fine);
    dark = dark + (1.0 - smoothstep(0.0, 0.018, abs(s - 0.6))) * 0.2 * stains * (0.4 + fine);
    // Edges: the frame's border is dirtier, unevenly.
    let inside = min(min(at.x, full.x - at.x), min(at.y, full.y - at.y));
    let reach = 40.0 + 190.0 * fbm(at * 0.004 + seed * 8.0, 3);
    dark = dark + (1.0 - smoothstep(0.0, reach, inside)) * 0.6 * fx.b.z * fbm(at * 0.02 + seed * 9.0, 3);
    // Specks: dark dust and lint, new every few frames.
    dark = dark + grime_dust(at, 37.0, 2.4, 0.06 * count * fx.b.w, sd) * 0.8;
    dark = dark + grime_dust(turn(at, 0.5) + 200.0, 110.0, 8.0, 0.14 * count * fx.b.w, sd + 40.0) * 0.9;
    // Blotches: one frame in a few has a big ragged splotch.
    for (var i = 0; i < 2; i = i + 1) {
        let fi = f32(i);
        let h = hash22(vec2<f32>(fi * 3.3 + 1.0, sd));
        let h2 = hash22(vec2<f32>(fi * 7.1 + 5.0, sd + 3.0));
        if (h2.x > 0.22 * fx.c.x * count) {
            continue;
        }
        let q = at - h * full;
        let r = 18.0 + 60.0 * h2.y;
        let d = length(q * vec2<f32>(1.0, 0.6 + 0.8 * h.x)) + (fbm(q * 0.03 + fi * 9.0 + sd, 3) - 0.5) * r * 1.6;
        dark = dark + (1.0 - smoothstep(r * 0.7, r, d)) * 0.75;
    }
    return multiplied(c, mix(vec3<f32>(1.0), fx.c.yzw, clamp(dark * fx.a.x * 0.7, 0.0, 1.0)));
}
