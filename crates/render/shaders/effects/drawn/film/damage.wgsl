// Dust in one grid: `cell` is the cell size and `big` the largest
// radius, both in film pixels. `rag` is how ragged the bits are and
// `rare` how few of them are big.
fn film_dust(at: vec2<f32>, cell: f32, big: f32, density: f32, sd: f32, clumps: f32, size: f32) -> f32 {
    let g = at / cell;
    let id = floor(g);
    // Patches: some parts of the frame are dirtier than others. A patch
    // is many cells wide, so it is worked out once here, not for each
    // neighbour.
    let dirtier = mix(1.0, smoothstep(0.35, 0.75, fbm(id * cell * 0.0035 + sd * 0.37, 3)) * 2.2, clumps);
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cl = id + vec2<f32>(f32(dx), f32(dy));
            if (hash12(cl * 1.7 + sd * 3.1) > min(density * dirtier, 0.4)) {
                continue;
            }
            let h = hash22(cl + sd * 17.3);
            let h2 = hash22(cl * 2.3 + sd * 5.9 + 11.0);
            // Anywhere in its cell, so no rows or columns show.
            var q = (g - cl - h) * cell;
            // Most bits are tiny, a few are big.
            let r = mix(0.55, big, pow(h2.x, 5.0)) * size;
            // Ragged: the edge is pushed in and out, and the bit is
            // squashed a random way.
            q = turn(q, h2.y * TAU) * vec2<f32>(1.0, 0.55 + 0.9 * h.x);
            let rag = (vnoise(q * 0.9 / size + cl * 7.0) - 0.5) * r * 1.1;
            let d = length(q) + rag;
            sum = sum + (1.0 - smoothstep(r - 0.7, r + 0.5, d)) * (0.45 + 0.55 * h2.y);
        }
    }
    return sum;
}

// A hair or a nick: a thin line `len` long through `mid`, lying at
// `angle`, bent by `curl`.
fn film_fibre(at: vec2<f32>, mid: vec2<f32>, angle: f32, len: f32, thick: f32, curl: f32, sd: f32) -> f32 {
    let q = turn(at - mid, -angle);
    let along = q.x / (len * 0.5);
    if (abs(along) > 1.0) {
        return 0.0;
    }
    // The bend: a bow plus a wriggle, both scaled by the hair's length.
    let bend = curl * len * (0.22 * (along * along - 0.4) * sin(sd * 9.0)
        + 0.09 * sin(along * (2.5 + 4.0 * fract(sd * 3.7)) + sd * 20.0));
    let d = abs(q.y - bend);
    // Thinner towards the ends.
    let w = thick * (1.0 - 0.6 * along * along);
    return 1.0 - smoothstep(w - 0.5, w + 0.5, d);
}

// amount, time, seed, count | hold, specks, hairs, scratches | lines,
// clumps, size
fn film_damage(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let count = fx.a.w;
    let clumps = fx.c.y;
    let size = fx.c.z;
    let frame = film_frame(t);
    let beat = floor(frame / max(fx.b.x, 1.0));
    let at = film_at(uv);
    let full = frame_shape() * 1080.0;
    let sd = seed * 13.7 + beat * 7.31;
    var v = 0.0;
    // Specks: a fine layer of pin-points, laid twice with the second
    // turned so its grid cannot be seen, and a coarse layer of lint.
    if (fx.b.y > 0.0) {
        let dust = count * fx.b.y;
        v = v + film_dust(at, 31.0 * size, 2.2, 0.09 * dust, sd, clumps, size) * 0.9;
        v = v + film_dust(turn(at, 0.63) + 300.0, 23.0 * size, 2.0, 0.07 * dust, sd + 80.0, clumps, size) * 0.9;
        v = v + film_dust(turn(at, -0.31), 95.0 * size, 7.0, 0.17 * dust, sd + 40.0, clumps, size);
    }
    // Hairs and nicks: a handful a frame, each somewhere new.
    let hairs = i32(clamp(7.0 * count * fx.b.z, 0.0, 24.0));
    for (var i = 0; i < hairs; i = i + 1) {
        let fi = f32(i);
        let h = hash22(vec2<f32>(fi * 3.3 + 1.0, sd));
        let h2 = hash22(vec2<f32>(fi * 7.1 + 5.0, sd + 3.0));
        let len = mix(25.0, 150.0, h2.x * h2.x) * size;
        v = v + film_fibre(at, h * full, h2.y * TAU, len, 0.8 * size, 1.0 + 1.5 * h.x, sd + fi) * (0.4 + 0.5 * h.y);
    }
    let nicks = i32(clamp(6.0 * count * fx.b.w, 0.0, 24.0));
    for (var i = 0; i < nicks; i = i + 1) {
        let fi = f32(i);
        let h = hash22(vec2<f32>(fi * 4.7 + 9.0, sd + 21.0));
        let h2 = hash22(vec2<f32>(fi * 2.9 + 2.0, sd + 27.0));
        let len = mix(12.0, 70.0, h2.x * h2.x) * size;
        v = v + film_fibre(at, h * full, h2.y * TAU, len, (0.9 + 1.3 * h.x * h.x) * size, 0.0, sd + fi) * (0.6 + 0.4 * h.y);
    }
    // Lines: scratches down the reel. Each keeps its place for a second
    // or two, shivers from frame to frame, breaks up along its length
    // and comes and goes.
    if (fx.c.x > 0.0) {
        for (var i = 0; i < 4; i = i + 1) {
            let fi = f32(i);
            let lasts = 1.0 + 1.5 * hash12(vec2<f32>(fi, seed * 3.0));
            let turn_no = floor(t / lasts + fi * 0.37);
            let h = hash22(vec2<f32>(fi * 5.9 + turn_no * 1.3, seed * 2.3 + turn_no));
            if (h.y > 0.45 * fx.c.x * count) {
                continue;
            }
            let x = h.x * full.x + (hash12(vec2<f32>(frame, fi + seed)) - 0.5) * 2.0
                + (vnoise(vec2<f32>(at.y * 0.004, fi + turn_no)) - 0.5) * 6.0;
            let broken = smoothstep(0.3, 0.6, vnoise(vec2<f32>(at.y * 0.012 + frame * 3.0, fi * 9.0 + seed)));
            let flick = 0.35 + 0.65 * hash12(vec2<f32>(frame * 1.7, fi * 3.0 + seed));
            v = v + (1.0 - smoothstep(0.3 * size, 1.1 * size, abs(at.x - x))) * broken * flick * 0.45;
        }
    }
    return screened(c, vec3<f32>(v * fx.a.x));
}
