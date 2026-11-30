// One depth of rain: thin columns, drops repeating down each.
fn rain_streaks(p: vec2<f32>, columns: f32, len: f32, sd: f32, speed: f32, density: f32) -> f32 {
    let t = fx.a.y;
    let q = vec2<f32>(p.x + p.y * fx.b.y, p.y);
    let col = floor(q.x * columns);
    let h = hash12(vec2<f32>(col, sd * 7.7));
    if (h > density) {
        return 0.0;
    }
    let h2 = hash12(vec2<f32>(col * 1.9 + 4.0, sd * 3.3));
    // Across the column: a thin line at a random place in it.
    // A line thinner than a pixel is drawn a pixel wide and fainter.
    let x = fract(q.x * columns) - (0.2 + 0.6 * h2);
    let wide = max(0.07, columns / min(fx.size.x, fx.size.y) * 0.8);
    let line = (1.0 - smoothstep(0.0, wide, abs(x))) * 0.07 / wide;
    // Down the column: each drop is bright at its head and fades up
    // its tail.
    let gap = len * (2.5 + 4.0 * h);
    let y = fract((q.y - t * speed * (0.8 + 0.4 * h2)) / gap + h * 13.0) * gap;
    let drop = smoothstep(0.0, len, y) * (1.0 - smoothstep(len, len * 1.08, y));
    return line * drop * (0.5 + 0.5 * h2);
}

// amount, time, seed, count | fall, slant, red, green | blue
fn rain(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let seed = fx.a.z;
    let count = fx.a.w;
    let fall = fx.b.x;
    let p = from_middle(uv);
    var v = rain_streaks(p, 150.0, 0.05, seed, fall * 0.6, 0.55 * count) * 0.35;
    v = v + rain_streaks(p, 90.0, 0.09, seed + 5.0, fall, 0.5 * count) * 0.45;
    v = v + rain_streaks(p, 45.0, 0.17, seed + 11.0, fall * 1.6, 0.4 * count) * 0.3;
    return screened(c, vec3<f32>(fx.b.z, fx.b.w, fx.c.x) * v * fx.a.x);
}
