// amount, time, seed, wobble | tracking, switching, scan, snow
fn tape(uv: vec2<f32>) -> vec4<f32> {
    let amount = fx.a.x;
    if (amount <= 0.0) {
        return fetch(uv);
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let scan = fx.b.z;
    let snow = fx.b.w;
    let frame = film_frame(t);
    let at = film_at(uv);
    // Tape lines are two film pixels tall.
    let row = floor(at.y / 2.0);
    // The tracking band rolls up the frame about once every nine
    // seconds; the bottom strip tears where the heads switch.
    let band_y = fract(0.85 - t * 0.11 + seed * 0.37);
    let off = (uv.y - band_y) / 0.03;
    let band = exp(-off * off) * fx.b.x;
    let strip = step(0.977, uv.y) * fx.b.y;
    // How far this line is shoved sideways, in film pixels: lines
    // jitter, the picture bends, the band and the strip tear.
    var shove = fx.a.w * ((hash12(vec2<f32>(row, frame + seed)) - 0.5) * 1.6
        + sin(uv.y * 9.0 + t * 2.3) * 2.0 * vnoise(vec2<f32>(t * 0.7, seed)));
    shove = shove + band * (hash12(vec2<f32>(row * 1.3, frame * 1.7 + seed)) - 0.25) * 46.0;
    shove = shove + strip * (22.0 + 34.0 * hash12(vec2<f32>(row, frame * 2.1 + seed)));
    let c = fetch(uv + vec2<f32>(shove * amount / (1080.0 * frame_shape().x), 0.0));
    // Scan lines and a rolling shade. A frame too small to hold a line
    // every four pixels gets the shade without the lines.
    let fits = clamp(min(fx.size.x, fx.size.y) / 540.0 - 0.5, 0.0, 1.0);
    let line = mix(0.5, 0.5 + 0.5 * cos(at.y * PI * 0.5), fits);
    var shade = 1.0 - scan * 0.2 * line;
    shade = shade * (1.0 - 0.05 * scan * (0.5 + 0.5 * sin(uv.y * 5.0 - t * 1.7)));
    shade = shade * (1.0 - 0.25 * band);
    // Static: dropouts (a white dash with a tail), and snow in the
    // band and the strip.
    var v = 0.0;
    let h = hash22(vec2<f32>(floor(at.x / 90.0), row) + vec2<f32>(frame * 3.1, seed));
    if (h.x > 1.0 - 0.0016 * snow) {
        v = v + (1.0 - fract(at.x / 90.0)) * (0.5 + 0.5 * h.y);
    }
    let grit = hash12(vec2<f32>(floor(at.x / 2.0), row) + frame * 7.7);
    v = v + band * step(0.55, grit) * 0.7 * snow;
    v = v + strip * step(0.45, grit) * 0.55 * snow;
    let shaded = multiplied(c, vec3<f32>(mix(1.0, shade, min(amount, 1.0))));
    return screened(shaded, vec3<f32>(v * min(amount, 1.0)));
}
