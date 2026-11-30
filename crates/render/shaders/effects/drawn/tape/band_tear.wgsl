// amount, progress, time, seed | push, split, torn, hold | blocks
fn band_tear(uv: vec2<f32>) -> vec4<f32> {
    let amount = fx.a.x;
    if (amount <= 0.0) {
        return fetch(uv);
    }
    let seed = fx.a.w;
    let beat = floor(film_frame(fx.a.z) / max(fx.b.w, 1.0));
    // The burst: nothing at the ends, strongest in the middle, never
    // smooth.
    var swell = sin(PI * clamp(fx.a.y, 0.0, 1.0)) * amount;
    swell = swell * (0.55 + 0.45 * hash12(vec2<f32>(beat, seed * 3.0)));
    // Bands of uneven height: most stay still, a few tear.
    let rows = mix(6.0, 26.0, hash12(vec2<f32>(beat * 1.3, seed)));
    let band = floor(uv.y * rows + hash12(vec2<f32>(beat, seed + 5.0)) * 3.0);
    var shove = 0.0;
    if (hash12(vec2<f32>(band * 3.7, beat * 1.9 + seed)) < fx.b.z) {
        shove = (hash12(vec2<f32>(band, beat + seed * 7.0)) - 0.5) * 2.0;
    }
    // Small blocks that jump, on top of the bands.
    let cell = floor(uv * vec2<f32>(24.0, 14.0));
    if (hash12(cell + beat * 5.3 + seed) < 0.06 * fx.c.x) {
        shove = shove + (hash12(cell * 1.3 + beat) - 0.5) * 1.2;
    }
    // Film pixels to a share of the frame's width.
    let wide = 1080.0 * frame_shape().x;
    let base = shove * fx.b.x * swell / wide;
    let apart = fx.b.y * swell * (0.6 + 0.8 * hash12(vec2<f32>(beat, seed + 9.0))) / wide;
    let red = fetch(uv + vec2<f32>(base + apart, 0.0));
    let middle = fetch(uv + vec2<f32>(base, 0.0));
    let blue = fetch(uv + vec2<f32>(base - apart, 0.0));
    return vec4<f32>(red.r, middle.g, blue.b, max(middle.a, max(red.a, blue.a)));
}
