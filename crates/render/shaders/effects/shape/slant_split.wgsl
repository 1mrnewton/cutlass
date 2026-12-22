// amount, angle, turn, width | dots, line, dark, split | colour
//
// A clear band across the middle between two lines. Outside it each of
// red, green and blue is a grid of dots, bigger where that colour is
// brighter and run together where it is full, on black.
fn slant_split(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = clamp(fx.a.x, 0.0, 1.0);
    if (amount <= 0.0) {
        return c;
    }
    let p = from_middle(uv);
    let pixel = 1.0 / min(fx.size.x, fx.size.y);
    let slant = radians(fx.a.y + fx.a.z);
    // How far outside the band, in shorter sides.
    let out = abs(p.x * cos(slant) + p.y * sin(slant)) - 0.5 * fx.a.w;
    var rgb = straight(c);
    let outside = clamp(out / pixel + 0.5, 0.0, 1.0);
    if (outside > 0.0) {
        // Never finer than three pixels, or the grid turns to noise.
        let cell = max(fx.b.x, 3.0 * pixel);
        let soft = max(1.2 * pixel / cell, 0.12);
        let r = length(fract(turn(p, 0.5236) / cell) - vec2<f32>(0.5));
        let apart = vec2<f32>(fx.b.w * min(fx.size.x, fx.size.y) / fx.size.x, 0.0);
        let light = vec3<f32>(straight(fetch(uv - apart)).r, rgb.g, straight(fetch(uv + apart)).b);
        let dark = clamp(fx.b.z, 0.0, 1.0);
        let full = smoothstep(vec3<f32>(0.6 * dark), vec3<f32>(0.9 + 0.1 * dark), light);
        // A corner of a cell is 0.71 from its middle: full light covers it.
        let dots = vec3<f32>(1.0) - smoothstep(vec3<f32>(-soft), vec3<f32>(0.0), vec3<f32>(r) - full * (0.72 + soft));
        rgb = mix(rgb, dots * smoothstep(vec3<f32>(0.0), vec3<f32>(0.08), full), outside);
    }
    let line = clamp((0.5 * fx.b.y - abs(out)) / pixel + 0.5, 0.0, 1.0) * step(0.5 * pixel, fx.b.y);
    rgb = mix(rgb, emitter_colour(fx.c.x), line);
    // Only on what the clip draws, so a clear canvas round it stays clear.
    return mix(c, premultiplied(rgb, c.a), amount);
}
