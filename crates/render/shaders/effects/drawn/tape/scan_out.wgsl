// An old screen switched off: bright scan lines jump about while the
// picture bends and darkens, one line thickens across the middle, then a
// ring of light closes to nothing. a: progress, time, seed, bend. b: line,
// ring, black, colour.
fn scan_out(uv: vec2<f32>) -> vec4<f32> {
    let progress = fx.a.x;
    if (progress <= 0.0) {
        return fetch(uv);
    }
    let own = fetch(uv).a;
    if (progress >= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, own * fx.b.z);
    }
    let p = from_middle(uv);
    let far = length(frame_shape()) * 0.5;
    // The picture, gone by the time the ring opens.
    let k = clamp(progress / 0.6, 0.0, 1.0);
    let bent = 1.0 + 1.5 * fx.a.w * k * k * dot(p, p) / (far * far);
    let c = fetch((uv - vec2<f32>(0.5)) * bent + vec2<f32>(0.5));
    let shown = 1.0 - smoothstep(0.35, 1.0, k);
    let alpha = min(c.a, own);
    let under = vec4<f32>(c.rgb * shown * own, alpha * mix(shown, 1.0, fx.b.z));
    // The lines: new places fifteen times a second, then the middle.
    let ring_part = clamp((progress - 0.55) / 0.45, 0.0, 1.0);
    let beat = floor(fx.a.y * 15.0 + 0.01);
    let place = hash22(vec2<f32>(beat, fx.a.z * 3.1)) - vec2<f32>(0.5);
    let tall = frame_shape().y;
    let y = select(place.x * tall, 0.0, k > 0.7);
    let thick = fx.b.x * (0.004 + 0.1 * pow(k, 5.0));
    let fray = 0.55 + 0.45 * vnoise(vec2<f32>(p.x * 160.0, beat * 7.0 + p.y * 12.0));
    var light = scan_line(p.y - y, thick, fray);
    let second = scan_line(p.y - place.y * tall, thick * 0.4, fray) * step(k, 0.7) * step(0.3, hash12(vec2<f32>(beat, fx.a.z + 9.0)));
    light = light + second * 0.7;
    light = light * step(0.01, fx.b.x) * (1.0 - smoothstep(0.08, 0.3, ring_part));
    // The ring, white all round it at first.
    let reach = fx.b.y * (1.0 - ring_part) * (1.0 - ring_part) + 0.002;
    let off = length(p) - reach;
    let rim = off / (reach * 0.24);
    var ring = exp(-rim * rim);
    if (off > 0.0) {
        ring = max(ring, 0.6 * exp(-off / (reach * 1.3 + 0.01)));
    }
    ring = ring * smoothstep(0.0, 0.12, ring_part) * (1.0 - smoothstep(0.92, 1.0, ring_part)) * step(0.001, fx.b.y);
    let glow = clamp(light + ring, 0.0, 1.0) * own;
    let lit = glow * emitter_colour(fx.b.w);
    return vec4<f32>(under.rgb * (1.0 - glow) + lit, under.a * (1.0 - glow) + glow);
}

// A line of light `thick` tall, `off` away from it, as bright as `fray`
// inside, with a faint even glow round it.
fn scan_line(off: f32, thick: f32, fray: f32) -> f32 {
    let d = abs(off);
    return max(fray * (1.0 - smoothstep(thick * 0.35, thick * 0.6, d)), 0.3 * exp(-d / (thick * 1.2 + 0.004)));
}
