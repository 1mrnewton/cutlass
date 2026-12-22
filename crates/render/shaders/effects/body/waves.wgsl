// The subject's cover, the average of the pixels round `uv` this smaller
// picture stands for. The blur after it makes the edge soft.
fn subject_soft(uv: vec2<f32>) -> vec4<f32> {
    let off = 0.25 / fx.size;
    let s = subject_at(uv + off) + subject_at(uv - off)
        + subject_at(uv + vec2<f32>(off.x, -off.y)) + subject_at(uv + vec2<f32>(-off.x, off.y));
    return vec4<f32>(s * 0.25);
}

// amount, height, strands, time | seed, colour
//
// `other` is the subject with a soft edge. Where it passes one level is a
// closed line round the subject; reading it at a place pushed about by
// noise that climbs bends that line into curls. Each strand is one line,
// with its own noise and its own level, a little higher than the last.
fn subject_waves(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let here = subject_at(uv);
    if (here >= 0.999) {
        return c;
    }
    let height = fx.a.y;
    let strands = i32(clamp(round(fx.a.z), 1.0, 5.0));
    let t = fx.a.w;
    let p = from_middle(uv);
    let axis = short_uv();
    let away = hash22(vec2<f32>(fx.b.x, 5.3)) * 53.0;
    let short = min(fx.size.x, fx.size.y);
    // The soft edge falls from 1 to 0 over about 0.04 shorter sides, so
    // this much of it is a line a hair wide, or a pixel if that is more.
    let wide = clamp(34.0 / short, 0.05, 0.2);
    let thin = sqrt(0.05 / wide);
    // Taller curls are wider too, or they would fold over and break up.
    let slack = pow(0.1 / max(height, 0.05), 0.75);
    var light = 0.0;
    for (var k = 0; k < strands; k = k + 1) {
        let f = f32(k);
        let q = p * (7.0 + 2.5 * f) * slack + away + vec2<f32>(f * 7.3, t * (1.5 + 0.35 * f) + f * 3.1);
        let bend = vec2<f32>(fbm(q, 3), fbm(q + vec2<f32>(19.7, 11.3), 3)) - vec2<f32>(0.5);
        // Read from below, so the strand stands higher than the edge.
        let at = p + bend * height * (1.0 + 0.35 * f) + vec2<f32>(0.0, height * (0.18 + 0.14 * f));
        let v = textureSampleLevel(other, linear_sampler, clamp(at * axis + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
        let off = abs(v - 0.3 + 0.05 * f);
        // Nothing where the soft edge has run out.
        light = light + (exp(-off * off / (wide * wide)) * thin + 0.22 * exp(-off / 0.09))
            * smoothstep(0.0, 0.12, v);
    }
    let tint = emitter_colour(fx.b.y);
    let hot = vec3<f32>(1.0) * pow(max(light - 0.75, 0.0), 2.0) * 0.2;
    return glowed(c, (tint * light + hot) * fx.a.x * (1.0 - here));
}
