// amount, time, tail, laps | width, glow, colour
//
// `other` is the subject's middle. The line is the outline block's; the
// light on it goes by the angle round that middle.
fn subject_trace(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let middle = textureSampleLevel(other, linear_sampler, vec2<f32>(0.5), 0.0);
    let from_it = from_middle(uv) - middle.xy;
    // How long ago the light passed here, in turns: 0 at its head.
    let place = fract(atan2(-from_it.x, from_it.y) / TAU + 1.0);
    let since = fract(fx.a.y - place);
    let passed = fx.a.y - since;
    // It sets off, and stops after its last lap, softly.
    var ran = smoothstep(0.0, 0.04, passed);
    if (fx.a.w >= 0.5) {
        ran = ran * (1.0 - smoothstep(round(fx.a.w) - 0.04, round(fx.a.w), passed));
    }
    let tail = clamp(fx.a.z, 0.02, 1.0);
    // The head swells over a small part of a turn and the tail fades to
    // nothing, so neither end is cut.
    let head = smoothstep(0.0, min(0.035, tail * 0.3), since);
    let lit = ran * head * pow(max(1.0 - since / tail, 0.0), 1.5);
    let here = subject_at(uv);
    if (lit <= 0.001 || here >= 0.999) {
        return c;
    }
    let one = 1.0 / min(fx.size.x, fx.size.y);
    let half_width = max(fx.b.x * 0.5, one);
    let glow_reach = 0.012 + 0.045 * fx.b.y;
    let reach = 2.0 * half_width + glow_reach;
    let d = (1.0 - subject_near(uv, reach)) * reach;
    let line = 1.0 - smoothstep(half_width - one, half_width + one, abs(d - half_width));
    let away = clamp((d - half_width) / glow_reach, 0.0, 1.0);
    let halo = pow(1.0 - away, 3.0) * step(half_width, d) * 0.6 * fx.b.y;
    // White hot just behind the head, the colour alone down the tail.
    let core = mix(emitter_colour(fx.b.z), vec3<f32>(1.0), line * (0.15 + 0.45 * lit));
    return glowed(c, core * (line * 1.3 + halo) * lit * fx.a.x * (1.0 - here));
}
