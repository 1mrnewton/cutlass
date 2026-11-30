
fn blend_straight(color: f32, alpha: f32) -> f32 {
    if (alpha <= 0.0) {
        return 0.0;
    }
    return clamp(color / alpha, 0.0, 1.0);
}

fn blend_screen(b: f32, s: f32) -> f32 {
    return b + s - b * s;
}

fn blend_hard_light(b: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return b * 2.0 * s;
    }
    return blend_screen(b, 2.0 * s - 1.0);
}

fn blend_soft_light(b: f32, s: f32) -> f32 {
    if (s <= 0.5) {
        return b - (1.0 - 2.0 * s) * b * (1.0 - b);
    }
    var lifted = sqrt(b);
    if (b <= 0.25) {
        lifted = ((16.0 * b - 12.0) * b + 4.0) * b;
    }
    return b + (2.0 * s - 1.0) * (lifted - b);
}

fn blend_channel(mode: u32, b: f32, s: f32) -> f32 {
    switch mode {
        case 1u: { return min(b, s); }
        case 2u: { return b * s; }
        case 3u: {
            if (b >= 1.0) { return 1.0; }
            if (s <= 0.0) { return 0.0; }
            return 1.0 - min((1.0 - b) / s, 1.0);
        }
        case 4u: { return max(b, s); }
        case 5u: { return blend_screen(b, s); }
        case 6u: {
            if (b <= 0.0) { return 0.0; }
            if (s >= 1.0) { return 1.0; }
            return min(b / (1.0 - s), 1.0);
        }
        case 7u: { return min(b + s, 1.0); }
        case 8u: { return blend_hard_light(s, b); }
        case 9u: { return blend_soft_light(b, s); }
        case 10u: { return blend_hard_light(b, s); }
        case 11u: { return abs(b - s); }
        case 12u: { return b + s - 2.0 * b * s; }
        default: { return s; }
    }
}

fn blend(mode: u32, source: vec4<f32>, backdrop: vec4<f32>) -> vec4<f32> {
    let alpha_s = source.a;
    let alpha_b = backdrop.a;
    let alpha = alpha_s + alpha_b * (1.0 - alpha_s);
    if (mode == 0u) {
        return vec4<f32>(source.rgb + backdrop.rgb * (1.0 - alpha_s), alpha);
    }
    var out = vec4<f32>(0.0, 0.0, 0.0, alpha);
    for (var channel = 0; channel < 3; channel = channel + 1) {
        let cs = source[channel];
        let cb = backdrop[channel];
        let mixed = blend_channel(mode, blend_straight(cb, alpha_b), blend_straight(cs, alpha_s));
        let value = cs * (1.0 - alpha_b) + cb * (1.0 - alpha_s) + alpha_s * alpha_b * mixed;
        out[channel] = clamp(value, 0.0, alpha);
    }
    return out;
}
