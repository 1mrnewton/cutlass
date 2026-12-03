// How much of a colour in light spreads as glow: the part of its
// brightest channel above `threshold`, eased in over `knee` either side
// of it, the colour's hue kept.
fn bright_part(c: vec4<f32>, threshold: f32, knee: f32) -> vec4<f32> {
    let top = max(c.r, max(c.g, c.b));
    let soft = clamp(top - threshold + knee, 0.0, 2.0 * knee);
    let eased = soft * soft / (4.0 * knee + 0.00001);
    let over = max(eased, top - threshold);
    return vec4<f32>(c.rgb * (over / max(top, 0.00001)), 0.0);
}

// The glow's first picture: the picture's bright part, `fx.code.y` times
// smaller, each of four samples thresholded before they are averaged so a
// lone bright pixel does not flicker as it moves.
fn glow_bright(uv: vec2<f32>) -> vec4<f32> {
    let step = 0.25 * f32(fx.code.y) / vec2<f32>(textureDimensions(source));
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let corner = vec2<f32>(f32(k & 1u), f32(k >> 1u)) * 2.0 - vec2<f32>(1.0);
        sum = sum + bright_part(fetch(uv + corner * step), fx.a.x, fx.a.y);
    }
    return sum * 0.25;
}

// One level of the glow on its way back up: the coarser levels, brought
// up and weighed by `fx.a.y`, and this level's own, weighed by `fx.a.x`.
fn glow_up(uv: vec2<f32>) -> vec4<f32> {
    return bspline(source, uv) * fx.a.y + textureSampleLevel(other, linear_sampler, uv, 0.0) * fx.a.x;
}

// The glow laid over the picture: its levels, brought up to size, scaled
// by `fx.a.x` and tinted by `fx.a.yzw`. Light is added, past the
// picture's edge too; nothing is clipped until the picture leaves the
// chain.
fn glow_add(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let glow = bspline(other, uv).rgb * fx.a.x * fx.a.yzw;
    return vec4<f32>(c.rgb + glow, c.a);
}
