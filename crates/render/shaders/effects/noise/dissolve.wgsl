// The picture eaten away along a noise front. a: progress, soft, kind,
// size. b: detail, time, seed, x. c: y, stretch, angle, edge. d: red,
// green, blue. code.y 2 uncovers nothing; otherwise `other` is the
// picture uncovered, 1 when it holds encoded values.
fn dissolve(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.x;
    if (progress <= 0.0) {
        return c;
    }
    let soft = max(fx.a.y, 0.0005);
    let edge = fx.c.w;
    let n = noise_grey(uv, fx.a.z, fx.a.w, fx.b.x, fx.b.y, fx.b.z, vec2<f32>(fx.b.w, fx.c.x), fx.c.y, fx.c.z);
    // At 0 the front is below every value, so nothing is gone; at 1 the
    // front and its rim are past every value, so all of it is.
    let front = progress * (1.0 + 2.0 * soft + edge) - soft;
    let gone = smoothstep(n - soft, n + soft, front);
    var behind = vec4<f32>(0.0);
    if (fx.code.y != 2u) {
        behind = textureSampleLevel(other, linear_sampler, uv, 0.0);
        if (fx.code.y == 0u) {
            behind = encoded_of(behind);
        }
    }
    var out = mix(c, behind, gone);
    if (edge > 0.0) {
        // Light on what the front reaches next, brightest at the front.
        let ahead = clamp((front + edge - n) / edge, 0.0, 1.0);
        let rim = ahead * ahead * (1.0 - gone);
        let colour = vec3<f32>(fx.d.x, fx.d.y, fx.d.z) * rim * c.a;
        out = vec4<f32>(out.rgb + colour, out.a);
    }
    return out;
}
