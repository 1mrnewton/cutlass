// How far `p` is outside a rectangle `half` each way with corners rounded
// by `round`; negative inside.
fn rounded_box(p: vec2<f32>, half: vec2<f32>, round: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(round);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - round;
}

fn prints(uv: vec2<f32>) -> vec4<f32> {
    let count = min(u32(fx.a.x + 0.5), 4u);
    let input = fetch(uv);
    if (count == 0u) {
        return input;
    }
    let short = min(fx.size.x, fx.size.y);
    // Behind: a soft, pale copy of the picture.
    var back = input;
    if (fx.b.z > 0.0) {
        let reach = fx.b.z * short / fx.size;
        var sum = vec4<f32>(0.0);
        for (var k = 0; k < 48; k = k + 1) {
            let r = sqrt((f32(k) + 0.5) / 48.0);
            let turn = f32(k) * 2.3999632;
            sum = sum + fetch(uv + vec2<f32>(cos(turn), sin(turn)) * r * reach);
        }
        back = sum / 48.0;
    }
    var rgb = mix(straight(back), vec3<f32>(1.0), fx.b.w);
    let p = from_point(uv, vec2<f32>(0.0));
    let frame_half = fx.size / short * 0.5;
    let pixel = 1.0 / short;
    var places = array<vec2<f32>, 4>(
        vec2<f32>(0.02, -0.06),
        vec2<f32>(0.26, -0.1),
        vec2<f32>(-0.22, 0.1),
        vec2<f32>(0.1, 0.16),
    );
    var leans = array<f32, 4>(-1.0, 0.7, -0.45, 0.9);
    // Where each print flies in from, in shorter sides from its place,
    // and how far it is turned as it sets off.
    var starts = array<vec2<f32>, 4>(
        vec2<f32>(0.15, 1.3),
        vec2<f32>(1.5, 0.35),
        vec2<f32>(-1.5, -0.3),
        vec2<f32>(0.9, -1.3),
    );
    var spins = array<f32, 4>(-8.0, 28.0, -32.0, 20.0);
    let border = fx.b.y;
    // Back to front, each print over what is behind it.
    for (var i = 0u; i < count; i = i + 1u) {
        let flight = clamp(fx.c.x - 0.6 * f32(i), 0.0, 1.0);
        if (flight <= 0.0) {
            continue;
        }
        // Fast at first, slowing as it lands.
        let left = pow(1.0 - flight, 3.0);
        let half = frame_half * fx.a.y * (1.0 - 0.2 * f32(i)) * (1.0 + 0.15 * left);
        let turn = radians(fx.a.w + fx.b.x * leans[i] + spins[i] * left);
        let c = cos(turn);
        let s = sin(turn);
        let d = p - places[i] * fx.a.z - starts[i] * left;
        let local = vec2<f32>(c * d.x + s * d.y, -s * d.x + c * d.y);
        let edge = half + vec2<f32>(border);
        // A soft shadow below and to the right.
        let fall = d - vec2<f32>(0.01, 0.016);
        let shadow_local = vec2<f32>(c * fall.x + s * fall.y, -s * fall.x + c * fall.y);
        let shadow = 1.0 - smoothstep(-0.01, 0.05, rounded_box(shadow_local, edge, border * 0.4));
        rgb = rgb * (1.0 - shadow * 0.35);
        let card = 1.0 - smoothstep(-pixel, pixel, rounded_box(local, edge, border * 0.4));
        let photo = 1.0 - smoothstep(-pixel, pixel, rounded_box(local, half, border * 1.2));
        let picture = straight(fetch(local / half * 0.5 + vec2<f32>(0.5)));
        let face = mix(vec3<f32>(0.96, 0.96, 0.95), picture, photo);
        rgb = mix(rgb, face, card);
    }
    return premultiplied(rgb, max(input.a, back.a));
}
