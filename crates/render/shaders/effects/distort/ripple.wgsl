fn ripple(uv: vec2<f32>) -> vec4<f32> {
    let p = from_point(uv, vec2<f32>(0.0));
    let kind = u32(fx.a.w + 0.5);
    let wave = 6.2831853;
    var q = p;
    if (kind == 0u) {
        q.x = p.x + fx.a.x * sin(wave * (p.y / fx.a.y - fx.a.z));
    } else if (kind == 1u) {
        q.y = p.y + fx.a.x * sin(wave * (p.x / fx.a.y - fx.a.z));
    } else {
        let r = length(p);
        if (r > 0.0) {
            q = p + p / r * fx.a.x * sin(wave * (r / fx.a.y - fx.a.z));
        }
    }
    return fetch(to_uv(q, vec2<f32>(0.0)));
}
