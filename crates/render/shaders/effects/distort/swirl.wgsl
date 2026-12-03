fn swirl(uv: vec2<f32>) -> vec4<f32> {
    let point = fx.a.zw;
    let p = from_point(uv, point);
    let r = length(p);
    let radius = max(fx.a.y, 0.0001);
    if (r >= radius) {
        return fetch(uv);
    }
    let falloff = 1.0 - r / radius;
    let turn = radians(fx.a.x) * falloff * falloff;
    let c = cos(turn);
    let s = sin(turn);
    return fetch(to_uv(vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y), point));
}
