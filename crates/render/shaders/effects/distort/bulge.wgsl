fn bulge(uv: vec2<f32>) -> vec4<f32> {
    let point = fx.a.zw;
    let p = from_point(uv, point);
    let n = length(p) / max(fx.a.y, 0.0001);
    if (n >= 1.0) {
        return fetch(uv);
    }
    let pull = 1.0 - fx.a.x * (1.0 - n * n);
    return fetch(to_uv(p * pull, point));
}
