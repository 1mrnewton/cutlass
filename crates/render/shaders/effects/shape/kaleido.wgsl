fn kaleido(uv: vec2<f32>) -> vec4<f32> {
    let count = floor(fx.a.x + 0.5);
    if (count < 2.0) {
        return fetch(uv);
    }
    let point = fx.a.zw;
    let p = from_point(uv, point);
    let turn = radians(fx.a.y);
    let wedge = 6.2831853 / count;
    var angle = atan2(p.y, p.x) - turn;
    angle = angle - floor(angle / wedge) * wedge;
    if (angle > wedge * 0.5) {
        angle = wedge - angle;
    }
    angle = angle + turn;
    let r = length(p);
    return fetch(to_uv(vec2<f32>(cos(angle), sin(angle)) * r, point));
}
