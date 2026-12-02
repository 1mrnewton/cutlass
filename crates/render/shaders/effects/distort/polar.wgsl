// The picture wrapped round a point, or a round one unrolled. a: amount,
// mode, x, y. b: turn, repeat, mirror.
fn polar(uv: vec2<f32>) -> vec4<f32> {
    if (fx.a.x <= 0.0) {
        return fetch(uv);
    }
    let point = fx.a.zw;
    let reach = 0.5 * length(frame_shape());
    let turn = radians(fx.b.x);
    let repeat = max(fx.b.y, 1.0);
    var at = uv;
    if (fx.a.y < 0.5) {
        // Round: the angle about the point is across the picture, the
        // distance from it up the picture, its bottom edge at the point.
        let p = from_point(uv, point);
        var around = fract((atan2(p.x, -p.y) + turn) / TAU * repeat + 0.5);
        if (fx.b.z > 0.5) {
            around = 1.0 - abs(2.0 * around - 1.0);
        }
        at = vec2<f32>(around, 1.0 - clamp(length(p) / reach, 0.0, 1.0));
    } else {
        // Flat: across the picture is the way round, up it the distance.
        let a = (uv.x - 0.5) * TAU / repeat - turn;
        let r = (1.0 - uv.y) * reach;
        at = to_uv(vec2<f32>(sin(a), -cos(a)) * r, point);
    }
    return fetch(mix(uv, at, fx.a.x));
}
