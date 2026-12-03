fn mirror(uv: vec2<f32>) -> vec4<f32> {
    var p = uv;
    let side = u32(fx.a.x);
    if (side == 0u && p.x > 0.5) {
        p.x = 1.0 - p.x;
    } else if (side == 1u && p.x < 0.5) {
        p.x = 1.0 - p.x;
    } else if (side == 2u && p.y > 0.5) {
        p.y = 1.0 - p.y;
    } else if (side == 3u && p.y < 0.5) {
        p.y = 1.0 - p.y;
    }
    return fetch(p);
}
