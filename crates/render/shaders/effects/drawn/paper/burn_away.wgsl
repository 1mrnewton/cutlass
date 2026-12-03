// progress, x, y, seed | rough, clear
fn burn_away(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let shape = frame_shape();
    let start = fx.a.yz * shape;
    let q = from_middle(uv) - start;
    let far = length(abs(start) + shape * 0.5);
    let fire = burn_matte(q, fx.a.x, fx.a.w, fx.b.x, far, 1.0 / min(fx.size.x, fx.size.y));
    let left = burn_scorch(c, fire) * (1.0 - fire.x);
    // What is burnt is clear, or black.
    return vec4<f32>(left.rgb, mix(c.a, left.a, fx.b.y));
}
