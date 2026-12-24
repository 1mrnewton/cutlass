// The noises a picture that comes apart is carried by, drawn once at a
// smaller size and then only read: red and green are a flow, about -0.5
// to 0.5, blue the noise its front is ragged by, and alpha the noise whose
// middle level is its threads. a: shapes a shorter side of the flow, of
// the front and of the threads, then how far the flow has changed. b.x:
// the seed.
fn drift_map(uv: vec2<f32>) -> vec4<f32> {
    let p = from_middle(uv);
    let away = hash22(vec2<f32>(fx.b.x, 3.17)) * 61.0;
    let q = p * fx.a.x + away;
    let moved = vec2<f32>(fx.a.w, -fx.a.w);
    return vec4<f32>(
        fbm(q + moved, 4) - 0.5,
        fbm(q + vec2<f32>(23.0, 31.0) - moved, 4) - 0.5,
        fbm(p * fx.a.y + away + vec2<f32>(4.0), 4),
        fbm(p * fx.a.z + away + vec2<f32>(8.0), 4),
    );
}

// How lit a thread is where its noise, of `shapes` a shorter side, is `n`:
// a thin line at the middle level with a soft light round it. A line
// thinner than a pixel is drawn a pixel wide and fainter, so a small
// picture is no brighter than a large one.
fn thread(n: f32, shapes: f32) -> f32 {
    let off = abs(n - 0.5) / 0.007;
    let wide = max(1.0, 160.0 * shapes / min(fx.size.x, fx.size.y));
    return exp(-off * off / (wide * wide)) / wide + 0.1 * exp(-off * 0.25);
}
