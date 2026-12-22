// From the middle of the frame (or a point moved from it) to `uv`, in
// shorter sides; and back.
fn from_point(uv: vec2<f32>, point: vec2<f32>) -> vec2<f32> {
    return (uv - vec2<f32>(0.5) - point) * fx.size / min(fx.size.x, fx.size.y);
}

fn to_uv(p: vec2<f32>, point: vec2<f32>) -> vec2<f32> {
    return p * min(fx.size.x, fx.size.y) / fx.size + vec2<f32>(0.5) + point;
}

// How much of a light to lay over `rgb` when `spare` of it is held back
// from what is bright already: all of it at 0.
fn spared(rgb: vec3<f32>, spare: f32) -> f32 {
    return 1.0 - spare * luma(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
}

fn luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}
