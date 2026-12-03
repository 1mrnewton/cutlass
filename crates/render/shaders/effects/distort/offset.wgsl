// The picture slid, wrapping round. a: x, y in shares of the frame.
fn offset(uv: vec2<f32>) -> vec4<f32> {
    return fetch(fract(uv - fx.a.xy));
}
