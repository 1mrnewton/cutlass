fn rgb_split(uv: vec2<f32>) -> vec4<f32> {
    let shift = fx.a.xy;
    let red = fetch(uv + shift);
    let middle = fetch(uv);
    let blue = fetch(uv - shift);
    return vec4<f32>(red.r, middle.g, blue.b, max(middle.a, max(red.a, blue.a)));
}
