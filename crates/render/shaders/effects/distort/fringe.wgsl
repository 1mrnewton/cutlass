fn fringe(uv: vec2<f32>) -> vec4<f32> {
    let centre = vec2<f32>(0.5) + fx.a.yz;
    let out = centre + (uv - centre) * (1.0 - fx.a.x);
    let inside = centre + (uv - centre) * (1.0 + fx.a.x);
    let middle = fetch(uv);
    let red = fetch(out);
    let blue = fetch(inside);
    return vec4<f32>(red.r, middle.g, blue.b, max(middle.a, max(red.a, blue.a)));
}
