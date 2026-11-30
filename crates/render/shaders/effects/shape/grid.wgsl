fn grid(uv: vec2<f32>) -> vec4<f32> {
    let count = max(floor(fx.a.xy + vec2<f32>(0.5)), vec2<f32>(1.0));
    let local = fract(uv * count);
    // Each cell shows the middle of the frame at the cell's own shape.
    let cell = fx.size / count;
    let fill = max(cell.x / fx.size.x, cell.y / fx.size.y);
    let region = cell / (fill * fx.size) / max(fx.a.z, 1.0);
    return fetch(vec2<f32>(0.5) + (local - vec2<f32>(0.5)) * region);
}
