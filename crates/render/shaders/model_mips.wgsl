// The next smaller copy of a colour texture: each texel the mean of what it
// covers, in linear light. Colour counts as much as it shows, or the unseen
// colour of clear texels would creep in at the edges of a cut-out.

@group(0) @binding(0) var larger: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(larger));
    // An odd side does not halve evenly: a texel then covers two and a part.
    let step = vec2<f32>(size) / vec2<f32>(max(size / 2, vec2<i32>(1)));
    let start = floor(position.xy) * step;
    let end = start + step;
    var seen = vec3<f32>(0.0);
    var plain = vec3<f32>(0.0);
    var alpha = 0.0;
    var area = 0.0;
    for (var y = i32(start.y); y < min(i32(ceil(end.y)), size.y); y++) {
        let down = min(end.y, f32(y) + 1.0) - max(start.y, f32(y));
        for (var x = i32(start.x); x < min(i32(ceil(end.x)), size.x); x++) {
            let across = min(end.x, f32(x) + 1.0) - max(start.x, f32(x));
            let share = max(down, 0.0) * max(across, 0.0);
            let texel = textureLoad(larger, vec2<i32>(x, y), 0);
            seen += texel.rgb * texel.a * share;
            plain += texel.rgb * share;
            alpha += texel.a * share;
            area += share;
        }
    }
    let color = select(plain / max(area, 1e-6), seen / max(alpha, 1e-6), alpha > 1e-6);
    return vec4<f32>(color, alpha / max(area, 1e-6));
}
