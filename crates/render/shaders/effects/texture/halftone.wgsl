fn halftone(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let short = min(fx.size.x, fx.size.y);
    let cell = fx.a.x * short;
    if (cell < 2.0) {
        return c;
    }
    // A grid turned on its side, 45 degrees as printers turn theirs.
    let pixel = uv * fx.size;
    let k = cos(radians(fx.a.w));
    let j = sin(radians(fx.a.w));
    let turned = vec2<f32>(k * pixel.x - j * pixel.y, j * pixel.x + k * pixel.y);
    let middle_turned = (floor(turned / cell) + vec2<f32>(0.5)) * cell;
    let middle = vec2<f32>(k * middle_turned.x + j * middle_turned.y, -j * middle_turned.x + k * middle_turned.y);
    let sample = straight(fetch(middle / fx.size));
    let light = clamp((luma(sample) - 0.5) * fx.b.x + 0.5 + fx.b.y, 0.0, 1.0);
    let radius = sqrt(1.0 - light) * cell * 0.7;
    // Uneven inking pushes each dot's edge in or out a little.
    let wobble = (hash12(middle_turned / cell) - 0.5) * 0.12 * fx.b.z * cell;
    // A dot under a pixel wide fades out rather than leaving half a pixel.
    let dot_cover = (1.0 - smoothstep(radius - 0.75, radius + 0.75, length(turned - middle_turned) + wobble))
        * min(radius / 0.75, 1.0);
    let ink = mix(vec3<f32>(0.05), sample, fx.a.z);
    let printed = mix(vec3<f32>(0.97), ink, dot_cover);
    return premultiplied(mix(straight(c), printed, fx.a.y), c.a);
}
