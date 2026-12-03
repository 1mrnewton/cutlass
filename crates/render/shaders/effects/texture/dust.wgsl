fn dust(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    var rgb = straight(c);
    let seed = u32(fx.a.z);
    let p = from_point(uv, vec2<f32>(0.0)) + vec2<f32>(4.0);
    let room = max(fx.a.w, 0.001);
    let cell = floor(p / room);
    let cx = u32(cell.x);
    let cy = u32(cell.y);
    if (rand(cx, cy, seed) < fx.a.x * 0.35) {
        let middle = (cell + vec2<f32>(rand(cx, cy, seed + 1u), rand(cx, cy, seed + 2u))) * room;
        let radius = room * (0.08 + 0.25 * rand(cx, cy, seed + 3u));
        let speck = 1.0 - smoothstep(radius * 0.6, radius, length(p - middle));
        let light = rand(cx, cy, seed + 4u) < 0.3;
        if (light) {
            rgb = mix(rgb, vec3<f32>(0.95), speck * 0.8);
        } else {
            rgb = mix(rgb, vec3<f32>(0.05), speck * 0.85);
        }
    }
    for (var k = 0u; k < 3u; k = k + 1u) {
        if (rand(k, 7u, seed) < fx.a.y) {
            let x = rand(k, 8u, seed) + 0.01 * sin(uv.y * 9.0 + f32(k));
            let width = 1.2 / fx.size.x;
            let line = 1.0 - smoothstep(0.0, width, abs(uv.x - x));
            rgb = mix(rgb, vec3<f32>(0.1), line * 0.6);
        }
    }
    return premultiplied(rgb, c.a);
}
