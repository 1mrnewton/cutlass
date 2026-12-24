// Pale or blurred panes that flick on over the picture, each leaving a thin
// shadow along its right and bottom edge for a while after it is gone.
// `other` is the picture blurred. a: amount, time, seed, count. b: size,
// bright, edge, blur.
fn light_panels(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = fx.a.x;
    if (amount <= 0.0 || c.a <= 0.0) {
        return c;
    }
    let shape = frame_shape();
    let at = uv * shape;
    let pixel = 1.0 / min(fx.size.x, fx.size.y);
    let soft = bspline(true, uv);
    let blurred = soft.rgb / max(soft.a, 0.001);
    let shift = vec2<f32>(fx.b.z);
    var rgb = c.rgb / c.a;
    for (var i = 0; i < 6; i = i + 1) {
        let slot = f32(i);
        if (slot + 0.5 > fx.a.w) {
            break;
        }
        // Each pane keeps its own time: lit for the first half of its
        // beat, its shadow staying nearly to the end.
        let clock = fx.a.y * 1.4 + slot * 0.53;
        let beat = floor(clock);
        let part = clock - beat;
        let key = vec2<f32>(slot * 3.1 + fx.a.z * 1.7, beat);
        let mood = hash22(key + vec2<f32>(11.0, 40.0));
        let grow = hash22(key + vec2<f32>(5.7, 80.0));
        // Some beats rest.
        if (mood.x > 0.85) {
            continue;
        }
        let size = min(vec2<f32>(mix(0.2, 0.55, grow.x), mix(0.25, 1.1, grow.y)) * fx.b.x, shape * 0.9);
        let q = at - hash22(key) * (shape - size);
        let pane = pane_cover(q, size, pixel);
        let shadow = pane_cover(q - shift, size, max(fx.b.z * 0.7, pixel)) * step(0.0001, fx.b.z);
        rgb = rgb * (1.0 - 0.9 * shadow * (1.0 - pane) * (1.0 - smoothstep(0.75, 1.0, part)) * amount);
        // It flickers once as it comes on.
        let lit = step(part, 0.5) * (1.0 - 0.6 * step(0.08, part) * step(part, 0.14));
        var glass = blurred * 2.4 + vec3<f32>(0.06);
        var solid = 0.95;
        if (mood.y > 0.45) {
            glass = vec3<f32>(0.86, 0.85, 0.77);
            solid = mix(0.45, 1.0, (mood.y - 0.45) / 0.55);
        }
        rgb = mix(rgb, glass * fx.b.y, clamp(pane * lit * solid * amount, 0.0, 1.0));
    }
    return vec4<f32>(rgb * c.a, c.a);
}

// How much of a box from 0 to `size` covers `q`, its edge `soft` wide.
fn pane_cover(q: vec2<f32>, size: vec2<f32>, soft: f32) -> f32 {
    let inside = min(q, size - q);
    return smoothstep(-soft * 0.5, soft * 0.5, min(inside.x, inside.y));
}
