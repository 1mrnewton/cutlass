// The distance to the nearest of a scatter of points: a field of cones
// with sharp valleys between them, which is what a crease is.
fn crumple_cones(p: vec2<f32>, sd: f32) -> f32 {
    let id = floor(p);
    var best = 9.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cl = id + vec2<f32>(f32(dx), f32(dy));
            best = min(best, length(p - cl - hash22(cl + sd)));
        }
    }
    return best;
}

// The height of crumpled paper at a point, already pushed about.
fn crumple_surface(w: vec2<f32>) -> f32 {
    let sd = fx.a.y * 7.3;
    return crumple_cones(w * 2.2, sd)
        + crumple_cones(turn(w, 0.7) * 5.1 + 9.0, sd + 5.0) * 0.38
        + crumple_cones(turn(w, -0.4) * 11.0 + 3.0, sd + 9.0) * 0.12;
}

// amount, seed, facets, base | light
fn crumple(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let at = uv * frame_shape() * fx.a.z * 1.6;
    // The cones are pushed about by slow clouds, so the creases are not
    // quite straight. The push hardly changes over the step the slope is
    // measured across, so it is worked out once.
    let sd = fx.a.y * 7.3;
    let p = at + (vec2<f32>(fbm(at * 0.7 + sd, 3), fbm(at * 0.7 + sd + 30.0, 3)) - 0.5) * 0.5;
    let e = 0.003;
    let h = crumple_surface(p);
    let slope = vec2<f32>(crumple_surface(p + vec2<f32>(e, 0.0)) - h, crumple_surface(p + vec2<f32>(0.0, e)) - h) / e;
    let lit = dot(slope, vec2<f32>(cos(fx.b.x), sin(fx.b.x)));
    // Soft, so a steep facet does not go black or white.
    let shade = lit / (1.0 + abs(lit) * 0.6) * 0.085 * fx.a.x;
    return multiplied(c, vec3<f32>(mix(1.0, fx.a.w, min(fx.a.x, 1.0)) + shade));
}
