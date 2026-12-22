// amount, time, seed, side | second, red, green, blue | red2, green2, blue2,
// spare
fn leak(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = fx.a.x;
    if (amount <= 0.0) {
        return c;
    }
    let time = fx.a.y;
    let seed = fx.a.z;
    let tint = fx.b.yzw;
    let second_tint = fx.c.xyz;
    let p = from_middle(uv);
    let dir = side_way(fx.a.w, seed, 3.1);
    let along = vec2<f32>(-dir.y, dir.x);
    let reach = edge_reach(dir);
    var warm = 0.0;
    var pink = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let fi = f32(i);
        let r = hash22(vec2<f32>(fi * 13.7 + 1.0, seed * 5.3 + 1.0));
        let r2 = hash22(vec2<f32>(fi * 3.1 + 40.0, seed * 9.1 + 2.0));
        let tt = time * (0.22 + 0.3 * r2.x) + r.x * 10.0;
        // Each light sits near the edge, slides along it and leans in
        // and out of the frame.
        let lean = 0.95 + 0.5 * (vnoise(vec2<f32>(tt, fi * 7.0 + seed)) - 0.5);
        let slide = (r.y - 0.5) * 1.3 + (vnoise(vec2<f32>(tt * 0.8 + 50.0, fi + seed)) - 0.5) * 0.9;
        let q = p - (dir * reach * lean + along * slide);
        // Long along the edge, shorter into the picture.
        let da = dot(q, along) / (0.45 + 0.5 * r2.y);
        let dd = dot(q, dir) / (0.26 + 0.34 * r.x);
        let blob = exp(-(da * da + dd * dd));
        let breath = 0.5 + 0.5 * vnoise(vec2<f32>(tt * 1.9 + 9.0, fi * 3.0));
        if (i < 3) {
            warm = warm + blob * breath;
        } else {
            pink = pink + blob * breath;
        }
    }
    // Soft streaks along the edge, slowly changing.
    let cloud = fbm3(vec3<f32>(dot(p, along) * 0.9, dot(p, dir) * 2.4, time * 0.25) + vec3<f32>(seed), 3);
    let k = amount * (0.4 + 1.2 * cloud);
    // Faint light is the tint; stronger light lets the other colours
    // through too, to yellow and then white, as over-exposed film does.
    let a = vec3<f32>(1.0) - exp(-warm * k * 2.4 * tint);
    let b = vec3<f32>(1.0) - exp(-pink * k * 1.7 * fx.b.x * second_tint);
    let light = vec3<f32>(1.0) - (vec3<f32>(1.0) - a) * (vec3<f32>(1.0) - b);
    if (fx.c.w > 0.0) {
        return screened(c, light * spared(straight(c), fx.c.w));
    }
    return screened(c, light + vec3<f32>(dither(uv, time)) * min(amount, 1.0));
}
