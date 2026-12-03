// amount, progress, time, seed | side, rough, flicker, red | green, blue
fn burn(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = fx.a.x;
    if (amount <= 0.0) {
        return c;
    }
    let progress = fx.a.y;
    let time = fx.a.z;
    let seed = fx.a.w;
    let rough = fx.b.y;
    let flicker = fx.b.z;
    let tint = vec3<f32>(fx.b.w, fx.c.x, fx.c.y);
    let frame = film_frame(time);
    // The film slips in the gate a little on every frame.
    let jump = (hash22(vec2<f32>(frame * 1.7, seed * 3.3)) - 0.5) * 0.05 * flicker;
    let p = from_middle(uv) + jump;
    let dir = side_way(fx.b.x, seed, 8.1);
    // +1 at the edge the light comes in by, -1 at the far edge.
    var s = dot(p, dir) / edge_reach(dir);
    s = s + (fbm3(vec3<f32>(p * 1.5 + seed * 3.0, time * 0.9), 4) - 0.5) * 1.7 * rough;
    s = s + (fbm3(vec3<f32>(p * 5.5 + seed, time * 1.6), 3) - 0.5) * 0.4 * rough;
    // The front of the light crosses in the first half, its back in the
    // second: in the middle the whole frame is lit.
    let front = mix(2.1, -2.1, smoothstep(0.0, 0.5, progress));
    let back = mix(2.1, -2.1, smoothstep(0.5, 1.0, progress));
    let heat = min(s - front, back - s);
    var e = pow(smoothstep(-1.15, 0.8, heat), 3.4) * 40.0;
    // Hot spots that boil.
    e = e * (0.55 + 0.95 * fbm3(vec3<f32>(p * 2.6 - seed, time * 2.2), 3));
    e = e * amount * (1.0 + (hash12(vec2<f32>(frame, seed * 5.1)) - 0.5) * 2.0 * flicker);
    let light = vec3<f32>(1.0) - exp(-e * tint);
    // Nothing is drawn before the light arrives or after it has left.
    let lit = step(0.0001, progress) * step(progress, 0.9999);
    return screened(c, (light + vec3<f32>(dither(uv, time))) * lit);
}
