// open, burns, light, sprocket | time, seed, colour
//
// The gate, the leak and the burns are all measured in shorter sides, so
// they look the same on a tall frame as on a wide one.
fn film_gate(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let pixel = 1.0 / min(fx.size.x, fx.size.y);
    let shape = frame_shape();
    let p = from_middle(uv);
    // Everything holds for a twelfth of a second, then jumps.
    let beat = floor(fx.b.x * 12.0 + 0.5);
    let lot = hash22(vec2<f32>(beat, fx.b.y + 0.37));

    // The shot is made smaller to fit its gate, a little to the right and
    // never quite still.
    let open = clamp(fx.a.x, 0.0, 1.0);
    let scale = mix(0.6, 0.95, open);
    let q = p - vec2<f32>(mix(0.02, 0.012, open), 0.0) * shape - (lot - vec2<f32>(0.5)) * 0.004;
    let rough = (fbm(p * 42.0 + lot * 71.0, 3) - 0.5) * 0.022;
    let edge = abs(q) - 0.5 * shape * scale;
    let gate = 1.0 - smoothstep(-pixel, pixel, max(edge.x, edge.y) + 0.006 + rough);
    let shot = fetch(clamp(q / shape / scale + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0)));
    // Black film round it, only where the picture was.
    var got = shot * gate;
    got.a = mix(c.a, shot.a, gate);

    let colour = emitter_colour(fx.b.z);
    let from_left = p.x + 0.5 * shape.x;
    var light = colour * 0.5 * fx.a.z * (1.0 - smoothstep(0.0, 0.42, from_left)) * (0.65 + 0.5 * lot.x);

    // The sprocket hole: the outline of a box with round corners.
    let hole = abs(vec2<f32>(from_left - 0.25, p.y)) - vec2<f32>(0.112, 0.075);
    let round_box = length(max(hole, vec2<f32>(0.0))) + min(max(hole.x, hole.y), 0.0) - 0.03;
    let line = 1.0 - smoothstep(0.0, 1.5 * pixel, abs(round_box) - max(0.0016, 0.5 * pixel));
    light = light + mix(colour, vec3<f32>(1.0, 0.8, 0.6), 0.75) * line * fx.a.w;

    // A burn is hottest at its heart: its colour at the rim, then the
    // next colours round the wheel, as red runs to orange and yellow.
    if (fx.a.y > 0.0) {
        let away = lot * vec2<f32>(97.0, 53.0) + vec2<f32>(fx.b.y * 0.71, 0.0);
        let heat = fbm(p * vec2<f32>(1.6, 4.4) + away, 4) + (fbm(p * 14.0 + away, 3) - 0.5) * 0.2;
        let from_heat = mix(0.8, 0.42, clamp(fx.a.y, 0.0, 1.0));
        let red = smoothstep(from_heat, from_heat + 0.08, heat);
        let hot = smoothstep(from_heat + 0.07, from_heat + 0.17, heat);
        let white = smoothstep(from_heat + 0.16, from_heat + 0.26, heat);
        light = max(light, colour * red + colour.brg * 0.62 * hot + colour.gbr * 0.5 * white);
    }
    return screened(got, light);
}
