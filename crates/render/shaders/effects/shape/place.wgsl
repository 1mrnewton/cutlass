fn place(uv: vec2<f32>) -> vec4<f32> {
    let short = min(fx.size.x, fx.size.y);
    // Behind the card: clear, or a soft, dim copy of the picture.
    var behind = vec4<f32>(0.0);
    if (fx.c.y > 0.0) {
        let reach = fx.c.y * short / fx.size;
        var sum = vec4<f32>(0.0);
        for (var k = 0; k < 48; k = k + 1) {
            let r = sqrt((f32(k) + 0.5) / 48.0);
            let turn = f32(k) * 2.3999632;
            sum = sum + fetch(uv + vec2<f32>(cos(turn), sin(turn)) * r * reach);
        }
        behind = sum / 48.0;
        behind = vec4<f32>(behind.rgb * (1.0 - fx.c.z), behind.a);
    }
    // Pixels from the placed middle, turned back and scaled back.
    let d = (uv - vec2<f32>(0.5) - fx.a.yz) * fx.size;
    let turn = radians(-fx.a.w);
    let r = vec2<f32>(d.x * cos(turn) - d.y * sin(turn), d.x * sin(turn) + d.y * cos(turn));
    let scale = fx.a.x * fx.b.xy;
    if (scale.x <= 0.0001 || scale.y <= 0.0001) {
        return behind;
    }
    let back = r / scale / fx.size + vec2<f32>(0.5);
    let edge = fx.b.w * short * fx.a.x;
    let foot = fx.c.x * short * fx.a.x;
    if (edge <= 0.0 && foot <= 0.0 && fx.c.w <= 0.0 && fx.d.x <= 0.0) {
        if (any(back < vec2<f32>(0.0)) || any(back > vec2<f32>(1.0))) {
            return behind;
        }
        let card = fetch(back) * fx.b.z;
        return card + behind * (1.0 - card.a);
    }
    // A print: the picture on white paper, the bottom edge `foot` deeper.
    let half = scale * fx.size * 0.5;
    let paper_middle = vec2<f32>(0.0, foot * 0.5);
    let paper_half = half + vec2<f32>(edge, edge + foot * 0.5);
    if (fx.c.w > 0.0) {
        // A soft shadow below and to the right, as light from above left
        // casts it.
        let soft = max(fx.c.w * short * fx.a.x, 1.0);
        let fall = vec2<f32>(0.3, 0.6) * soft;
        let distance = rounded_box(r - paper_middle - fall, paper_half, 0.0);
        let shade = (1.0 - smoothstep(-soft, soft, distance)) * 0.45 * fx.b.z;
        behind = vec4<f32>(behind.rgb * (1.0 - shade), shade + behind.a * (1.0 - shade));
    }
    var paper_edge = rounded_box(r - paper_middle, paper_half, 0.0);
    if (fx.d.x > 0.0) {
        // A torn edge: a big slow wander, a middle wobble and fine teeth,
        // measured on the print so the tear travels with it.
        let at = r / (short * fx.a.x) * 1080.0;
        let sd = fx.d.y;
        let wander = (fbm(at * 0.005 + sd * 7.0, 4) - 0.5) * 90.0
            + (fbm(at * 0.03 + sd * 3.0, 3) - 0.5) * 16.0
            + (fbm(at * 0.22 + sd, 2) - 0.5) * 3.5;
        paper_edge = paper_edge + wander * fx.d.x * short * fx.a.x / 1080.0;
    }
    let paper = 1.0 - smoothstep(-0.5, 0.5, paper_edge);
    let photo = 1.0 - smoothstep(-0.5, 0.5, rounded_box(r, half, 0.0));
    let picture = fetch(clamp(back, vec2<f32>(0.0), vec2<f32>(1.0)));
    let white = vec4<f32>(0.97, 0.97, 0.96, 1.0);
    let card = mix(white, picture, photo) * paper * fx.b.z;
    return card + behind * (1.0 - card.a);
}
