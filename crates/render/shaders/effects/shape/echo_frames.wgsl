// amount, time, copies, step | x, y
//
// The picture inside itself. Copy `k` is `step` to the power `k - phase`
// the frame's size, so as the phase goes 0 to 1 each copy grows into the
// place of the one round it, and the next phase starts on the same
// picture. The smallest fades in over the phase, so none pops up.
fn echo_frames(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = clamp(fx.a.x, 0.0, 1.0);
    if (amount <= 0.0) {
        return c;
    }
    let phase = fract(fx.a.y);
    let copies = i32(clamp(round(fx.a.z), 1.0, 8.0));
    let shrink = clamp(fx.a.w, 0.2, 0.9);
    let centre = clamp(vec2<f32>(fx.b.x, fx.b.y), vec2<f32>(0.0), vec2<f32>(1.0));
    // Front to back, smallest first, until something opaque covers what
    // is behind: over an opaque picture only one copy is read.
    var out = vec4<f32>(0.0);
    for (var k = copies; k >= 0; k = k - 1) {
        let size = pow(shrink, f32(k) - phase);
        let at = centre + (uv - centre) / size;
        // How far inside this copy's edge, in pixels of the frame.
        let inside = min(at, vec2<f32>(1.0) - at) * size * fx.size;
        var cover = clamp(min(inside.x, inside.y) + 0.5, 0.0, 1.0);
        if (k == 0) {
            cover = 1.0;
        } else if (k == copies) {
            cover = cover * phase;
        }
        if (cover <= 0.0) {
            continue;
        }
        // A small copy skips over pixels of the picture; a few reads
        // spread over the ones it skips keep it from shimmering.
        let side = i32(clamp(ceil(0.75 / size), 1.0, 4.0));
        let pixel = 1.0 / (size * fx.size);
        var sum = vec4<f32>(0.0);
        for (var j = 0; j < side; j = j + 1) {
            for (var i = 0; i < side; i = i + 1) {
                let part = (vec2<f32>(f32(i), f32(j)) + vec2<f32>(0.5)) / f32(side) - vec2<f32>(0.5);
                sum = sum + fetch(clamp(at + part * pixel, vec2<f32>(0.0), vec2<f32>(1.0)));
            }
        }
        out = out + sum / f32(side * side) * cover * (1.0 - out.a);
        if (out.a >= 0.999) {
            break;
        }
    }
    return mix(c, out, amount);
}
