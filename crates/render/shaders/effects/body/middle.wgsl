const MIDDLE_ACROSS: i32 = 24;

// Where the subject is, in one pixel: x and y its middle and z how far it
// spreads about it, all in shorter sides from the frame's middle, and w
// how much of the frame it covers. Drawn once a frame, so the blocks that
// go by the subject's own place and size look for it in no other pixel.
fn subject_middle() -> vec4<f32> {
    // This picture is one pixel; the subject has the frame's shape.
    let frame = vec2<f32>(textureDimensions(subject_map));
    let shape = frame / min(frame.x, frame.y);
    var at = vec2<f32>(0.0);
    var square = 0.0;
    var total = 0.0;
    for (var j = 0; j < MIDDLE_ACROSS; j = j + 1) {
        for (var i = 0; i < MIDDLE_ACROSS; i = i + 1) {
            let uv = (vec2<f32>(f32(i), f32(j)) + vec2<f32>(0.5)) / f32(MIDDLE_ACROSS);
            let p = (uv - vec2<f32>(0.5)) * shape;
            let s = subject_at(uv);
            at = at + p * s;
            square = square + dot(p, p) * s;
            total = total + s;
        }
    }
    let middle = at / max(total, 0.0001);
    let spread = sqrt(max(square / max(total, 0.0001) - dot(middle, middle), 0.0001));
    return vec4<f32>(middle, spread, total / f32(MIDDLE_ACROSS * MIDDLE_ACROSS));
}
