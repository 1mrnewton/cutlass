// Strips of the picture that blur and brighten one after another. `other`
// is the picture blurred. a: progress, count, blur, bright. b: angle, line.
fn strip_focus(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.x;
    if (progress <= 0.0 || progress >= 1.0) {
        return c;
    }
    let turn = radians(fx.b.x);
    let along = vec2<f32>(cos(turn), -sin(turn));
    let shape = frame_shape();
    // How far along the frame this pixel is, in strips.
    let reach = abs(along.x) * shape.x + abs(along.y) * shape.y;
    let count = max(floor(fx.a.y + 0.5), 1.0);
    let run = clamp(dot(from_middle(uv), along) / reach + 0.5, 0.0, 0.99999) * count;
    // Strips since this one's turn came: on at once, then slowly sharp.
    let since = progress * (count + 1.6) - floor(run);
    let on = smoothstep(0.0, 0.08, since) * (1.0 - smoothstep(0.7, 1.6, since));
    if (on <= 0.0) {
        return c;
    }
    let soft = bspline(true, uv);
    let lit = vec4<f32>(soft.rgb * (1.0 + fx.a.w) + vec3<f32>(0.03 * fx.a.w * soft.a), soft.a);
    // A thin dark line closes each strip that is on.
    let edge = (1.0 - fract(run)) / count * reach;
    let line = (1.0 - smoothstep(0.002, 0.005, edge)) * fx.b.y * on;
    let r = mix(c, lit, on);
    return vec4<f32>(r.rgb * (1.0 - line), r.a);
}
