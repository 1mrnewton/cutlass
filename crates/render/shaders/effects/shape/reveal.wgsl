// What is not revealed yet is clear, not black, so on a clip over another
// clip the lower one shows there.
fn reveal(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.x;
    if (progress >= 1.0) {
        return c;
    }
    let kind = u32(fx.a.y + 0.5);
    let turn = radians(fx.a.z);
    let along = vec2<f32>(cos(turn), -sin(turn));
    // How far through the run this pixel is, 0 to 1.
    var run = 0.0;
    let p = from_point(uv, vec2<f32>(0.0));
    let half = fx.size / min(fx.size.x, fx.size.y) * 0.5;
    if (kind == 1u) {
        run = length(p) / length(half);
    } else if (kind == 3u) {
        let reach = (abs(along.x) + abs(along.y)) * 0.5;
        run = abs(dot(uv - vec2<f32>(0.5), along)) / reach;
    } else if (kind == 4u) {
        // Clockwise from straight up, then on from `angle`.
        let round = atan2(p.x, -p.y) / 6.2831853 - fx.a.z / 360.0;
        run = fract(round + 1.0);
    } else if (kind == 5u) {
        run = (abs(p.x) + abs(p.y)) / (half.x + half.y);
    } else if (kind == 6u) {
        let count = max(floor(fx.b.x + 0.5), 1.0);
        let at = uv * fx.size / (min(fx.size.x, fx.size.y) / count);
        let cell = floor(at);
        let odd = f32((u32(cell.x) + u32(cell.y)) & 1u);
        run = odd * 0.5 + fract(at.x) * 0.5;
    } else if (kind == 7u) {
        let grain = vec2<u32>(uv * fx.size / 3.0);
        run = rand(grain.x, grain.y, 7u);
    } else if (kind >= 8u) {
        // The drawn mattes: ink from the middle, a brush, a paper tear.
        let shape = half * 2.0;
        let one = 1.0 / min(fx.size.x, fx.size.y);
        var matte = 0.0;
        if (kind == 8u) {
            matte = ink_matte(p, progress, fx.b.y, fx.b.z, length(half), one);
        } else if (kind == 9u) {
            matte = brush_matte(p, shape, progress, fx.b.y, fx.b.x, turn, 0.6 * fx.b.z);
        } else {
            matte = tear_matte(p, shape, progress, fx.b.y, fx.b.z, along, one).x;
        }
        return c * matte;
    } else {
        let reach = (abs(along.x) + abs(along.y)) * 0.5;
        run = dot(uv - vec2<f32>(0.5), along) / reach * 0.5 + 0.5;
        if (kind == 2u) {
            run = fract(run * max(floor(fx.b.x + 0.5), 1.0));
        }
    }
    let soft = fx.a.w;
    let shown = 1.0 - smoothstep(progress * (1.0 + soft) - soft, progress * (1.0 + soft), run);
    return c * shown;
}
