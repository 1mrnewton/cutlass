// amount, x, y, cell | scale, offset_x, offset_y, turn | seed, angle
//
// One square of the picture, `cell` shorter sides across round (x, y),
// laid over the frame in a grid of tiles `scale` times its size, the grid
// slid by whole and part tiles and turned about the frame's middle. With
// `turn` each tile is turned a quarter, half or three quarters by its own
// random number, so one tile of quarter arcs makes a Truchet pattern.
fn pattern(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = clamp(fx.a.x, 0.0, 1.0);
    if (amount <= 0.0) {
        return c;
    }
    let shape = frame_shape();
    let cell = max(fx.a.w, 0.0001);
    let tile = cell * max(fx.b.x, 0.0001);
    // The point in shorter sides from the frame's middle, in the grid's
    // own turned frame.
    let p = (uv - vec2<f32>(0.5)) * shape;
    let turn = radians(fx.c.y);
    let cs = cos(turn);
    let sn = sin(turn);
    let q = vec2<f32>(cs * p.x + sn * p.y, -sn * p.x + cs * p.y);
    // A tile is centred on the middle when the grid is not slid.
    let g = q / tile + fx.b.yz + vec2<f32>(0.5);
    let index = floor(g);
    var local = fract(g) - vec2<f32>(0.5);
    if (fx.b.w >= 0.5) {
        let quarter = floor(hash12(index * vec2<f32>(1.37, 2.11) + vec2<f32>(fx.c.x * 7.3, fx.c.x * 3.1)) * 4.0);
        if (quarter >= 3.0) {
            local = vec2<f32>(local.y, -local.x);
        } else if (quarter >= 2.0) {
            local = -local;
        } else if (quarter >= 1.0) {
            local = vec2<f32>(-local.y, local.x);
        }
    }
    // Read inside the square only, half a pixel in, so nothing from
    // round it bleeds in at a tile's edge.
    let centre = vec2<f32>(fx.a.y, fx.a.z);
    let span = vec2<f32>(cell) / shape;
    let inset = vec2<f32>(0.5) / fx.size;
    let low = centre - span * 0.5 + inset;
    let high = max(centre + span * 0.5 - inset, low);
    let copy = fetch(clamp(centre + local * span, low, high));
    return mix(c, copy, amount);
}
