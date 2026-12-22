// The picture switched on cell by cell, grey at first, then all of it in
// colour at once. a: progress, columns, rows, order. b: grey, seed.
fn quarters(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.x;
    if (progress >= 1.0) {
        return c;
    }
    let cells = max(floor(fx.a.yz + vec2<f32>(0.5)), vec2<f32>(1.0));
    let mine = quarter_turn(min(floor(uv * cells), cells - vec2<f32>(1.0)), cells);
    // This cell's place in the order: how many go before it.
    var before = 0.0;
    for (var y = 0.0; y < cells.y; y = y + 1.0) {
        for (var x = 0.0; x < cells.x; x = x + 1.0) {
            before = before + step(quarter_turn(vec2<f32>(x, y), cells) + 0.000005, mine);
        }
    }
    if (progress <= 0.7 * before / (cells.x * cells.y)) {
        return vec4<f32>(0.0);
    }
    let grey = select(0.0, fx.b.x, progress < 0.85);
    return vec4<f32>(mix(c.rgb, vec3<f32>(luma(c.rgb)), grey), c.a);
}

// When a cell's turn comes against the others: clockwise from the top
// right, row by row, column by column, or at random.
fn quarter_turn(cell: vec2<f32>, cells: vec2<f32>) -> f32 {
    let index = cell.y * cells.x + cell.x;
    let tie = index * 0.00001;
    switch (u32(fx.a.w + 0.5)) {
        case 0u: {
            let p = cell + vec2<f32>(0.5) - cells * 0.5;
            if (dot(p, p) < 0.01) {
                return 2.0;
            }
            return fract(atan2(p.x, -p.y) / TAU + 1.0) + tie;
        }
        case 1u: { return index; }
        case 2u: { return cell.x * cells.y + cell.y; }
        default: { return hash12(cell * 1.7 + vec2<f32>(fx.b.y * 3.3, 4.1)) + tie; }
    }
}
