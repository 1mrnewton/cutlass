// Specks without a simulation. The frame is cut into a grid of cells,
// a cell may hold one speck, and the speck's place, size and flicker
// come from the cell's own random numbers. The caller slides the whole
// grid to make them travel, so any frame can be drawn alone.
//
// p: the pixel, in shorter sides. cells: cells a shorter side. sd: seed.
// now: seconds. density: the share of cells holding a speck. size: its
// radius as a share of a cell. soft: 0 a hard dot, 1 all blur. stretch:
// squeezes it. wander: how far it strays. twinkle: how fast it flickers.
fn specks_layer(
    p: vec2<f32>,
    cells: f32,
    sd: f32,
    now: f32,
    density: f32,
    size: f32,
    soft: f32,
    stretch: vec2<f32>,
    wander: f32,
    twinkle: f32,
) -> f32 {
    let g = p * cells;
    let id = floor(g);
    // One pixel, in cells. A speck smaller than a pixel is drawn a pixel
    // wide and that much fainter, so a small frame shows the same light
    // as a large one instead of losing the speck between pixels.
    let pixel = cells / min(fx.size.x, fx.size.y);
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cell = id + vec2<f32>(f32(dx), f32(dy));
            if (hash12(cell * 1.7 + sd * 3.1) > density) {
                continue;
            }
            let h = hash22(cell + sd * 17.3);
            let h2 = hash22(cell * 2.3 + sd * 5.9 + 11.0);
            let stray = vec2<f32>(
                sin(now * (0.5 + h2.x) + h2.y * TAU),
                cos(now * (0.4 + h2.y) + h2.x * TAU),
            ) * 0.22 * wander;
            let at = cell + 0.5 + (h - 0.5) * 0.5 + stray;
            let true_r = size * (0.45 + 0.55 * h2.x);
            let r = max(true_r, pixel * 0.8);
            let fainter = (true_r * true_r) / (r * r);
            let d = length((g - at) * stretch);
            var dip = 0.0;
            if (twinkle > 0.0) {
                dip = 0.7;
            }
            let flick = 1.0 - dip * (0.5 + 0.5 * sin(now * twinkle * (0.5 + h.x) + h.y * TAU));
            let inner = min(r * (1.0 - soft), r - pixel * 0.5);
            sum = sum + (1.0 - smoothstep(inner, r, d)) * fainter * flick * (0.4 + 0.6 * h2.y);
        }
    }
    return sum;
}
