// `x` read bilinearly at `grid` (two channels, across then down, -1 to 1),
// as PyTorch's grid_sample: `corners` aligns the corner pixels' centres,
// `border` holds the place inside the map, otherwise zeros outside.

struct Params {
    count: u32,
    c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    corners: u32,
    border: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> grid: array<sf>;
@group(0) @binding(2) var<storage, read_write> out: array<sf>;
@group(0) @binding(3) var<uniform> p: Params;

fn unnormal(v: f32, side: u32) -> f32 {
    if (p.corners == 1u) {
        return (v + 1.0) / 2.0 * (f32(side) - 1.0);
    }
    return ((v + 1.0) * f32(side) - 1.0) / 2.0;
}

fn pick(n: u32, y: f32, xx: f32, channel: u32) -> f32 {
    if (y < 0.0 || xx < 0.0 || y >= f32(p.in_h) || xx >= f32(p.in_w)) {
        return 0.0;
    }
    return f32(x[((n * p.in_h + u32(y)) * p.in_w + u32(xx)) * p.c + channel]);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    if (i >= p.count) {
        return;
    }
    let channel = i % p.c;
    let pixel = i / p.c;
    let n = pixel / (p.out_h * p.out_w);
    var sx = unnormal(f32(grid[pixel * 2u]), p.in_w);
    var sy = unnormal(f32(grid[pixel * 2u + 1u]), p.in_h);
    if (p.border == 1u) {
        sx = clamp(sx, 0.0, f32(p.in_w) - 1.0);
        sy = clamp(sy, 0.0, f32(p.in_h) - 1.0);
    }
    let y0 = floor(sy);
    let x0 = floor(sx);
    let ly = sy - y0;
    let lx = sx - x0;
    out[i] = sf((1.0 - ly) * (1.0 - lx) * pick(n, y0, x0, channel)
        + (1.0 - ly) * lx * pick(n, y0, x0 + 1.0, channel)
        + ly * (1.0 - lx) * pick(n, y0 + 1.0, x0, channel)
        + ly * lx * pick(n, y0 + 1.0, x0 + 1.0, channel));
}
