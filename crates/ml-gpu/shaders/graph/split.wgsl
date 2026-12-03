// A convolution whose steps conv4.wgsl ran in `parts` runs: each value's
// runs added up, then finished (bias, scale, residual, activation) into
// row `first + row` of `out`. One value per invocation.

struct Params {
    m: u32,
    n: u32,
    parts: u32,
    first: u32,
    out_c: u32,
    flags: u32,
    act: u32,
    act_a: f32,
    act_b: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> sums: array<sf>;
@group(0) @binding(1) var<storage, read> extra: array<f32>;
@group(0) @binding(2) var<storage, read> residual: array<sf>;
@group(0) @binding(3) var<storage, read_write> out: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    let count = p.m * p.n;
    if (i >= count) {
        return;
    }
    var sum = 0.0;
    for (var part = 0u; part < p.parts; part++) {
        sum += f32(sums[part * count + i]);
    }
    let row = i / p.n;
    let col = i - row * p.n;
    let at = (p.first + row) * p.out_c + col;
    out[at] = sf(finish(sum, col, at));
}
