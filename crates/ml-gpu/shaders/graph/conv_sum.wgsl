// A convolution split along its sum (conv.wgsl with `pad0` set): each
// output value's parts added, then finished. One group; `pad1` parts,
// each `m` rows by `n` outputs. Params as conv.wgsl.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    mode: u32,
    in_h: u32,
    in_w: u32,
    in_c: u32,
    cin_g: u32,
    out_h: u32,
    out_w: u32,
    out_c: u32,
    first: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    dh: u32,
    dw: u32,
    pt: u32,
    pl: u32,
    flags: u32,
    act: u32,
    act_a: f32,
    act_b: f32,
    a_stride: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> parts: array<f32>;
@group(0) @binding(1) var<storage, read> extra: array<f32>;
@group(0) @binding(2) var<storage, read> residual: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at_part = flat(id);
    let count = p.m * p.n;
    if (at_part >= count) {
        return;
    }
    let row = at_part / p.n;
    let col = at_part % p.n;
    var sum = 0.0;
    for (var s = 0u; s < p.pad1; s++) {
        sum += parts[s * count + at_part];
    }
    let at = (p.first + row) * p.out_c + col;
    out[at] = finish(sum, col, at);
}
