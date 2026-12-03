// Group norm's second pass: each value less its group's mean, times its
// scale.

struct Params {
    count: u32,
    plane: u32,
    channels: u32,
    per: u32,
    groups: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> stats: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<sf>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    if (at >= p.count) {
        return;
    }
    let channel = at % p.channels;
    let n = at / (p.channels * p.plane);
    let s = (n * p.groups + channel / p.per) * 2u;
    out[at] = sf((f32(x[at]) - stats[s]) * stats[s + 1u]);
}
