// Group norm's statistics: one workgroup per image and group, the mean
// and then the spread about it, over every pixel's run of `per` channels.
// `stats` gets the mean and 1 / sqrt(variance + eps).

struct Params {
    plane: u32,
    channels: u32,
    groups: u32,
    per: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read_write> stats: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> part: array<f32, 256>;

fn total(index: u32, value: f32) -> f32 {
    part[index] = value;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half = half / 2u) {
        if (index < half) {
            part[index] = part[index] + part[index + half];
        }
        workgroupBarrier();
    }
    let sum = part[0];
    workgroupBarrier();
    return sum;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let n = group.x / p.groups;
    let g = group.x % p.groups;
    let count = p.plane * p.per;
    let base = n * p.plane * p.channels + g * p.per;
    var sum = 0.0;
    for (var i = index; i < count; i += 256u) {
        sum += f32(x[base + (i / p.per) * p.channels + i % p.per]);
    }
    let mean = total(index, sum) / f32(count);
    var spread = 0.0;
    for (var i = index; i < count; i += 256u) {
        let d = f32(x[base + (i / p.per) * p.channels + i % p.per]) - mean;
        spread = fma(d, d, spread);
    }
    let variance = total(index, spread) / f32(count);
    if (index == 0u) {
        stats[group.x * 2u] = mean;
        stats[group.x * 2u + 1u] = inverseSqrt(variance + p.eps);
    }
}
