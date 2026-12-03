// Group norm's statistics over a large map, in parts: a workgroup takes
// `chunk` pixels of one image and every channel (at most 256), so its
// reads run along memory, and gives each group's count, mean, and summed
// squares about that mean, for group_merge.wgsl to join.

struct Params {
    plane: u32,
    channels: u32,
    groups: u32,
    per: u32,
    chunk: u32,
    chunks: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read_write> parts: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> sums: array<f32, 256>;
var<workgroup> means: array<f32, 256>;

// The total of group `g`'s channels over every lane.
fn group_total(g: u32, across: u32) -> f32 {
    var total = 0.0;
    for (var ch = g * p.per; ch < (g + 1u) * p.per; ch++) {
        for (var lane = 0u; lane < across; lane++) {
            total += sums[lane * p.channels + ch];
        }
    }
    return total;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    // Lanes of `channels` invocations, each lane every `across`th pixel.
    let across = 256u / p.channels;
    let used = across * p.channels;
    let channel = index % p.channels;
    let first = group.x * p.chunk;
    let last = min(p.plane, first + p.chunk);
    let base = group.y * p.plane * p.channels;
    var sum = 0.0;
    if (index < used) {
        for (var px = first + index / p.channels; px < last; px += across) {
            sum += f32(x[base + px * p.channels + channel]);
        }
    }
    sums[index] = sum;
    workgroupBarrier();
    let count = f32((last - first) * p.per);
    if (index < p.groups) {
        means[index] = group_total(index, across) / count;
    }
    workgroupBarrier();
    var spread = 0.0;
    if (index < used) {
        let mean = means[channel / p.per];
        for (var px = first + index / p.channels; px < last; px += across) {
            let d = f32(x[base + px * p.channels + channel]) - mean;
            spread = fma(d, d, spread);
        }
    }
    workgroupBarrier();
    sums[index] = spread;
    workgroupBarrier();
    if (index < p.groups) {
        let at = ((group.y * p.groups + index) * p.chunks + group.x) * 3u;
        parts[at] = count;
        parts[at + 1u] = means[index];
        parts[at + 2u] = group_total(index, across);
    }
}
