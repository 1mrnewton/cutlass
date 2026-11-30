// Rows of `width`, each read by `lanes` invocations of a workgroup of 64
// (a power of two up to 64), so a workgroup reads `64 / lanes` rows: a
// narrow row, such as a window's attention, leaves no invocation idle.
// `mode` 0 a softmax, 1 a layer norm times `weight` plus `bias`, 2
// divided by its length (at least `eps`). Workgroups are spread over two
// sides as `flat` reads them, by 65535.

struct Params {
    rows: u32,
    width: u32,
    mode: u32,
    eps: f32,
    lanes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> part: array<f32, 64>;

// The sum over the `lanes` invocations of a row, which `first` starts.
fn total(index: u32, first: u32, value: f32) -> f32 {
    part[index] = value;
    workgroupBarrier();
    for (var half = p.lanes / 2u; half > 0u; half = half / 2u) {
        if (index - first < half) {
            part[index] = part[index] + part[index + half];
        }
        workgroupBarrier();
    }
    let sum = part[first];
    workgroupBarrier();
    return sum;
}

fn largest(index: u32, first: u32, value: f32) -> f32 {
    part[index] = value;
    workgroupBarrier();
    for (var half = p.lanes / 2u; half > 0u; half = half / 2u) {
        if (index - first < half) {
            part[index] = max(part[index], part[index + half]);
        }
        workgroupBarrier();
    }
    let top = part[first];
    workgroupBarrier();
    return top;
}

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let lane = index % p.lanes;
    let first = index - lane;
    let row = (group.x + group.y * 65535u) * (64u / p.lanes) + index / p.lanes;
    // A row past the end reads nothing but still meets every barrier.
    let width = select(0u, p.width, row < p.rows);
    let base = row * p.width;
    let count = f32(p.width);
    if (p.mode == 0u) {
        var top = -3.4e38;
        for (var i = lane; i < width; i += p.lanes) {
            top = max(top, x[base + i]);
        }
        top = largest(index, first, top);
        var sum = 0.0;
        for (var i = lane; i < width; i += p.lanes) {
            sum += exp(x[base + i] - top);
        }
        let scale = 1.0 / total(index, first, sum);
        for (var i = lane; i < width; i += p.lanes) {
            out[base + i] = exp(x[base + i] - top) * scale;
        }
    } else if (p.mode == 1u) {
        var sum = 0.0;
        for (var i = lane; i < width; i += p.lanes) {
            sum += x[base + i];
        }
        let mean = total(index, first, sum) / count;
        var spread = 0.0;
        for (var i = lane; i < width; i += p.lanes) {
            let centred = x[base + i] - mean;
            spread = fma(centred, centred, spread);
        }
        let scale = inverseSqrt(total(index, first, spread) / count + p.eps);
        for (var i = lane; i < width; i += p.lanes) {
            out[base + i] = fma((x[base + i] - mean) * scale, weight[i], bias[i]);
        }
    } else {
        var squares = 0.0;
        for (var i = lane; i < width; i += p.lanes) {
            squares = fma(x[base + i], x[base + i], squares);
        }
        let scale = 1.0 / max(sqrt(total(index, first, squares)), p.eps);
        for (var i = lane; i < width; i += p.lanes) {
            out[base + i] = x[base + i] * scale;
        }
    }
}
