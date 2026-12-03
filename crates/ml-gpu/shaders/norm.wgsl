// Layer norm over each row of `width`: zero mean, unit variance, then the
// layer's scale and shift. One workgroup per row; `width` is at most 4096.
// `input` is `rows` rows of `width`, or of `stride` when the caller keeps
// a padded row; `out` rows are `stride` long, the padding left as it is.

struct Params {
    width: u32,
    stride: u32,
    eps: f32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> sums: array<f32, 256>;

fn total(index: u32, value: f32) -> f32 {
    sums[index] = value;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half = half / 2u) {
        if (index < half) {
            sums[index] = sums[index] + sums[index + half];
        }
        workgroupBarrier();
    }
    let sum = sums[0];
    workgroupBarrier();
    return sum;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let base = group.x * p.stride;
    let count = f32(p.width);
    var sum = 0.0;
    for (var i = index; i < p.width; i += 256u) {
        sum += input[base + i];
    }
    let mean = total(index, sum) / count;
    var spread = 0.0;
    for (var i = index; i < p.width; i += 256u) {
        let centred = input[base + i] - mean;
        spread = fma(centred, centred, spread);
    }
    let scale = inverseSqrt(total(index, spread) / count + p.eps);
    for (var i = index; i < p.width; i += 256u) {
        out[base + i] = fma((input[base + i] - mean) * scale, weight[i], bias[i]);
    }
}
