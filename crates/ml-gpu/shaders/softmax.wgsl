// Attention's scores into weights: frame `i` of a head looking at frame
// `j` scores the content product plus (for relative positions, when `span`
// is not zero) the position product at distance `time - 1 - i + j`, both
// times `scale`, and a softmax makes each row sum to one. One workgroup per
// row of one head: the workgroups' first side is the frame, the second the
// head.

struct Params {
    time: u32,
    span: u32,
    scale: f32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read_write> scores: array<f32>;
@group(0) @binding(1) var<storage, read> placed: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> shared_values: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let i = group.x;
    let head = group.y;
    let row = (head * p.time + i) * p.time;
    let place = (head * p.time + i) * p.span + p.time - 1u - i;
    var top = -3.4e38;
    for (var j = index; j < p.time; j += 256u) {
        var value = scores[row + j];
        if (p.span != 0u) {
            value += placed[place + j];
        }
        value *= p.scale;
        scores[row + j] = value;
        top = max(top, value);
    }
    shared_values[index] = top;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half = half / 2u) {
        if (index < half) {
            shared_values[index] = max(shared_values[index], shared_values[index + half]);
        }
        workgroupBarrier();
    }
    top = shared_values[0];
    workgroupBarrier();
    var sum = 0.0;
    for (var j = index; j < p.time; j += 256u) {
        let value = exp(scores[row + j] - top);
        scores[row + j] = value;
        sum += value;
    }
    shared_values[index] = sum;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half = half / 2u) {
        if (index < half) {
            shared_values[index] = shared_values[index] + shared_values[index + half];
        }
        workgroupBarrier();
    }
    let inverse = 1.0 / shared_values[0];
    for (var j = index; j < p.time; j += 256u) {
        scores[row + j] = scores[row + j] * inverse;
    }
}
