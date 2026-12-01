// Each row of attention's scores, a workgroup of 256 each: its largest
// score and one over the sum of each score's exponent past it, read in
// one pass, for attention_values.wgsl. Rows are spread over two sides by
// 65535. `width` is a whole four.

struct Params {
    rows: u32,
    width: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read_write> stats: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> tops: array<f32, 256>;
var<workgroup> sums: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row = group.x + group.y * 65535u;
    // The whole workgroup leaves together, so the barriers stay uniform.
    if (row >= p.rows) {
        return;
    }
    let fours = p.width / 4u;
    let base = row * fours;
    // The largest value so far and the sum of exponents past it: the sum
    // is scaled down whenever a larger value comes.
    var own = -3.4e38;
    var sum = 0.0;
    for (var i = index; i < fours; i += 256u) {
        let v = vec4<f32>(x[base + i]);
        let most = max(max(v.x, v.y), max(v.z, v.w));
        if (most > own) {
            sum *= exp(own - most);
            own = most;
        }
        let e = exp(v - vec4<f32>(own));
        sum += e.x + e.y + e.z + e.w;
    }
    tops[index] = own;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half /= 2u) {
        if (index < half) {
            tops[index] = max(tops[index], tops[index + half]);
        }
        workgroupBarrier();
    }
    let top = tops[0];
    sums[index] = sum * exp(own - top);
    workgroupBarrier();
    for (var half = 128u; half > 0u; half /= 2u) {
        if (index < half) {
            sums[index] += sums[index + half];
        }
        workgroupBarrier();
    }
    if (index == 0u) {
        stats[row] = vec2<f32>(top, 1.0 / sums[0]);
    }
}
