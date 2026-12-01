// One row of `width` per workgroup of 64: `mode` 0 a softmax, 1 a layer
// norm times `weight` plus `bias`, 2 divided by its length (at least
// `eps`). Rows are spread over two sides as `flat` reads them, by 65535.

struct Params {
    rows: u32,
    width: u32,
    mode: u32,
    eps: f32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> weight: array<sf>;
@group(0) @binding(2) var<storage, read> bias: array<sf>;
@group(0) @binding(3) var<storage, read_write> out: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> part: array<f32, 64>;

fn total(index: u32, value: f32) -> f32 {
    part[index] = value;
    workgroupBarrier();
    for (var half = 32u; half > 0u; half = half / 2u) {
        if (index < half) {
            part[index] = part[index] + part[index + half];
        }
        workgroupBarrier();
    }
    let sum = part[0];
    workgroupBarrier();
    return sum;
}

fn largest(index: u32, value: f32) -> f32 {
    part[index] = value;
    workgroupBarrier();
    for (var half = 32u; half > 0u; half = half / 2u) {
        if (index < half) {
            part[index] = max(part[index], part[index + half]);
        }
        workgroupBarrier();
    }
    let top = part[0];
    workgroupBarrier();
    return top;
}

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row = group.x + group.y * 65535u;
    // The whole workgroup leaves together, so the barriers stay uniform.
    if (row >= p.rows) {
        return;
    }
    let base = row * p.width;
    let count = f32(p.width);
    if (p.mode == 0u) {
        // The largest value and the sum of exponents past it, in one
        // read: the sum is scaled down whenever a larger value comes.
        var own = -3.4e38;
        var sum = 0.0;
        for (var i = index; i < p.width; i += 64u) {
            let v = f32(x[base + i]);
            if (v > own) {
                sum = fma(sum, exp(own - v), 1.0);
                own = v;
            } else {
                sum += exp(v - own);
            }
        }
        let top = largest(index, own);
        let scale = 1.0 / total(index, sum * exp(own - top));
        for (var i = index; i < p.width; i += 64u) {
            out[base + i] = sf(exp(f32(x[base + i]) - top) * scale);
        }
    } else if (p.mode == 1u) {
        var sum = 0.0;
        for (var i = index; i < p.width; i += 64u) {
            sum += f32(x[base + i]);
        }
        let mean = total(index, sum) / count;
        var spread = 0.0;
        for (var i = index; i < p.width; i += 64u) {
            let centred = f32(x[base + i]) - mean;
            spread = fma(centred, centred, spread);
        }
        let scale = inverseSqrt(total(index, spread) / count + p.eps);
        for (var i = index; i < p.width; i += 64u) {
            out[base + i] = sf(fma((f32(x[base + i]) - mean) * scale, f32(weight[i]), f32(bias[i])));
        }
    } else {
        var squares = 0.0;
        for (var i = index; i < p.width; i += 64u) {
            squares = fma(f32(x[base + i]), f32(x[base + i]), squares);
        }
        let scale = 1.0 / max(sqrt(total(index, squares)), p.eps);
        for (var i = index; i < p.width; i += 64u) {
            out[base + i] = sf(f32(x[base + i]) * scale);
        }
    }
}
