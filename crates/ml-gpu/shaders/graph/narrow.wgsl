// rows.wgsl for rows of at most 256, such as attention's 49: `lanes`
// invocations to a row (16, 32 or 64), 256 / `lanes` rows per workgroup,
// each invocation holding up to four of its row's values (at its lane,
// then every `lanes`) between the passes.
// `mode` 0 a softmax, 1 a layer norm times `weight` plus `bias`, 2
// divided by its length (at least `eps`). Groups of rows are spread over
// two sides as `flat` reads them, by 65535.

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

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> weight: array<sf>;
@group(0) @binding(2) var<storage, read> bias: array<sf>;
@group(0) @binding(3) var<storage, read_write> out: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> part: array<f32, 256>;

// The sum (or with `top`, the largest) of `value` over the lanes of
// `row`, given to each of them.
fn gather(row: u32, lane: u32, value: f32, top: bool) -> f32 {
    let at = row * p.lanes + lane;
    part[at] = value;
    workgroupBarrier();
    for (var half = p.lanes / 2u; half > 0u; half = half / 2u) {
        if (lane < half) {
            if (top) {
                part[at] = max(part[at], part[at + half]);
            } else {
                part[at] = part[at] + part[at + half];
            }
        }
        workgroupBarrier();
    }
    let answer = part[row * p.lanes];
    workgroupBarrier();
    return answer;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row = index / p.lanes;
    let lane = index % p.lanes;
    let r = (group.x + group.y * 65535u) * (256u / p.lanes) + row;
    // Every invocation reaches every barrier; a row past the end only
    // reads and writes nothing.
    let live = r < p.rows;
    let base = r * p.width;
    var v = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var has = array<bool, 4>(false, false, false, false);
    for (var j = 0u; j < 4u; j++) {
        let i = lane + j * p.lanes;
        has[j] = live && i < p.width;
        if (has[j]) {
            v[j] = f32(x[base + i]);
        }
    }
    let width = f32(p.width);
    if (p.mode == 0u) {
        var top = -3.4e38;
        for (var j = 0u; j < 4u; j++) {
            if (has[j]) {
                top = max(top, v[j]);
            }
        }
        top = gather(row, lane, top, true);
        var sum = 0.0;
        for (var j = 0u; j < 4u; j++) {
            if (has[j]) {
                v[j] = exp(v[j] - top);
                sum += v[j];
            }
        }
        let scale = 1.0 / gather(row, lane, sum, false);
        for (var j = 0u; j < 4u; j++) {
            v[j] *= scale;
        }
    } else if (p.mode == 1u) {
        var sum = 0.0;
        for (var j = 0u; j < 4u; j++) {
            sum += v[j];
        }
        let mean = gather(row, lane, sum, false) / width;
        var spread = 0.0;
        for (var j = 0u; j < 4u; j++) {
            if (has[j]) {
                let centred = v[j] - mean;
                spread = fma(centred, centred, spread);
            }
        }
        let scale = inverseSqrt(gather(row, lane, spread, false) / width + p.eps);
        for (var j = 0u; j < 4u; j++) {
            if (has[j]) {
                let i = lane + j * p.lanes;
                v[j] = fma((v[j] - mean) * scale, f32(weight[i]), f32(bias[i]));
            }
        }
    } else {
        var squares = 0.0;
        for (var j = 0u; j < 4u; j++) {
            squares = fma(v[j], v[j], squares);
        }
        let scale = 1.0 / max(sqrt(gather(row, lane, squares, false)), p.eps);
        for (var j = 0u; j < 4u; j++) {
            v[j] *= scale;
        }
    }
    for (var j = 0u; j < 4u; j++) {
        if (has[j]) {
            out[base + lane + j * p.lanes] = sf(v[j]);
        }
    }
}
