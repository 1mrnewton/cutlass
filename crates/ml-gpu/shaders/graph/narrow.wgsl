// rows.wgsl for rows of at most 256, such as attention's 49: `lanes`
// invocations to a row (16, 32 or 64), 256 / `lanes` rows per workgroup,
// each invocation holding up to four of its row's values (at its lane,
// then every `lanes`) between the passes.
// `mode` 0 a softmax, 1 a layer norm times `weight` plus `bias`, 2
// divided by its length (at least `eps`). Groups of rows are spread over
// two sides as `flat` reads them, by 65535.
// Where the GPU has subgroups, all full, a row's lanes are a run of
// subgroup invocations counted subgroup by subgroup, and meet through
// shuffles: with no barrier at all where a subgroup holds whole rows,
// and with one where a row spans several subgroups and their answers
// meet in shared memory. Otherwise (subgroups not all full, or
// `fallback` set, as the tests do) the lanes meet in shared memory. On
// the M5 Pro (subgroups of 32) softmaxes of 201,243 rows of 49 took 800
// to 830 µs through subgroups and 870 to 890 through shared memory.

struct Params {
    rows: u32,
    width: u32,
    mode: u32,
    eps: f32,
    lanes: u32,
    fallback: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> weight: array<sf>;
@group(0) @binding(2) var<storage, read> bias: array<sf>;
@group(0) @binding(3) var<storage, read_write> out: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> part: array<f32, 256>;

// if subgroups
// Whether rows meet through subgroups: the same for the whole workgroup.
var<private> whole: bool;
// The invocation's subgroup, its place in it, and their size.
var<private> subgroup: u32;
var<private> place: u32;
var<private> size: u32;
// How many sums there have been: a row's two each meet in their own half
// of `part`, so the second need not wait for the first to be read.
var<private> turn: u32;
// end if

// The sum (or with `top`, the largest) of `value` over the lanes of
// `row`, given to each of them.
fn gather(row: u32, lane: u32, value: f32, top: bool) -> f32 {
    // if subgroups
    if (whole) {
        // Each step adds the same two values in both lanes it pairs, so
        // every lane ends with the same answer.
        var v = value;
        for (var half = min(p.lanes, size) / 2u; half > 0u; half = half / 2u) {
            let other = subgroupShuffleXor(v, half);
            if (top) {
                v = max(v, other);
            } else {
                v += other;
            }
        }
        if (p.lanes <= size) {
            return v;
        }
        // The row's subgroups' answers, added in the same order by each.
        let per = p.lanes / size;
        let at = (turn % 2u) * 128u;
        turn++;
        if (place == 0u) {
            part[at + subgroup] = v;
        }
        workgroupBarrier();
        let first = at + subgroup / per * per;
        var answer = part[first];
        for (var i = 1u; i < per; i++) {
            if (top) {
                answer = max(answer, part[first + i]);
            } else {
                answer += part[first + i];
            }
        }
        return answer;
    }
    // end if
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
    // if subgroups
    @builtin(subgroup_id) subgroup_id: u32,
    @builtin(subgroup_invocation_id) subgroup_place: u32,
    @builtin(subgroup_size) subgroup_size: u32,
    @builtin(num_subgroups) subgroups: u32,
    // end if
) {
    // if subgroups
    // All subgroups full: the invocations are counted subgroup by
    // subgroup, so a row's lanes fill one subgroup's run, or whole
    // subgroups. (Both are powers of two.)
    subgroup = subgroup_id;
    place = subgroup_place;
    size = subgroup_size;
    whole = subgroups * size == 256u && p.fallback == 0u;
    let at = select(index, subgroup * size + place, whole);
    // else
    let at = index;
    // end if
    let row = at / p.lanes;
    let lane = at % p.lanes;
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
