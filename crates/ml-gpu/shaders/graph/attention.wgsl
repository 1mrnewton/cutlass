// Attention without its scores written out: for each batch, each query
// row's softmax(q · kᵀ + the extra maps) · v, the softmax kept running.
// A workgroup takes 64 / SPLITS query rows; each row's keys are shared
// among SPLITS invocations, each holding the row's query, its own running
// largest score and sum, and D4 fours of output. The workgroup brings 16
// keys and their values into shared memory at a time; each invocation
// scores its share of them, scales what it has so far to the largest
// once, and adds them in. At the end a row's invocations are put on one
// largest score and added up in halves through shared memory.
//
// A batch is an image's head. k and v, and each extra map, may have a
// side of 1 for the images or the heads, used for every one.

struct Params {
    m: u32,
    n: u32,
    heads: u32,
    // Bits: k and v have the images, k and v have the heads; extra one
    // has the images, the heads; extra two likewise; then how many extra
    // maps there are.
    flags: u32,
    kv_heads: u32,
    e1_heads: u32,
    e2_heads: u32,
    batches: u32,
}

@group(0) @binding(0) var<storage, read> q: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<sf>>;
@group(0) @binding(2) var<storage, read> v: array<vec4<sf>>;
@group(0) @binding(3) var<storage, read> e1: array<sf>;
@group(0) @binding(4) var<storage, read> e2: array<sf>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<sf>>;
@group(0) @binding(6) var<uniform> p: Params;

const KEYS: u32 = 16u;
// SPLITS, and MINE, each invocation's keys of a block, are written in
// by graph.rs, as D4 is.
const ROWS: u32 = 64u / SPLITS;

// The block's keys, then its values; at the end, the halves being added.
var<workgroup> tile: array<vec4<f32>, 512>;
var<workgroup> tops: array<f32, 64>;
var<workgroup> totals: array<f32, 64>;

// The batch of a map with `has` bits (images, heads) and `heads` heads.
fn batch_of(batch: u32, has_images: bool, has_heads: bool, heads: u32) -> u32 {
    let image = select(0u, batch / p.heads, has_images);
    let head = select(0u, batch % p.heads, has_heads);
    return image * heads + head;
}

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) local: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let batch = group.y + group.z * 65535u;
    // The same for the whole workgroup, so before any barrier.
    if (batch >= p.batches) {
        return;
    }
    let split = local % SPLITS;
    let r = local / SPLITS;
    let row = group.x * ROWS + r;
    let kept = min(row, p.m - 1u);
    let kv = batch_of(batch, (p.flags & 1u) != 0u, (p.flags & 2u) != 0u, p.kv_heads) * p.n;
    let x1 = (batch_of(batch, (p.flags & 4u) != 0u, (p.flags & 8u) != 0u, p.e1_heads) * p.m
        + kept) * p.n;
    let x2 = (batch_of(batch, (p.flags & 16u) != 0u, (p.flags & 32u) != 0u, p.e2_heads) * p.m
        + kept) * p.n;
    let extras = p.flags >> 6u;

    var qr: array<vec4<f32>, D4>;
    var acc: array<vec4<f32>, D4>;
    let q_at = (batch * p.m + kept) * D4;
    // unroll i D4
    qr[i] = vec4<f32>(q[q_at + i]);
    acc[i] = vec4<f32>(0.0);
    // end unroll
    var top = -3.0e38;
    var total = 0.0;

    for (var key0 = 0u; key0 < p.n; key0 += KEYS) {
        workgroupBarrier();
        for (var t = local; t < KEYS * D4; t += 64u) {
            let key = key0 + t / D4;
            var kk = vec4<f32>(0.0);
            var vv = vec4<f32>(0.0);
            if (key < p.n) {
                kk = vec4<f32>(k[(kv + key) * D4 + t % D4]);
                vv = vec4<f32>(v[(kv + key) * D4 + t % D4]);
            }
            tile[t] = kk;
            tile[KEYS * D4 + t] = vv;
        }
        workgroupBarrier();
        var s: array<f32, MINE>;
        var block = -3.0e38;
        // unroll j MINE
        {
            let at = j * SPLITS + split;
            var dot4 = vec4<f32>(0.0);
            // unroll i D4
            dot4 = fma(qr[i], tile[at * D4 + i], dot4);
            // end unroll
            var score = dot4.x + dot4.y + dot4.z + dot4.w;
            let key = key0 + at;
            if (key < p.n) {
                if (extras >= 1u) {
                    score += f32(e1[x1 + key]);
                }
                if (extras >= 2u) {
                    score += f32(e2[x2 + key]);
                }
            } else {
                score = -3.0e38;
            }
            s[j] = score;
            block = max(block, score);
        }
        // end unroll
        if (block > -1.0e38) {
            let next = max(top, block);
            let scale = exp(top - next);
            total *= scale;
            // unroll i D4
            acc[i] *= scale;
            // end unroll
            // unroll j MINE
            {
                let at = j * SPLITS + split;
                let share = select(exp(s[j] - next), 0.0, key0 + at >= p.n);
                total += share;
                // unroll i D4
                acc[i] = fma(vec4<f32>(share), tile[(KEYS + at) * D4 + i], acc[i]);
                // end unroll
            }
            // end unroll
            top = next;
        }
    }

    // The row's invocations on its largest score.
    workgroupBarrier();
    tops[local] = top;
    workgroupBarrier();
    var most = -3.0e38;
    for (var o = 0u; o < SPLITS; o++) {
        most = max(most, tops[r * SPLITS + o]);
    }
    let scale = exp(top - most);
    total *= scale;
    // unroll i D4
    acc[i] *= scale;
    // end unroll
    totals[local] = total;
    // Then added up in halves: the upper half writes, the lower adds.
    for (var part = SPLITS / 2u; part >= 1u; part /= 2u) {
        workgroupBarrier();
        if (split >= part && split < 2u * part) {
            let slot = (r * part + split - part) * D4;
            // unroll i D4
            tile[slot + i] = acc[i];
            // end unroll
        }
        workgroupBarrier();
        if (split < part) {
            let slot = (r * part + split) * D4;
            // unroll i D4
            acc[i] += tile[slot + i];
            // end unroll
        }
    }

    if (split == 0u && row < p.m) {
        var sum = 0.0;
        for (var o = 0u; o < SPLITS; o++) {
            sum += totals[r * SPLITS + o];
        }
        let at = (batch * p.m + row) * D4;
        let inverse = 1.0 / sum;
        // unroll i D4
        out[at + i] = vec4<sf>(acc[i] * inverse);
        // end unroll
    }
}
