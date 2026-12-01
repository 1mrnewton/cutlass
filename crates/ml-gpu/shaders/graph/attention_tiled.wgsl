// Attention without its scores written out, for heads of 64 and 96:
// for each batch, each query row's softmax(q · kᵀ) · v, the softmax kept
// running. Where attention.wgsl gives each query row to a pair of
// invocations, which then hold the whole row and its output, here a
// workgroup of THREADS takes BR query rows together and works on them as
// two small products a block of BC keys at a time:
//
// - the block's scores, each invocation SR rows by SC keys of them, read
//   straight from q and k (the cache serves the rows and keys the
//   invocations share; staging them through shared memory measured
//   slower);
// - each row's largest score so far, its scores turned to shares of
//   that, and how much to scale down what the row has so far;
// - the shares times the block's values, added into the output, each
//   invocation TR rows by TC4 fours of it.
//
// At the end each row is divided by the sum of its shares. k and v may
// have a side of 1 for the images or the heads, used for every one.
//
// D4, THREADS, BR, BC, SR, SC, TR and TC4, and the counts below made
// from them, are written in by graph.rs.

struct Params {
    m: u32,
    n: u32,
    heads: u32,
    // Bits: k and v have the images, k and v have the heads, the output
    // has each image's rows with their heads side by side.
    flags: u32,
    kv_heads: u32,
    batches: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> q: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read> k: array<vec4<sf>>;
@group(0) @binding(2) var<storage, read> v: array<vec4<sf>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<sf>>;
@group(0) @binding(4) var<uniform> p: Params;

// Rows and keys of the score tile by invocations.
const GR: u32 = BR / SR;
const GC: u32 = BC / SC;
// Fours of the output's columns by invocations.
const CG: u32 = D4 / TC4;
// Invocations sharing a row's softmax.
const PARTS: u32 = THREADS / BR;

// The block's scores, then shares, key by key, each key's rows.
var<workgroup> shares: array<f32, TILE>;
var<workgroup> parts: array<f32, THREADS>;
var<workgroup> scales: array<f32, BR>;

@compute @workgroup_size(THREADS)
fn main(
    @builtin(local_invocation_index) local: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let batch = group.y + group.z * 65535u;
    // The same for the whole workgroup, so before any barrier.
    if (batch >= p.batches) {
        return;
    }
    let row0 = group.x * BR;
    let image = select(0u, batch / p.heads, (p.flags & 1u) != 0u);
    let head = select(0u, batch % p.heads, (p.flags & 2u) != 0u);
    let kv = (image * p.kv_heads + head) * p.n;
    let qb = batch * p.m;

    // Scores: rows sr + i GR, keys sc + j GC.
    let sr = local / GC;
    let sc = local % GC;
    // Softmax: row `own`, keys `part` + x PARTS.
    let own = local / PARTS;
    let part = local % PARTS;
    // Output: rows rg TR + r, fours cg + t CG.
    let rg = local / CG;
    let cg = local % CG;

    var acc: array<vec4<f32>, ACC>;
    // unroll a ACC
    acc[a] = vec4<f32>(0.0);
    // end unroll
    var top = -3.0e38;
    var total = 0.0;

    for (var key0 = 0u; key0 < p.n; key0 += BC) {
        var s: array<f32, SCORES>;
        // unroll a SCORES
        s[a] = 0.0;
        // end unroll
        var qa: array<u32, SR>;
        // unroll i SR
        qa[i] = (qb + min(row0 + sr + i * GR, p.m - 1u)) * D4;
        // end unroll
        var ka: array<u32, SC>;
        // unroll j SC
        ka[j] = (kv + min(key0 + sc + j * GC, p.n - 1u)) * D4;
        // end unroll
        for (var dq = 0u; dq < D4; dq++) {
            var qs: array<vec4<f32>, SR>;
            // unroll i SR
            qs[i] = vec4<f32>(q[qa[i] + dq]);
            // end unroll
            // unroll j SC
            {
                let kk = vec4<f32>(k[ka[j] + dq]);
                // unroll i SR
                s[i * SC + j] += dot(qs[i], kk);
                // end unroll
            }
            // end unroll
        }
        workgroupBarrier();
        // unroll i SR
        {
            let row = sr + i * GR;
            // unroll j SC
            {
                let key = sc + j * GC;
                let score = select(-3.0e38, s[i * SC + j], key0 + key < p.n);
                shares[key * BR + row] = score;
            }
            // end unroll
        }
        // end unroll
        workgroupBarrier();

        // Each row's largest score so far, then its shares of it.
        var most = -3.0e38;
        for (var x = part; x < BC; x += PARTS) {
            most = max(most, shares[x * BR + own]);
        }
        parts[local] = most;
        workgroupBarrier();
        for (var o = 0u; o < PARTS; o++) {
            most = max(most, parts[own * PARTS + o]);
        }
        let next = max(top, most);
        let scale = exp(top - next);
        top = next;
        var sum = 0.0;
        for (var x = part; x < BC; x += PARTS) {
            let at = x * BR + own;
            let share = exp(shares[at] - next);
            shares[at] = share;
            sum += share;
        }
        total = fma(total, scale, sum);
        if (part == 0u) {
            scales[own] = scale;
        }
        workgroupBarrier();

        // unroll r TR
        {
            let scale = scales[rg * TR + r];
            // unroll t TC4
            acc[r * TC4 + t] *= scale;
            // end unroll
        }
        // end unroll
        for (var kk = 0u; kk < BC; kk++) {
            let va = (kv + min(key0 + kk, p.n - 1u)) * D4;
            var ps: array<f32, TR>;
            // unroll i TR
            ps[i] = shares[kk * BR + rg * TR + i];
            // end unroll
            // unroll t TC4
            {
                let vv = vec4<f32>(v[va + cg + t * CG]);
                // unroll r TR
                acc[r * TC4 + t] = fma(vec4<f32>(ps[r]), vv, acc[r * TC4 + t]);
                // end unroll
            }
            // end unroll
        }
    }

    // Each row's sum of shares, from its parts.
    workgroupBarrier();
    parts[local] = total;
    workgroupBarrier();
    // unroll r TR
    {
        let row = rg * TR + r;
        var sum = 0.0;
        for (var o = 0u; o < PARTS; o++) {
            sum += parts[row * PARTS + o];
        }
        let inverse = 1.0 / sum;
        if (row0 + row < p.m) {
            var at = (qb + row0 + row) * D4;
            if ((p.flags & 4u) != 0u) {
                let image_of = batch / p.heads;
                at = ((image_of * p.m + row0 + row) * p.heads + batch % p.heads) * D4;
            }
            // unroll t TC4
            out[at + cg + t * CG] = vec4<sf>(acc[r * TC4 + t] * inverse);
            // end unroll
        }
    }
    // end unroll
}
