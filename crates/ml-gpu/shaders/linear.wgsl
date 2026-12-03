// A linear layer with its weight in bytes: out = x · Wᵀ · scale + bias.
//
// `x` is `m` rows of `k` floats, read as vec4s. `w` is the weight as
// `n` rows of `k` signed bytes, four to a word, lowest byte first; each
// output column has its own scale. The bytes are exact in a float, so the
// sum is the float sum of the stored weight, as the CPU's float multiply
// of the same weight gives it.
//
// One workgroup makes a 128 by 128 tile of the output; each of its 256
// invocations makes 8 rows by 8 columns of it: rows 4 * y + 0..4 and 64
// more, against columns 4 * x + 0..4 and 64 more, written out by hand (as
// loops over arrays the compiler spilled them and ran five times slower).
// A step takes 16 values of `k` from both sides into workgroup memory,
// four rows to a vector, so each invocation reads four vectors for 64
// multiply-adds and neighbours read neighbouring vectors. `k` is a
// multiple of 16; the caller pads it. On the M5 Pro it runs at 2.3 to 4
// TFLOP/s, on the iPhone 16 Pro Max's A18 Pro at about 0.8 (of about 2.3).
//
// The end: `act` 0 keeps the value, 1 is SiLU, 2 is ReLU, 3 is GELU with
// erf (Abramowitz and Stegun's 7.1.26, within 1.5e-7). With `add` set
// the value times `alpha` is added to what `out` holds, for a residual.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    act: u32,
    alpha: f32,
    add: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> scale: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

// Step `s` of the 16, then the tile's 128 rows (or columns) four to a
// vector: entry `s * 32 + q` holds rows 4q to 4q + 3 at that step. A
// vector is only ever stored whole: a store into one lane of a vector in
// workgroup memory was lost on Metal.
var<workgroup> tile_x: array<vec4<f32>, 512>;
var<workgroup> tile_w: array<vec4<f32>, 512>;

fn bytes_of(word: u32) -> vec4<f32> {
    let shifted = vec4<u32>(word << 24u, word << 16u, word << 8u, word);
    return vec4<f32>(bitcast<vec4<i32>>(shifted) >> vec4<u32>(24u));
}

fn erf(x: f32) -> f32 {
    let t = 1.0 / fma(0.3275911, abs(x), 1.0);
    var poly = 1.061405429;
    poly = fma(poly, t, -1.453152027);
    poly = fma(poly, t, 1.421413741);
    poly = fma(poly, t, -0.284496736);
    poly = fma(poly, t, 0.254829592);
    let value = fma(-poly * t, exp(-x * x), 1.0);
    return select(value, -value, x < 0.0);
}

fn finish(value: f32) -> f32 {
    if (p.act == 1u) {
        return value / (1.0 + exp(-value));
    }
    if (p.act == 2u) {
        return max(value, 0.0);
    }
    if (p.act == 3u) {
        let half = value * 0.5;
        return fma(half, erf(value * 0.70710678), half);
    }
    return value;
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 128u;
    let col0 = group.x * 128u;
    let words = p.k / 4u;
    // The first half of the invocations loads the input, the second the
    // weight: four rows of one word (four steps) each, turned so that each
    // step's four rows are one vector.
    let loader = index % 128u;
    let block = loader / 4u;
    let quad = loader % 4u;
    let loads_x = index < 128u;
    // Rows 4 * local.y + 0..4 and 64 on, against columns 4 * local.x + 0..4
    // and 64 on.
    var acc: array<vec4<f32>, 4>;
    var acc2: array<vec4<f32>, 4>;
    var acc3: array<vec4<f32>, 4>;
    var acc4: array<vec4<f32>, 4>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        let word = k0 / 4u + quad;
        var r0 = vec4<f32>(0.0);
        var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0);
        var r3 = vec4<f32>(0.0);
        if (loads_x) {
            let row = row0 + block * 4u;
            if (row < p.m) {
                r0 = x[row * words + word];
            }
            if (row + 1u < p.m) {
                r1 = x[(row + 1u) * words + word];
            }
            if (row + 2u < p.m) {
                r2 = x[(row + 2u) * words + word];
            }
            if (row + 3u < p.m) {
                r3 = x[(row + 3u) * words + word];
            }
        } else {
            let col = col0 + block * 4u;
            if (col < p.n) {
                r0 = bytes_of(w[col * words + word]);
            }
            if (col + 1u < p.n) {
                r1 = bytes_of(w[(col + 1u) * words + word]);
            }
            if (col + 2u < p.n) {
                r2 = bytes_of(w[(col + 2u) * words + word]);
            }
            if (col + 3u < p.n) {
                r3 = bytes_of(w[(col + 3u) * words + word]);
            }
        }
        let at = quad * 4u * 32u + block;
        let s0 = vec4<f32>(r0.x, r1.x, r2.x, r3.x);
        let s1 = vec4<f32>(r0.y, r1.y, r2.y, r3.y);
        let s2 = vec4<f32>(r0.z, r1.z, r2.z, r3.z);
        let s3 = vec4<f32>(r0.w, r1.w, r2.w, r3.w);
        if (loads_x) {
            tile_x[at] = s0;
            tile_x[at + 32u] = s1;
            tile_x[at + 64u] = s2;
            tile_x[at + 96u] = s3;
        } else {
            tile_w[at] = s0;
            tile_w[at + 32u] = s1;
            tile_w[at + 64u] = s2;
            tile_w[at + 96u] = s3;
        }
        workgroupBarrier();
        for (var s = 0u; s < 16u; s++) {
            let a = tile_x[s * 32u + local.y];
            let a2 = tile_x[s * 32u + 16u + local.y];
            let b = tile_w[s * 32u + local.x];
            let b2 = tile_w[s * 32u + 16u + local.x];
            acc[0] = fma(vec4<f32>(a.x), b, acc[0]);
            acc[1] = fma(vec4<f32>(a.y), b, acc[1]);
            acc[2] = fma(vec4<f32>(a.z), b, acc[2]);
            acc[3] = fma(vec4<f32>(a.w), b, acc[3]);
            acc2[0] = fma(vec4<f32>(a.x), b2, acc2[0]);
            acc2[1] = fma(vec4<f32>(a.y), b2, acc2[1]);
            acc2[2] = fma(vec4<f32>(a.z), b2, acc2[2]);
            acc2[3] = fma(vec4<f32>(a.w), b2, acc2[3]);
            acc3[0] = fma(vec4<f32>(a2.x), b, acc3[0]);
            acc3[1] = fma(vec4<f32>(a2.y), b, acc3[1]);
            acc3[2] = fma(vec4<f32>(a2.z), b, acc3[2]);
            acc3[3] = fma(vec4<f32>(a2.w), b, acc3[3]);
            acc4[0] = fma(vec4<f32>(a2.x), b2, acc4[0]);
            acc4[1] = fma(vec4<f32>(a2.y), b2, acc4[1]);
            acc4[2] = fma(vec4<f32>(a2.z), b2, acc4[2]);
            acc4[3] = fma(vec4<f32>(a2.w), b2, acc4[3]);
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 8u; i++) {
        var row = row0 + local.y * 4u + i;
        if (i >= 4u) {
            row = row0 + 64u + local.y * 4u + i - 4u;
        }
        if (row >= p.m) {
            continue;
        }
        for (var j = 0u; j < 8u; j++) {
            var col = col0 + local.x * 4u + j;
            if (j >= 4u) {
                col = col0 + 64u + local.x * 4u + j - 4u;
            }
            if (col >= p.n) {
                continue;
            }
            var sum = 0.0;
            if (i < 4u) {
                if (j < 4u) {
                    sum = acc[i][j];
                } else {
                    sum = acc2[i][j - 4u];
                }
            } else {
                if (j < 4u) {
                    sum = acc3[i - 4u][j];
                } else {
                    sum = acc4[i - 4u][j - 4u];
                }
            }
            let value = finish(fma(sum, scale[col], bias[col]));
            let at = row * p.n + col;
            if (p.add == 1u) {
                out[at] = fma(value, p.alpha, out[at]);
            } else {
                out[at] = value;
            }
        }
    }
}
