// A linear layer with its weight in bytes: out = x · Wᵀ · scale + bias.
//
// `x` is `m` rows of `k` floats, read as vec4s. `w` is the weight as
// `n` rows of `k` signed bytes, four to a word, lowest byte first; each
// output column has its own scale. The bytes are exact in a float, so the
// sum is the float sum of the stored weight, as the CPU's float multiply
// of the same weight gives it.
//
// One workgroup makes a 64 row by 128 column tile of the output; each of
// its 256 invocations makes 4 rows by 8 columns of it, written out by hand
// (as loops over arrays the compiler spilled them and ran five times
// slower on the M5 Pro). A step takes 16 values of
// `k` from both sides into workgroup memory. `k` is a multiple of 16; the
// caller pads it.
//
// The end: `act` 0 keeps the value, 1 is SiLU, 2 is ReLU. With `add` set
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

// Step `s` of the 16, then the tile's 64 rows (or columns). Plain floats:
// a store into one lane of a vector in workgroup memory was lost on Metal.
var<workgroup> tile_x: array<f32, 1024>;
var<workgroup> tile_w: array<f32, 2048>;

fn four_x(at: u32) -> vec4<f32> {
    return vec4<f32>(tile_x[at], tile_x[at + 1u], tile_x[at + 2u], tile_x[at + 3u]);
}

fn four_w(at: u32) -> vec4<f32> {
    return vec4<f32>(tile_w[at], tile_w[at + 1u], tile_w[at + 2u], tile_w[at + 3u]);
}

fn bytes_of(word: u32) -> vec4<f32> {
    let shifted = vec4<u32>(word << 24u, word << 16u, word << 8u, word);
    return vec4<f32>(bitcast<vec4<i32>>(shifted) >> vec4<u32>(24u));
}

fn finish(value: f32) -> f32 {
    if (p.act == 1u) {
        return value / (1.0 + exp(-value));
    }
    if (p.act == 2u) {
        return max(value, 0.0);
    }
    return value;
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 64u;
    let col0 = group.x * 128u;
    let words = p.k / 4u;
    // What this invocation loads: one row of the tile, four steps of it.
    let load_row = index / 4u;
    let quad = index % 4u;
    var acc: array<vec4<f32>, 4>;
    var acc2: array<vec4<f32>, 4>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        let word = k0 / 4u + quad;
        var xs = vec4<f32>(0.0);
        let x_row = row0 + load_row;
        if (x_row < p.m) {
            xs = x[x_row * words + word];
        }
        var ws = vec4<f32>(0.0);
        let w_row = col0 + load_row;
        if (w_row < p.n) {
            ws = bytes_of(w[w_row * words + word]);
        }
        var ws2 = vec4<f32>(0.0);
        let w_row2 = col0 + 64u + load_row;
        if (w_row2 < p.n) {
            ws2 = bytes_of(w[w_row2 * words + word]);
        }
        let step = quad * 4u;
        for (var c = 0u; c < 4u; c++) {
            tile_x[(step + c) * 64u + load_row] = xs[c];
            tile_w[(step + c) * 128u + load_row] = ws[c];
            tile_w[(step + c) * 128u + 64u + load_row] = ws2[c];
        }
        workgroupBarrier();
        for (var s = 0u; s < 16u; s++) {
            let a = four_x(s * 64u + local.y * 4u);
            let b = four_w(s * 128u + local.x * 8u);
            let b2 = four_w(s * 128u + local.x * 8u + 4u);
            acc[0] = fma(vec4<f32>(a.x), b, acc[0]);
            acc[1] = fma(vec4<f32>(a.y), b, acc[1]);
            acc[2] = fma(vec4<f32>(a.z), b, acc[2]);
            acc[3] = fma(vec4<f32>(a.w), b, acc[3]);
            acc2[0] = fma(vec4<f32>(a.x), b2, acc2[0]);
            acc2[1] = fma(vec4<f32>(a.y), b2, acc2[1]);
            acc2[2] = fma(vec4<f32>(a.z), b2, acc2[2]);
            acc2[3] = fma(vec4<f32>(a.w), b2, acc2[3]);
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let row = row0 + local.y * 4u + i;
        if (row >= p.m) {
            continue;
        }
        for (var j = 0u; j < 8u; j++) {
            let col = col0 + local.x * 8u + j;
            if (col >= p.n) {
                continue;
            }
            var sum = 0.0;
            if (j < 4u) {
                sum = acc[i][j];
            } else {
                sum = acc2[i][j - 4u];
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
