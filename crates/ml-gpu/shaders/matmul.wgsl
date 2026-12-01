// A float multiply between two values the model made, such as attention's
// queries and keys: c = a · b, or a · bᵀ with `b_transposed`, for each of
// `batch` matrices (the workgroups' third side).
//
// Each matrix is read through its offset, its row stride and its stride
// from one batch to the next, so a head's columns are read in place from
// the tensor that holds every head. 64 by 64 per workgroup, 4 by 4 per
// invocation, 16 steps at a time, with any `k` and every edge guarded.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    b_transposed: u32,
    a_offset: u32,
    a_row: u32,
    a_batch: u32,
    b_offset: u32,
    b_row: u32,
    b_batch: u32,
    c_offset: u32,
    c_row: u32,
    c_batch: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> a: array<sf>;
@group(0) @binding(1) var<storage, read> b: array<sf>;
@group(0) @binding(2) var<storage, read_write> c: array<sf>;
@group(0) @binding(3) var<uniform> p: Params;

// Step `s` of the 16, then the tile's 64 rows (or columns) four to a
// vector. A vector is only ever stored whole: a store into one lane of a
// vector in workgroup memory was lost on Metal.
var<workgroup> tile_a: array<vec4<f32>, 256>;
var<workgroup> tile_b: array<vec4<f32>, 256>;

// `matrix[base + row * stride + step]`, or 0 past an edge.
fn a_at(base: u32, row: u32, step: u32) -> f32 {
    if (row < p.m && step < p.k) {
        return f32(a[base + row * p.a_row + step]);
    }
    return 0.0;
}

fn b_at(base: u32, row: u32, step: u32) -> f32 {
    if (row < p.n && step < p.k) {
        return f32(b[base + row * p.b_row + step]);
    }
    return 0.0;
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 64u;
    let col0 = group.x * 64u;
    let a_base = p.a_offset + group.z * p.a_batch;
    let b_base = p.b_offset + group.z * p.b_batch;
    let c_base = p.c_offset + group.z * p.c_batch;
    // Loads along k: four rows (or columns) at one step each.
    let block = index / 16u;
    let lane = index % 16u;
    var acc: array<vec4<f32>, 4>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        let step = k0 + lane;
        let row = row0 + block * 4u;
        tile_a[lane * 16u + block] = vec4<f32>(
            a_at(a_base, row, step),
            a_at(a_base, row + 1u, step),
            a_at(a_base, row + 2u, step),
            a_at(a_base, row + 3u, step),
        );
        if (p.b_transposed == 1u) {
            // b holds rows of n, each `k` long: read along k.
            let col = col0 + block * 4u;
            tile_b[lane * 16u + block] = vec4<f32>(
                b_at(b_base, col, step),
                b_at(b_base, col + 1u, step),
                b_at(b_base, col + 2u, step),
                b_at(b_base, col + 3u, step),
            );
        } else {
            // b holds rows of k, each `n` long: four columns of one step.
            let along = k0 + block;
            let col = col0 + lane * 4u;
            var four = vec4<f32>(0.0);
            if (along < p.k) {
                let at = b_base + along * p.b_row + col;
                for (var j = 0u; j < 4u; j++) {
                    if (col + j < p.n) {
                        four[j] = f32(b[at + j]);
                    }
                }
            }
            tile_b[block * 16u + lane] = four;
        }
        workgroupBarrier();
        for (var s = 0u; s < 16u; s++) {
            let x = tile_a[s * 16u + local.y];
            let y = tile_b[s * 16u + local.x];
            acc[0] = fma(vec4<f32>(x.x), y, acc[0]);
            acc[1] = fma(vec4<f32>(x.y), y, acc[1]);
            acc[2] = fma(vec4<f32>(x.z), y, acc[2]);
            acc[3] = fma(vec4<f32>(x.w), y, acc[3]);
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let row = row0 + local.y * 4u + i;
        if (row >= p.m) {
            continue;
        }
        for (var j = 0u; j < 4u; j++) {
            let col = col0 + local.x * 4u + j;
            if (col < p.n) {
                c[c_base + row * p.c_row + col] = sf(acc[i][j]);
            }
        }
    }
}
