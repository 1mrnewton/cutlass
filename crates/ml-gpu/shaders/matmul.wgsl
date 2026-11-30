// A float multiply between two values the model made, such as attention's
// queries and keys: c = a · b, or a · bᵀ with `b_transposed`, for each of
// `batch` matrices (the workgroups' third side).
//
// Each matrix is read through its offset, its row stride and its stride
// from one batch to the next, so a head's columns are read in place from
// the tensor that holds every head. The tiling is the byte multiply's:
// 64 by 64 per workgroup, 4 by 4 per invocation, 16 steps at a time, with
// any `k` and every edge guarded.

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

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> tile_a: array<f32, 1024>;
var<workgroup> tile_b: array<f32, 1024>;

fn four_a(at: u32) -> vec4<f32> {
    return vec4<f32>(tile_a[at], tile_a[at + 1u], tile_a[at + 2u], tile_a[at + 3u]);
}

fn four_b(at: u32) -> vec4<f32> {
    return vec4<f32>(tile_b[at], tile_b[at + 1u], tile_b[at + 2u], tile_b[at + 3u]);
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
    var acc: array<vec4<f32>, 4>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        // a: invocation `index` loads row index / 4, steps (index % 4) * 4..+4.
        let a_row = row0 + index / 4u;
        let a_step = (index % 4u) * 4u;
        for (var s = 0u; s < 4u; s++) {
            let step = k0 + a_step + s;
            var value = 0.0;
            if (a_row < p.m && step < p.k) {
                value = a[a_base + a_row * p.a_row + step];
            }
            tile_a[(a_step + s) * 64u + index / 4u] = value;
        }
        if (p.b_transposed == 1u) {
            // b holds rows of n, each `k` long: read along k.
            let b_col = col0 + index / 4u;
            let b_step = (index % 4u) * 4u;
            for (var s = 0u; s < 4u; s++) {
                let step = k0 + b_step + s;
                var value = 0.0;
                if (b_col < p.n && step < p.k) {
                    value = b[b_base + b_col * p.b_row + step];
                }
                tile_b[(b_step + s) * 64u + index / 4u] = value;
            }
        } else {
            // b holds rows of k, each `n` long: read along n.
            let step = k0 + index / 16u;
            let b_col = (index % 16u) * 4u;
            for (var s = 0u; s < 4u; s++) {
                let col = col0 + b_col + s;
                var value = 0.0;
                if (col < p.n && step < p.k) {
                    value = b[b_base + step * p.b_row + col];
                }
                tile_b[(index / 16u) * 64u + b_col + s] = value;
            }
        }
        workgroupBarrier();
        for (var s = 0u; s < 16u; s++) {
            let x = four_a(s * 64u + local.y * 4u);
            let y = four_b(s * 64u + local.x * 4u);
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
                c[c_base + row * p.c_row + col] = acc[i][j];
            }
        }
    }
}
