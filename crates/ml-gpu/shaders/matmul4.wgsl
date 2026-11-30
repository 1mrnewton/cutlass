// matmul.wgsl's product when each row of `a` can be read four steps at a
// time: `k`, and `a`'s offset, row stride and batch stride, are whole
// fours. As graph/conv4.wgsl: 128 rows by 64 columns per workgroup of
// 128, 8 by 8 per invocation, 16 steps at a time, in f32.
//
// Two pipelines are built from this source: a line ending `// across`
// is kept only in the one for `b` as it is (rows of `k` steps, each `n`
// long, read a float at a time), one ending `// down` only in the one for
// `b` transposed (rows of `n` columns, each `k` steps long), which reads
// `b` four steps at a time too, so its offset and strides must be whole
// fours as well.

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

@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<f32>; // across
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>; // down
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

// Each of the tile's 128 rows by its four steps of four. For `b` as it
// is, each of the 16 steps by the tile's 64 columns, four to a vector;
// transposed, each of the 64 columns by its four steps of four.
var<workgroup> tile_a: array<vec4<f32>, 512>;
var<workgroup> tile_b: array<vec4<f32>, 256>;

@compute @workgroup_size(8, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 128u;
    let col0 = group.x * 64u;
    let a_base = p.a_offset + group.z * p.a_batch;
    let b_base = p.b_offset + group.z * p.b_batch;
    let c_base = p.c_offset + group.z * p.c_batch;

    var acc: array<vec4<f32>, 16>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        // unroll q 4
        {
            let at = index + q * 128u;
            let row = at / 4u;
            let kq = at % 4u;
            let step = k0 + kq * 4u;
            let r = row0 + row;
            var four = vec4<f32>(0.0);
            if (r < p.m && step < p.k) {
                four = a[(a_base + r * p.a_row + step) / 4u];
            }
            tile_a[row * 4u + kq] = four;
        }
        // end unroll
        // unroll q 2
        {
            let at = index + q * 128u;
            let along = k0 + at / 16u; // across
            let col = col0 + (at % 16u) * 4u; // across
            var four = vec4<f32>(0.0); // across
            if (along < p.k) { // across
                let start = b_base + along * p.b_row + col; // across
                if (col + 3u < p.n) { // across
                    four = vec4<f32>(b[start], b[start + 1u], b[start + 2u], b[start + 3u]); // across
                } else { // across
                    for (var j = 0u; j < 4u; j++) { // across
                        if (col + j < p.n) { // across
                            four[j] = b[start + j]; // across
                        } // across
                    } // across
                } // across
            } // across
            tile_b[at] = four; // across
            let col = col0 + at / 4u; // down
            let step = k0 + (at % 4u) * 4u; // down
            var four = vec4<f32>(0.0); // down
            if (col < p.n && step < p.k) { // down
                four = b[(b_base + col * p.b_row + step) / 4u]; // down
            } // down
            tile_b[at] = four; // down
        }
        // end unroll
        workgroupBarrier();
        for (var kq = 0u; kq < 4u; kq++) {
            var x: array<vec4<f32>, 8>;
            // unroll r 8
            x[r] = tile_a[(local.y * 8u + r) * 4u + kq];
            // end unroll
            var y: array<vec4<f32>, 8>; // down
            // unroll j 8
            y[j] = tile_b[(local.x * 8u + j) * 4u + kq]; // down
            // end unroll
            // unroll t 4
            {
                let b0 = tile_b[(kq * 4u + t) * 16u + local.x * 2u]; // across
                let b1 = tile_b[(kq * 4u + t) * 16u + local.x * 2u + 1u]; // across
                let b0 = vec4<f32>(y[0][t], y[1][t], y[2][t], y[3][t]); // down
                let b1 = vec4<f32>(y[4][t], y[5][t], y[6][t], y[7][t]); // down
                // unroll r 8
                acc[r * 2u] = fma(vec4<f32>(x[r][t]), b0, acc[r * 2u]);
                acc[r * 2u + 1u] = fma(vec4<f32>(x[r][t]), b1, acc[r * 2u + 1u]);
                // end unroll
            }
            // end unroll
        }
        workgroupBarrier();
    }
    // unroll i 8
    {
        let row = row0 + local.y * 8u + i;
        if (row < p.m) {
            // unroll h 2
            {
                let sum = acc[i * 2u + h];
                let col = col0 + local.x * 8u + h * 4u;
                let at = c_base + row * p.c_row + col;
                for (var j = 0u; j < 4u; j++) {
                    if (col + j < p.n) {
                        c[at + j] = sum[j];
                    }
                }
            }
            // end unroll
        }
    }
    // end unroll
}
