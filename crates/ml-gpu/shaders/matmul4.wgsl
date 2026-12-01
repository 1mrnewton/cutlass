// matmul.wgsl's product when each row of `a` can be read four steps at a
// time: `k`, and `a`'s offset, row stride and batch stride, are whole
// fours. As graph/conv4.wgsl: 128 rows by 64 columns per workgroup of
// 128, 8 by 8 per invocation (rows 16 apart, columns in two fours 32
// apart), 16 steps at a time, in f32.
//
// Two pipelines are built from this source: a line ending `// across`
// is kept only in the one for `b` as it is (rows of `k` steps, each `n`
// long, read a float at a time), one ending `// down` only in the one for
// `b` transposed (rows of `n` columns, each `k` steps long), which reads
// `b` four steps at a time too, so its offset and strides must be whole
// fours as well, and lays each four out down the tile as `b` as it is
// lies, so the multiply is the same. Storing the product four at a time
// was slower here (SAM 2's shares times its values 4.5 to 4.9 ms).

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

@group(0) @binding(0) var<storage, read> a: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read> b: array<sf>; // across
@group(0) @binding(1) var<storage, read> b: array<vec4<sf>>; // down
@group(0) @binding(2) var<storage, read_write> c: array<sf>;
@group(0) @binding(3) var<uniform> p: Params;

// Each of the tile's 128 rows by its four steps of four; each of the 16
// steps by the tile's 64 columns, four to a vector.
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
                four = vec4<f32>(a[(a_base + r * p.a_row + step) / 4u]);
            }
            tile_a[row * 4u + kq] = four;
        }
        // end unroll
        // unroll q 2
        { // across
            let at = index + q * 128u; // across
            let along = k0 + at / 16u; // across
            let col = col0 + (at % 16u) * 4u; // across
            var four = vec4<f32>(0.0); // across
            if (along < p.k) { // across
                let start = b_base + along * p.b_row + col; // across
                if (col + 3u < p.n) { // across
                    four = vec4<f32>(f32(b[start]), f32(b[start + 1u]), f32(b[start + 2u]), f32(b[start + 3u])); // across
                } else { // across
                    for (var j = 0u; j < 4u; j++) { // across
                        if (col + j < p.n) { // across
                            four[j] = f32(b[start + j]); // across
                        } // across
                    } // across
                } // across
            } // across
            tile_b[at] = four; // across
        } // across
        // end unroll
        // Transposed: four columns' four steps read, and turned to four
        // steps' four columns.
        if (index < 64u) { // down
            let cg = index % 16u; // down
            let kq = index / 16u; // down
            let step = k0 + kq * 4u; // down
            var fours: array<vec4<f32>, 4>; // down
            for (var j = 0u; j < 4u; j++) { // down
                let col = col0 + cg * 4u + j; // down
                fours[j] = vec4<f32>(0.0); // down
                if (col < p.n && step < p.k) { // down
                    fours[j] = vec4<f32>(b[(b_base + col * p.b_row + step) / 4u]); // down
                } // down
            } // down
            for (var j = 0u; j < 4u; j++) { // down
                tile_b[(kq * 4u + j) * 16u + cg] = vec4<f32>(fours[0][j], fours[1][j], fours[2][j], fours[3][j]); // down
            } // down
        } // down
        workgroupBarrier();
        for (var kq = 0u; kq < 4u; kq++) {
            var x: array<vec4<f32>, 8>;
            // unroll r 8
            x[r] = tile_a[(local.y + r * 16u) * 4u + kq];
            // end unroll
            // unroll t 4
            {
                let b0 = tile_b[(kq * 4u + t) * 16u + local.x];
                let b1 = tile_b[(kq * 4u + t) * 16u + local.x + 8u];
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
        let row = row0 + local.y + i * 16u;
        if (row < p.m) {
            // unroll h 2
            {
                let sum = acc[i * 2u + h];
                let col = col0 + h * 32u + local.x * 4u;
                let at = c_base + row * p.c_row + col;
                for (var j = 0u; j < 4u; j++) {
                    if (col + j < p.n) {
                        c[at + j] = sf(sum[j]);
                    }
                }
            }
            // end unroll
        }
    }
    // end unroll
}
