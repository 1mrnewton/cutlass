// Attention's second product with its softmax done as the scores are
// read: for each batch, each row of scores `s` (m rows of `keys`) turned
// to shares, exp(s - the row's largest) / the row's sum, from `stats`,
// then times `v` (`keys` rows of n). The keys are cut into `parts` runs
// of `run` keys, each run's product written to its own part of `out`,
// for attention_sum.wgsl to add: a few hundred rows over tens of
// thousands of keys then still keep every core busy.
//
// As matmul4.wgsl with `b` as it is: 128 rows by 64 columns a workgroup
// of 128, 8 by 8 an invocation, 16 keys at a time. `keys` and n are
// whole fours.

struct Params {
    m: u32,
    n: u32,
    keys: u32,
    run: u32,
    parts: u32,
    heads: u32,
    // Bits: v has the images, v has the heads.
    flags: u32,
    kv_heads: u32,
}

@group(0) @binding(0) var<storage, read> s: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read> v: array<vec4<sf>>;
@group(0) @binding(2) var<storage, read> stats: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<sf>>;
@group(0) @binding(4) var<uniform> p: Params;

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
    let batch = group.z / p.parts;
    let part = group.z % p.parts;
    let first = part * p.run;
    let last = min(first + p.run, p.keys);
    let image = select(0u, batch / p.heads, (p.flags & 1u) != 0u);
    let head = select(0u, batch % p.heads, (p.flags & 2u) != 0u);
    let kv = (image * p.kv_heads + head) * p.keys;
    let rows = batch * p.m;
    let n4 = p.n / 4u;

    var acc: array<vec4<f32>, 16>;
    for (var k0 = first; k0 < last; k0 += 16u) {
        // unroll q 4
        {
            let at = index + q * 128u;
            let row = at / 4u;
            let kq = at % 4u;
            let step = k0 + kq * 4u;
            let r = row0 + row;
            var four = vec4<f32>(0.0);
            if (r < p.m && step < last) {
                let stat = stats[rows + r];
                four = exp(vec4<f32>(s[((rows + r) * p.keys + step) / 4u]) - vec4<f32>(stat.x)) * stat.y;
            }
            tile_a[row * 4u + kq] = four;
        }
        // end unroll
        // unroll q 2
        {
            let at = index + q * 128u;
            let along = k0 + at / 16u;
            let col = col0 / 4u + at % 16u;
            var four = vec4<f32>(0.0);
            if (along < last && col < n4) {
                four = vec4<f32>(v[(kv + along) * n4 + col]);
            }
            tile_b[at] = four;
        }
        // end unroll
        workgroupBarrier();
        for (var kq = 0u; kq < 4u; kq++) {
            var x: array<vec4<f32>, 8>;
            // unroll r 8
            x[r] = tile_a[(local.y * 8u + r) * 4u + kq];
            // end unroll
            // unroll t 4
            {
                let b0 = tile_b[(kq * 4u + t) * 16u + local.x * 2u];
                let b1 = tile_b[(kq * 4u + t) * 16u + local.x * 2u + 1u];
                // unroll r 8
                acc[r * 2u] = fma(vec4<f32>(x[r][t]), b0, acc[r * 2u]);
                acc[r * 2u + 1u] = fma(vec4<f32>(x[r][t]), b1, acc[r * 2u + 1u]);
                // end unroll
            }
            // end unroll
        }
        workgroupBarrier();
    }
    let base = (group.z * p.m) * n4;
    // unroll i 8
    {
        let row = row0 + local.y * 8u + i;
        if (row < p.m) {
            // unroll h 2
            {
                let col = col0 / 4u + local.x * 2u + h;
                if (col < n4) {
                    out[base + row * n4 + col] = vec4<sf>(acc[i * 2u + h]);
                }
            }
            // end unroll
        }
    }
    // end unroll
}
