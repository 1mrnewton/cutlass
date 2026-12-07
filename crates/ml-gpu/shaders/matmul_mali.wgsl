// matmul.wgsl's product for a Mali GPU: no shared memory and few
// registers. Each invocation works out four rows by four columns of `c`,
// reading its rows of `a` four steps at a time and `b` four columns (or,
// transposed, four rows of four steps) at a time straight from memory,
// which the GPU's caches serve to the invocations sharing them; the
// product is stored four columns at a time. matmul4.wgsl's 8 by 8 sums
// an invocation and its tiles in shared memory suit Apple's GPUs, but a
// Mali GPU runs fewer invocations at once past 64 words of registers
// each, and its shared memory is ordinary memory behind the same caches.
//
// `k`, `n`, and every offset and row and batch stride, are whole fours.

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
@group(0) @binding(1) var<storage, read> b: array<vec4<sf>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<sf>>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x * 4u;
    let row0 = id.y * 4u;
    if (col >= p.n || row0 >= p.m) {
        return;
    }
    let a_row = p.a_row / 4u;
    let a_base = (p.a_offset + id.z * p.a_batch) / 4u;
    let last = p.m - 1u;
    let r0 = a_base + min(row0, last) * a_row;
    let r1 = a_base + min(row0 + 1u, last) * a_row;
    let r2 = a_base + min(row0 + 2u, last) * a_row;
    let r3 = a_base + min(row0 + 3u, last) * a_row;
    let b_base = p.b_offset + id.z * p.b_batch;
    let b_row = p.b_row / 4u;
    let k4 = p.k / 4u;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);
    if (p.b_transposed == 1u) {
        // b's rows are c's columns, each k steps long.
        let c0 = (b_base + col * p.b_row) / 4u;
        let c1 = c0 + b_row;
        let c2 = c1 + b_row;
        let c3 = c2 + b_row;
        for (var kk = 0u; kk < k4; kk++) {
            let t0 = vec4<f32>(b[c0 + kk]);
            let t1 = vec4<f32>(b[c1 + kk]);
            let t2 = vec4<f32>(b[c2 + kk]);
            let t3 = vec4<f32>(b[c3 + kk]);
            let a0 = vec4<f32>(a[r0 + kk]);
            let a1 = vec4<f32>(a[r1 + kk]);
            let a2 = vec4<f32>(a[r2 + kk]);
            let a3 = vec4<f32>(a[r3 + kk]);
            s0 += vec4<f32>(dot(a0, t0), dot(a0, t1), dot(a0, t2), dot(a0, t3));
            s1 += vec4<f32>(dot(a1, t0), dot(a1, t1), dot(a1, t2), dot(a1, t3));
            s2 += vec4<f32>(dot(a2, t0), dot(a2, t1), dot(a2, t2), dot(a2, t3));
            s3 += vec4<f32>(dot(a3, t0), dot(a3, t1), dot(a3, t2), dot(a3, t3));
        }
    } else {
        // b's rows are the steps, each n columns wide.
        var at = (b_base + col) / 4u;
        for (var kk = 0u; kk < k4; kk++) {
            let b0 = vec4<f32>(b[at]);
            let b1 = vec4<f32>(b[at + b_row]);
            let b2 = vec4<f32>(b[at + 2u * b_row]);
            let b3 = vec4<f32>(b[at + 3u * b_row]);
            at += 4u * b_row;
            let a0 = vec4<f32>(a[r0 + kk]);
            let a1 = vec4<f32>(a[r1 + kk]);
            let a2 = vec4<f32>(a[r2 + kk]);
            let a3 = vec4<f32>(a[r3 + kk]);
            s0 = fma(vec4<f32>(a0.x), b0, fma(vec4<f32>(a0.y), b1, fma(vec4<f32>(a0.z), b2, fma(vec4<f32>(a0.w), b3, s0))));
            s1 = fma(vec4<f32>(a1.x), b0, fma(vec4<f32>(a1.y), b1, fma(vec4<f32>(a1.z), b2, fma(vec4<f32>(a1.w), b3, s1))));
            s2 = fma(vec4<f32>(a2.x), b0, fma(vec4<f32>(a2.y), b1, fma(vec4<f32>(a2.z), b2, fma(vec4<f32>(a2.w), b3, s2))));
            s3 = fma(vec4<f32>(a3.x), b0, fma(vec4<f32>(a3.y), b1, fma(vec4<f32>(a3.z), b2, fma(vec4<f32>(a3.w), b3, s3))));
        }
    }
    let base = p.c_offset + id.z * p.c_batch + row0 * p.c_row + col;
    c[base / 4u] = vec4<sf>(s0);
    if (row0 + 1u < p.m) {
        c[(base + p.c_row) / 4u] = vec4<sf>(s1);
    }
    if (row0 + 2u < p.m) {
        c[(base + 2u * p.c_row) / 4u] = vec4<sf>(s2);
    }
    if (row0 + 3u < p.m) {
        c[(base + 3u * p.c_row) / 4u] = vec4<sf>(s3);
    }
}
