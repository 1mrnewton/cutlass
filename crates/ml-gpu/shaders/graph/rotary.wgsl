// Rotary positions on interleaved pairs: (a, b) becomes
// (a cos - b sin, b cos + a sin), `cos` and `sin` spread over the pairs
// as a binary operation spreads.

struct Params {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    half: vec4<u32>,
    src: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> cos_of: array<sf>;
@group(0) @binding(2) var<storage, read> sin_of: array<sf>;
@group(0) @binding(3) var<storage, read_write> out: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = flat(id);
    if (pair >= p.count) {
        return;
    }
    let c = pair % p.half.w;
    let xx = pair / p.half.w % p.half.z;
    let y = pair / (p.half.w * p.half.z) % p.half.y;
    let n = pair / (p.half.w * p.half.z * p.half.y);
    let f = p.src;
    let at = ((select(n, 0u, f.x == 1u) * f.y + select(y, 0u, f.y == 1u)) * f.z
        + select(xx, 0u, f.z == 1u)) * f.w + select(c, 0u, f.w == 1u);
    let cs = f32(cos_of[at]);
    let sn = f32(sin_of[at]);
    let a = f32(x[pair * 2u]);
    let b = f32(x[pair * 2u + 1u]);
    out[pair * 2u] = sf(a * cs - b * sn);
    out[pair * 2u + 1u] = sf(b * cs + a * sn);
}
