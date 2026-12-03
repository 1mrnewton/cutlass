// `op` between two maps, a side of 1 in either spread over the other's.
// Sides are batch, height, width, channels.

struct Params {
    count: u32,
    op: u32,
    pad0: u32,
    pad1: u32,
    out: vec4<u32>,
    a: vec4<u32>,
    b: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> a: array<sf>;
@group(0) @binding(1) var<storage, read> b: array<sf>;
@group(0) @binding(2) var<storage, read_write> out: array<sf>;
@group(0) @binding(3) var<uniform> p: Params;

fn place(c: u32, x: u32, y: u32, n: u32, src: vec4<u32>) -> u32 {
    let pn = select(n, 0u, src.x == 1u);
    let py = select(y, 0u, src.y == 1u);
    let px = select(x, 0u, src.z == 1u);
    let pc = select(c, 0u, src.w == 1u);
    return ((pn * src.y + py) * src.z + px) * src.w + pc;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    if (at >= p.count) {
        return;
    }
    let c = at % p.out.w;
    let x = at / p.out.w % p.out.z;
    let y = at / (p.out.w * p.out.z) % p.out.y;
    let n = at / (p.out.w * p.out.z * p.out.y);
    let u = f32(a[place(c, x, y, n, p.a)]);
    let v = f32(b[place(c, x, y, n, p.b)]);
    var r: f32;
    switch p.op {
        case 1u: { r = u - v; }
        case 2u: { r = u * v; }
        case 3u: { r = u / v; }
        default: { r = u + v; }
    }
    out[at] = sf(r);
}
