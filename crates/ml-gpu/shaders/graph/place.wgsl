// Each output pixel read from a place in the input: `mode` 0 padded
// (`fill` 0 zeros, 1 mirrored, 2 the edge repeated), 1 cropped from
// `top`, `left`, 2 rolled `down` and `across` (each already taken mod
// its side).

struct Params {
    count: u32,
    mode: u32,
    fill: u32,
    c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    top: u32,
    left: u32,
    down: u32,
    across: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read_write> out: array<sf>;
@group(0) @binding(2) var<uniform> p: Params;

// The source of `i` along a side of `side` with `before` added, or -1.
fn source(i: u32, before: u32, side: u32) -> i32 {
    let s = i32(i) - i32(before);
    let last = i32(side) - 1;
    if (p.fill == 1u) {
        if (s < 0) {
            return -s;
        }
        if (s > last) {
            return 2 * last - s;
        }
        return s;
    }
    if (p.fill == 2u) {
        return clamp(s, 0, last);
    }
    if (s < 0 || s > last) {
        return -1;
    }
    return s;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    if (i >= p.count) {
        return;
    }
    let channel = i % p.c;
    let pixel = i / p.c;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    var sy: i32;
    var sx: i32;
    if (p.mode == 0u) {
        sy = source(oy, p.top, p.in_h);
        sx = source(ox, p.left, p.in_w);
    } else if (p.mode == 1u) {
        sy = i32(oy + p.top);
        sx = i32(ox + p.left);
    } else {
        sy = i32((oy + p.in_h - p.down) % p.in_h);
        sx = i32((ox + p.in_w - p.across) % p.in_w);
    }
    var v = sf(0.0);
    if (sy >= 0 && sx >= 0) {
        v = x[((n * p.in_h + u32(sy)) * p.in_w + u32(sx)) * p.c + channel];
    }
    out[i] = v;
}
