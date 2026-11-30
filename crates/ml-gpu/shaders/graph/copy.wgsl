// A run of `count` channels of each pixel copied from `x` (`x_c` wide,
// from `x_first`) into `out` (`out_c` wide, from `out_first`).

struct Params {
    total: u32,
    count: u32,
    x_c: u32,
    x_first: u32,
    out_c: u32,
    out_first: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    if (i >= p.total) {
        return;
    }
    let pixel = i / p.count;
    let channel = i % p.count;
    out[pixel * p.out_c + p.out_first + channel] = x[pixel * p.x_c + p.x_first + channel];
}
