// The gate before the block's depthwise convolution: each row of
// `2 * width` becomes its first half times the sigmoid of its second.

struct Params {
    time: u32,
    width: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x + id.y * 65535u * 256u;
    if (at >= p.time * p.width) {
        return;
    }
    let frame = at / p.width;
    let channel = at % p.width;
    let left = input[frame * 2u * p.width + channel];
    let right = input[frame * 2u * p.width + p.width + channel];
    out[at] = left / (1.0 + exp(-right));
}
