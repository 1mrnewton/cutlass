// Relative-position attention's queries with each head's two learned
// biases added, into two tensors: `u` for the content scores and `v` for
// the position ones. The biases are one row of every head's columns.

struct Params {
    time: u32,
    width: u32,
    pad1: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> bias_u: array<f32>;
@group(0) @binding(2) var<storage, read> bias_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x + id.y * 65535u * 256u;
    if (at >= p.time * p.width) {
        return;
    }
    let column = at % p.width;
    u[at] = query[at] + bias_u[column];
    v[at] = query[at] + bias_v[column];
}
