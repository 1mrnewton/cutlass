// permute.wgsl four values at a time: the last side reads on in the
// input in whole fours, and `dims` and `strides` count in fours along it.

struct Params {
    count: u32,
    sides: u32,
    pad1: u32,
    pad2: u32,
    dims_a: vec4<u32>,
    dims_b: vec4<u32>,
    strides_a: vec4<u32>,
    strides_b: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    if (i >= p.count) {
        return;
    }
    let dims = array<u32, 6>(p.dims_a.x, p.dims_a.y, p.dims_a.z, p.dims_a.w, p.dims_b.x, p.dims_b.y);
    let strides = array<u32, 6>(
        p.strides_a.x, p.strides_a.y, p.strides_a.z, p.strides_a.w, p.strides_b.x, p.strides_b.y,
    );
    var rest = i;
    var src = 0u;
    for (var side = 5; side >= 6 - i32(p.sides); side--) {
        src += rest % dims[side] * strides[side];
        rest = rest / dims[side];
    }
    out[i] = x[src];
}
