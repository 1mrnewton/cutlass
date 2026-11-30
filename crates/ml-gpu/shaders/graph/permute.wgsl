// The values seen as six sides, put in a new order: `dims` are the
// output's sides and `strides` where each reads src in the input. Sides
// of 1 are skipped. Output value `i` is value `first + i` of the whole
// permuted map, so a part of it can be written alone. graph.rs builds a second pipeline from this one with
// each value four floats, for when the last side is four at a time.

struct Params {
    count: u32,
    first: u32,
    pad1: u32,
    pad2: u32,
    dims_a: vec4<u32>,
    dims_b: vec4<u32>,
    strides_a: vec4<u32>,
    strides_b: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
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
    var rest = p.first + i;
    var src = 0u;
    for (var side = 5; side >= 0; side--) {
        if (dims[side] > 1u) {
            src += rest % dims[side] * strides[side];
            rest = rest / dims[side];
        }
    }
    out[i] = x[src];
}
