// A clip off the camera's focus, softened: one box blur along rows or
// columns, each output pixel's box as wide as the field says there, in
// sixteenths of a pixel. The whole samples in it count 16 times, the two
// past them as many times as the sixteenths left over, and the sum is
// divided by the total with the remainder dropped, on whole byte values,
// as the CPU path does. Past an edge the line is read mirrored, the edge
// itself not repeated.

struct Soft {
    // Half width base + across x + down y at a pixel centre, at most w.
    field: vec4<f32>,
    // 1 for rows and 0 for columns, width, height.
    params: vec4<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> soft: Soft;

fn mirrored(index: i32, length: i32) -> i32 {
    if (length <= 1) {
        return 0;
    }
    let period = 2 * (length - 1);
    var folded = index % period;
    if (folded < 0) {
        folded = folded + period;
    }
    if (folded < length) {
        return folded;
    }
    return period - folded;
}

fn sample(line: i32, index: i32, length: i32, rows: bool) -> vec4<u32> {
    let at = mirrored(index, length);
    var point = vec2<i32>(at, line);
    if (!rows) {
        point = vec2<i32>(line, at);
    }
    return vec4<u32>(round(textureLoad(source, point, 0) * 255.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let rows = soft.params.x == 1u;
    let width = i32(soft.params.y);
    let height = i32(soft.params.z);
    let x = i32(id.x);
    let y = i32(id.y);
    if (x >= width || y >= height) {
        return;
    }
    let half = min(
        abs(soft.field.x + soft.field.y * (f32(x) + 0.5) + soft.field.z * (f32(y) + 0.5)),
        soft.field.w,
    );
    let sixteenths = u32(floor(half * 16.0 + 0.5));
    let whole = i32(sixteenths / 16u);
    let part = sixteenths % 16u;
    var line = y;
    var index = x;
    var length = width;
    if (!rows) {
        line = x;
        index = y;
        length = height;
    }
    if (sixteenths == 0u) {
        textureStore(output, vec2<i32>(x, y), vec4<f32>(sample(line, index, length, rows)) / 255.0);
        return;
    }
    var inside = vec4<u32>(0u);
    for (var k = -whole; k <= whole; k = k + 1) {
        inside = inside + sample(line, index + k, length, rows);
    }
    let ends = sample(line, index - whole - 1, length, rows)
        + sample(line, index + whole + 1, length, rows);
    let weight = 16u * (2u * u32(whole) + 1u) + 2u * part;
    let out = (16u * inside + part * ends) / weight;
    textureStore(output, vec2<i32>(x, y), vec4<f32>(out) / 255.0);
}
