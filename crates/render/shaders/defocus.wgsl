// A clip off the camera's focus, softened: each pixel the even mean of a
// disc around it, its radius what the field says there in sixteenths of
// a pixel, the round opening of a lens. The disc is summed a row at a
// time from that row's running sums; a row's half width is the most
// sixteenths whose square, with the row's own, is within the radius's,
// its whole samples counting 16 times and the two past them as many
// times as the sixteenths left over. The sum is divided by the total with
// the remainder dropped, on whole byte values, as the CPU path does. Past
// an edge the picture is read mirrored, the edge itself not repeated.

struct Soft {
    // Radius base + across x + down y at a pixel centre, at most w.
    field: vec4<f32>,
    // Width, height.
    params: vec4<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> soft: Soft;
@group(0) @binding(3) var sums: texture_2d<u32>;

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

fn byte(x: i32, y: i32, width: i32) -> vec4<u32> {
    return vec4<u32>(round(textureLoad(source, vec2<i32>(mirrored(x, width), y), 0) * 255.0));
}

fn running(y: i32, i: i32) -> vec4<i32> {
    return vec4<i32>(textureLoad(sums, vec2<i32>(i, y), 0));
}

// Row y's pixels below `index`, read mirrored; below 0 the pixels from
// `index` to -1 count against it. One stretch out and back repeats.
fn mirrored_sum(y: i32, index: i32, width: i32) -> vec4<i32> {
    if (width <= 1) {
        return running(y, 1) * index;
    }
    let period = 2 * (width - 1);
    var turns = index / period;
    var rest = index % period;
    if (rest < 0) {
        rest = rest + period;
        turns = turns - 1;
    }
    let all = running(y, width);
    let last = running(y, width - 1);
    let first = running(y, 1);
    var partial = running(y, rest);
    if (rest > width) {
        partial = all + last - running(y, 2 * width - 1 - rest);
    }
    return turns * (all + last - first) + partial;
}

fn isqrt(n: u32) -> u32 {
    var s = u32(sqrt(f32(n)));
    while (s * s > n) {
        s = s - 1u;
    }
    while ((s + 1u) * (s + 1u) <= n) {
        s = s + 1u;
    }
    return s;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = i32(soft.params.x);
    let height = i32(soft.params.y);
    let x = i32(id.x);
    let y = i32(id.y);
    if (x >= width || y >= height) {
        return;
    }
    let reach = min(
        abs(soft.field.x + soft.field.y * (f32(x) + 0.5) + soft.field.z * (f32(y) + 0.5)),
        soft.field.w,
    );
    let radius = u32(floor(reach * 16.0 + 0.5));
    if (radius == 0u) {
        textureStore(output, vec2<i32>(x, y), vec4<f32>(byte(x, y, width)) / 255.0);
        return;
    }
    let rows = i32(radius / 16u);
    var total = vec4<u32>(0u);
    var weight = 0u;
    for (var dy = -rows; dy <= rows; dy = dy + 1) {
        let off = 16u * u32(abs(dy));
        let span = isqrt(radius * radius - off * off);
        let whole = i32(span / 16u);
        let part = span % 16u;
        let row = mirrored(y + dy, height);
        let inside = vec4<u32>(
            mirrored_sum(row, x + whole + 1, width) - mirrored_sum(row, x - whole, width),
        );
        let ends = byte(x - whole - 1, row, width) + byte(x + whole + 1, row, width);
        total = total + 16u * inside + part * ends;
        weight = weight + 16u * (2u * u32(whole) + 1u) + 2u * part;
    }
    textureStore(output, vec2<i32>(x, y), vec4<f32>(total / weight) / 255.0);
}
