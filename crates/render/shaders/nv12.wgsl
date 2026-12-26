// The canvas as NV12, the picture a video encoder takes, drawn into a
// picture of whole-number bytes a quarter as wide and half as tall again
// as the canvas. Each of its pixels holds four bytes that lie side by side
// in the NV12 picture: in the canvas's rows, the luma of four pixels; in
// the half as many rows under them, Cb and Cr of two 2 by 2 blocks. Read
// back row by row that is the NV12 picture, with nothing left to convert
// on the CPU. Four bytes are worked out in each pixel drawn, as a pixel
// drawn for every byte took an integrated GPU longer than the bytes saved.
//
// Each byte is the one `cutlass_color::nv12::write_rgba` gives for the
// canvas's bytes, worked out in whole numbers as it is there: BT.709 in
// limited range, rounded to the nearest code, a chroma sample from the sum
// of its block. The alpha byte is not read.

@group(0) @binding(0) var canvas: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

// The red, green and blue bytes of the canvas's pixel at `at`, or of the
// last pixel of its row for one past it: a canvas whose width is not a
// multiple of four has a last pixel drawn with two bytes nobody reads.
fn bytes(at: vec2<i32>) -> vec3<i32> {
    let last = i32(textureDimensions(canvas).x) - 1;
    let inside = vec2<i32>(min(at.x, last), at.y);
    return vec3<i32>(textureLoad(canvas, inside, 0).rgb * 255.0 + 0.5);
}

// The luma byte of the pixel at `at`.
fn luma(at: vec2<i32>) -> u32 {
    let c = bytes(at);
    let value = 16 + ((11966 * c.r + 40254 * c.g + 4064 * c.b + 32768) >> 16u);
    return u32(clamp(value, 0, 255));
}

// The Cb and Cr bytes of the 2 by 2 block whose first pixel is `at`.
fn chroma(at: vec2<i32>) -> vec2<u32> {
    let sum = bytes(at)
        + bytes(at + vec2<i32>(1, 0))
        + bytes(at + vec2<i32>(0, 1))
        + bytes(at + vec2<i32>(1, 1));
    let cb = 128 + ((-6596 * sum.r - 22188 * sum.g + 28784 * sum.b + 131072) >> 18u);
    let cr = 128 + ((28784 * sum.r - 26145 * sum.g - 2639 * sum.b + 131072) >> 18u);
    return vec2<u32>(u32(clamp(cb, 0, 255)), u32(clamp(cr, 0, 255)));
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<u32> {
    let at = vec2<i32>(position.xy);
    let rows = i32(textureDimensions(canvas).y);
    // The first of the four canvas pixels this one holds bytes of.
    let x = at.x * 4;
    if at.y < rows {
        return vec4<u32>(
            luma(vec2<i32>(x, at.y)),
            luma(vec2<i32>(x + 1, at.y)),
            luma(vec2<i32>(x + 2, at.y)),
            luma(vec2<i32>(x + 3, at.y)),
        );
    }
    let y = (at.y - rows) * 2;
    return vec4<u32>(chroma(vec2<i32>(x, y)), chroma(vec2<i32>(x + 2, y)));
}
