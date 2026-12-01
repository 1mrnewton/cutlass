
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var selection: texture_2d<f32>;
// A mask, or for a selection: the canvas-to-clip frame in frame0,
// frame1.xy and frame2.xyz, invert in frame1.w, and the selection's size
// in shape0.xy.
@group(0) @binding(2) var<uniform> mask: CanvasMask;

struct Out {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Out {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    var out: Out;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn selected(x: i32, y: i32) -> f32 {
    return textureLoad(selection, vec2<i32>(x, y), 0).r;
}

// How much of the object is at canvas pixel centre `pixel`: 0 off the clip.
fn selection_coverage(pixel: vec2<f32>) -> f32 {
    let point = mask_frame_point(mask.frame0, mask.frame1, mask.frame2, pixel);
    let u = point.x;
    let v = point.y;
    if (point.z < 0.5 || u < -1.0 || u > 1.0 || v < -1.0 || v > 1.0) {
        return 0.0;
    }
    let w = mask.shape0.x;
    let h = mask.shape0.y;
    let x = clamp((u + 1.0) * 0.5 * w - 0.5, 0.0, w - 1.0);
    let y = clamp((1.0 - v) * 0.5 * h - 0.5, 0.0, h - 1.0);
    let x0 = i32(x);
    let y0 = i32(y);
    let x1 = min(x0 + 1, i32(w) - 1);
    let y1 = min(y0 + 1, i32(h) - 1);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let top = selected(x0, y0) + (selected(x1, y0) - selected(x0, y0)) * fx;
    let bottom = selected(x0, y1) + (selected(x1, y1) - selected(x0, y1)) * fx;
    return top + (bottom - top) * fy;
}

@fragment
fn fs_select(in: Out) -> @location(0) vec4<f32> {
    let c = textureLoad(picture, vec2<i32>(in.position.xy), 0);
    var keep = selection_coverage(in.position.xy);
    if (mask.frame1.w > 0.5) {
        keep = 1.0 - keep;
    }
    return c * clamp(keep, 0.0, 1.0);
}
