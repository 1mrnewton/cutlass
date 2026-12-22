
struct StackMask {
    frame0: vec4<f32>,
    frame1: vec4<f32>,
    shape0: vec4<f32>,
    shape1: vec4<f32>,
    // mode, drawn (1 with a picture, 2 without), reach, atlas row
    art0: vec4<f32>,
    // picture width, height
    art1: vec4<f32>,
    // The frame's divisor row, as CanvasMask's.
    frame2: vec4<f32>,
}

struct MaskStack {
    // count, what is kept before the first
    head: vec4<f32>,
    masks: array<StackMask, 8>,
}

// The atlas is the including shader's global `atlas`, read directly: a
// texture handed to a function as an argument crashes Mali's Vulkan shader
// compiler (Pixel 6 Pro, spir2lir::image_addr_is_yuv) while it builds the
// pipeline.
fn stack_art_at(x: i32, y: i32) -> f32 {
    return textureLoad(atlas, vec2<i32>(x, y), 0).r;
}

fn stack_art(m: StackMask, pixel: vec2<f32>) -> f32 {
    let point = mask_frame_point(m.frame0, m.frame1, m.frame2, pixel);
    let u = point.x;
    let v = point.y;
    let turn = radians(m.shape1.x);
    let s = sin(turn);
    let c = cos(turn);
    let halves = mask_halves(m.shape1.w);
    let du = (u - m.shape0.x) * halves.x;
    let dv = (v - m.shape0.y) * halves.y;
    let reach = m.art0.z;
    let x = (c * du + s * dv) / (max(m.shape0.z, 1e-4) * halves.x) / reach;
    let y = (-s * du + c * dv) / (max(m.shape0.w, 1e-4) * halves.y) / reach;
    var keep = 0.0;
    if (x >= -1.0 && x <= 1.0 && y >= -1.0 && y <= 1.0) {
        let w = m.art1.x;
        let h = m.art1.y;
        let px = clamp((x + 1.0) * 0.5 * w - 0.5, 0.0, w - 1.0);
        let py = clamp((1.0 - y) * 0.5 * h - 0.5, 0.0, h - 1.0);
        let x0 = i32(px);
        let y0 = i32(py);
        let x1 = min(x0 + 1, i32(w) - 1);
        let y1 = min(y0 + 1, i32(h) - 1);
        let fx = px - f32(x0);
        let fy = py - f32(y0);
        let row = i32(m.art0.w);
        let top = stack_art_at(x0, row + y0)
            + (stack_art_at(x1, row + y0) - stack_art_at(x0, row + y0)) * fx;
        let bottom = stack_art_at(x0, row + y1)
            + (stack_art_at(x1, row + y1) - stack_art_at(x0, row + y1)) * fx;
        keep = top + (bottom - top) * fy;
    }
    if (m.frame1.w > 0.5) {
        keep = 1.0 - keep;
    }
    return clamp(keep, 0.0, 1.0);
}

fn stack_one(m: StackMask, pixel: vec2<f32>) -> f32 {
    if (m.art0.y > 1.5) {
        return select(0.0, 1.0, m.frame1.w > 0.5);
    }
    if (m.art0.y > 0.5) {
        return stack_art(m, pixel);
    }
    return mask_coverage(CanvasMask(m.frame0, m.frame1, m.shape0, m.shape1, m.frame2), pixel);
}

fn mask_stack(stack: MaskStack, pixel: vec2<f32>) -> f32 {
    let count = u32(stack.head.x + 0.5);
    if (count == 0u) {
        return 1.0;
    }
    // Behind the camera the layer is not drawn, and its masks keep nothing.
    let first = stack.masks[0];
    if (mask_frame_point(first.frame0, first.frame1, first.frame2, pixel).z < 0.5) {
        return 0.0;
    }
    var kept = stack.head.y;
    for (var index = 0u; index < min(count, 8u); index = index + 1u) {
        let m = stack.masks[index];
        let cover = clamp(stack_one(m, pixel), 0.0, 1.0);
        let mode = u32(m.art0.x + 0.5);
        if (mode == 0u) {
            kept = kept + cover - kept * cover;
        } else if (mode == 1u) {
            kept = kept * (1.0 - cover);
        } else {
            kept = kept * cover;
        }
    }
    return clamp(kept, 0.0, 1.0);
}
