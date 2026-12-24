
struct CanvasMask {
    frame0: vec4<f32>,
    frame1: vec4<f32>,
    shape0: vec4<f32>,
    // rotation, feather, round, the clip's aspect the shape is worked out
    // on (0 for a mask measured as if every clip were square)
    shape1: vec4<f32>,
    // The frame's divisor row: (0, 0, 1) for a flat layer.
    frame2: vec4<f32>,
}

// The layer point at canvas pixel `pixel` through a frame, in xy, and 1 in
// z when it is in front of the camera; 0 in z behind it.
fn mask_frame_point(frame0: vec4<f32>, frame1: vec4<f32>, frame2: vec4<f32>, pixel: vec2<f32>) -> vec3<f32> {
    let p = vec3<f32>(pixel, 1.0);
    let w = dot(frame2.xyz, p);
    if (!(w > 0.0)) {
        return vec3<f32>(0.0);
    }
    let u = dot(frame0.xyz, p);
    let v = dot(vec3<f32>(frame0.w, frame1.x, frame1.y), p);
    return vec3<f32>(u / w, v / w, 1.0);
}

fn mask_smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = clamp((value - low) / (high - low), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn mask_edge(value: f32, soft: f32) -> f32 {
    return mask_smooth(1.0 + soft, 1.0 - soft, value);
}

// Half a clip's width and height, its shorter half 1, from its aspect.
fn mask_halves(aspect: f32) -> vec2<f32> {
    if (!(aspect > 0.0)) {
        return vec2<f32>(1.0);
    }
    return vec2<f32>(max(aspect, 1.0), max(1.0 / aspect, 1.0));
}

fn mask_coverage(m: CanvasMask, pixel: vec2<f32>) -> f32 {
    let point = mask_frame_point(m.frame0, m.frame1, m.frame2, pixel);
    // Behind the camera the layer is not drawn: keep nothing.
    if (point.z < 0.5) {
        return 0.0;
    }
    let u = point.x;
    let v = point.y;
    let turn = radians(m.shape1.x);
    let s = sin(turn);
    let c = cos(turn);
    let halves = mask_halves(m.shape1.w);
    let du = (u - m.shape0.x) * halves.x;
    let dv = (v - m.shape0.y) * halves.y;
    let a = c * du + s * dv;
    let b = -s * du + c * dv;
    let soft = max(m.shape1.y, 0.0) * 0.5 + 1e-4;
    let hw = max(m.shape0.z, 1e-4) * halves.x;
    let hh = max(m.shape0.w, 1e-4) * halves.y;
    var keep = 0.0;
    switch u32(m.frame1.z + 0.5) {
        case 0u: { keep = mask_smooth(soft, -soft, b); }
        case 1u: { keep = mask_smooth(hh + soft, hh - soft, abs(b)); }
        case 2u: {
            let r = sqrt((a / hw) * (a / hw) + (b / hh) * (b / hh));
            // As soft along each spoke as the feather says in the clip, not
            // as the oval is long.
            var spoke = 1.0 / min(hw, hh);
            if (m.shape1.w > 0.0) {
                let slope = length(vec2<f32>(a / (hw * hw), b / (hh * hh)));
                spoke = max(slope / max(r, 1e-6), 1.0 / max(hw, hh));
            }
            keep = mask_edge(r, soft * spoke);
        }
        case 3u: {
            let corner = clamp(m.shape1.z, 0.0, 1.0) * min(hw, hh);
            let qx = abs(a) - (hw - corner);
            let qy = abs(b) - (hh - corner);
            let outside = length(vec2<f32>(max(qx, 0.0), max(qy, 0.0)));
            let distance = outside + min(max(qx, qy), 0.0) - corner;
            keep = mask_smooth(soft, -soft, distance);
        }
        case 4u: {
            let x = a / hw * 1.2;
            let y = b / hh * 1.2 + 0.15;
            let ring = x * x + y * y - 1.0;
            let value = ring * ring * ring - x * x * y * y * y;
            keep = mask_smooth(soft * 2.0, -soft * 2.0, value);
        }
        default: {
            let x = a / hw;
            let y = b / hh;
            let radius = sqrt(x * x + y * y);
            let angle = atan2(y, x) - 1.5707964;
            let sector = 6.2831855 / 5.0;
            let wrapped = angle - sector * floor(angle / sector);
            let into = abs(wrapped / sector - 0.5) * 2.0;
            let reach = 0.45 + 0.55 * into;
            keep = mask_edge(radius / reach, soft / min(hw, hh));
        }
    }
    if m.frame1.w > 0.5 {
        keep = 1.0 - keep;
    }
    return clamp(keep, 0.0, 1.0);
}
