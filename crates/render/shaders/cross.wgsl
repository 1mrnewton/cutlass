
struct Cross {
    // progress, kind, angle, soft
    a: vec4<f32>,
    // count, x, y, edge
    b: vec4<f32>,
    // red, green, blue, close
    c: vec4<f32>,
    // width, height, seed, rough
    size: vec4<f32>,
};

@group(0) @binding(0) var outgoing_picture: texture_2d<f32>;
@group(0) @binding(1) var incoming_picture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> cx: Cross;
@group(0) @binding(3) var both_sampler: sampler;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn pcg(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand(a: u32, b: u32, seed: u32) -> f32 {
    return f32(pcg(a ^ pcg(b ^ pcg(seed)))) / 4294967295.0;
}

// How far out a point `q` (y up, shorter side 1) is for a shape of size 1.
fn heart_inside(q: vec2<f32>, k: f32) -> bool {
    let x = q.x / k * 1.2;
    let y = q.y / k * 1.2 + 0.15;
    let ring = x * x + y * y - 1.0;
    return ring * ring * ring - x * x * y * y * y <= 0.0;
}

fn reach(kind: u32, q: vec2<f32>) -> f32 {
    if (kind == 5u) {
        return abs(q.x) + abs(q.y);
    }
    if (kind == 12u) {
        let angle = atan2(q.y, q.x) - 1.5707964;
        let sector = 6.2831855 / 5.0;
        let wrapped = angle - sector * floor(angle / sector);
        let into = abs(wrapped / sector - 0.5) * 2.0;
        return length(q) / (0.45 + 0.55 * into);
    }
    if (kind == 13u) {
        return max(abs(q.y), abs(q.x) * 0.8660254 + abs(q.y) * 0.5);
    }
    if (kind == 14u) {
        var lo = 0.0;
        var hi = 8.0;
        for (var i = 0; i < 18; i = i + 1) {
            let mid = (lo + hi) * 0.5;
            if (heart_inside(q, mid)) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        return hi;
    }
    return length(q);
}

fn luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Cards that turn over one by one, the outgoing picture on their front
// and the incoming one on their back.
fn cards(position: vec2<f32>) -> vec4<f32> {
    let size = cx.size.xy;
    let short = min(size.x, size.y);
    let progress = cx.a.x;
    let columns = max(floor(cx.b.x + 0.5), 1.0);
    let rows = max(floor(columns * 0.6 * size.y / size.x + 0.5), 1.0);
    let cell = size / vec2<f32>(columns, rows);
    let index = clamp(floor(position / cell), vec2<f32>(0.0), vec2<f32>(columns, rows) - vec2<f32>(1.0));
    let middle = (index + vec2<f32>(0.5)) * cell;
    let local = position - middle;
    // Where along the wave this card sits, 0 first to 1 last.
    let turn = radians(cx.a.z);
    let along = vec2<f32>(cos(turn), -sin(turn));
    let spread = (abs(along.x) + abs(along.y)) * 0.5;
    let run = clamp(dot(middle / size - vec2<f32>(0.5), along) / spread * 0.5 + 0.5, 0.0, 1.0);
    let share = clamp(cx.a.w, 0.01, 1.0);
    let own = clamp((progress - run * (1.0 - share)) / share, 0.0, 1.0);
    let angle = own * own * (3.0 - 2.0 * own) * 3.14159265;
    let squeeze = abs(cos(angle));
    // The gap opens at the start and closes at the end.
    let opening = clamp(min(progress, 1.0 - progress) / 0.1, 0.0, 1.0);
    let half = cell * 0.5 - vec2<f32>(cx.b.w * short * opening * 0.5);
    if (abs(local.x) > half.x * squeeze || abs(local.y) > half.y) {
        return vec4<f32>(cx.c.rgb, 1.0);
    }
    let source = middle + vec2<f32>(local.x / max(squeeze, 0.0001), local.y);
    let texel = clamp(vec2<i32>(floor(source)), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    var face = textureLoad(outgoing_picture, texel, 0);
    if (angle > 1.5707963) {
        face = textureLoad(incoming_picture, texel, 0);
    }
    // A card turned away from the light is darker.
    return vec4<f32>(face.rgb * (1.0 - 0.35 * sin(angle)), face.a);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(position.xy);
    let a = textureLoad(outgoing_picture, texel, 0);
    let b = textureLoad(incoming_picture, texel, 0);
    let kind = u32(cx.a.y + 0.5);
    if (kind == 10u) {
        return b + a * (1.0 - b.a);
    }
    if (kind == 11u) {
        return a + b * (1.0 - a.a);
    }
    if (kind == 17u) {
        return cards(position.xy);
    }
    if (kind >= 22u) {
        return moving_cross(kind, position.xy, a, b);
    }
    let size = cx.size.xy;
    let short = min(size.x, size.y);
    let uv = position.xy / size;
    if (kind >= 18u) {
        // The drawn mattes: ink, a brush, a paper tear.
        let shape = size / short;
        let middle = (uv - vec2<f32>(0.5)) * shape;
        let one = 1.0 / short;
        let tilt = radians(cx.a.z);
        if (kind == 18u) {
            let landing = vec2<f32>(cx.b.y, cx.b.z) * shape;
            let far = length(abs(landing) + shape * 0.5);
            let ink = ink_matte(middle - landing, cx.a.x, cx.size.z, cx.size.w, far, one);
            return mix(a, b, ink);
        }
        if (kind == 21u) {
            let start = vec2<f32>(cx.b.y, cx.b.z) * shape;
            let reach = length(abs(start) + shape * 0.5);
            let fire = burn_matte(middle - start, cx.a.x, cx.size.z, cx.size.w, reach, one);
            return mix(burn_scorch(a, fire), b, fire.x);
        }
        if (kind == 19u) {
            let paint = brush_matte(middle, shape, cx.a.x, cx.size.z, cx.b.x, tilt, 0.6 * cx.size.w);
            return mix(a, b, paint);
        }
        let torn = tear_matte(middle, shape, cx.a.x, cx.size.z, cx.size.w, vec2<f32>(cos(tilt), -sin(tilt)), one);
        let under = mix(a, b, torn.x);
        // The paper's white core along the tear, while it is on its way.
        var core = torn.y;
        if (cx.a.x <= 0.0 || cx.a.x >= 1.0) {
            core = 0.0;
        }
        return mix(under, vec4<f32>(0.97, 0.96, 0.93, 1.0), core);
    }
    let turn = radians(cx.a.z);
    let along = vec2<f32>(cos(turn), -sin(turn));
    let spread = (abs(along.x) + abs(along.y)) * 0.5;
    let count = max(floor(cx.b.x + 0.5), 1.0);
    let progress = cx.a.x;
    let soft = cx.a.w;
    // The point shapes open from, and the frame's corners from it.
    let point = vec2<f32>(cx.b.y, cx.b.z);
    let p = (uv - vec2<f32>(0.5) - point) * size / short;
    let half = size / short * 0.5;
    var run = 0.0;
    switch kind {
        case 0u: { run = dot(uv - vec2<f32>(0.5), along) / spread * 0.5 + 0.5; }
        case 2u: { run = fract((dot(uv - vec2<f32>(0.5), along) / spread * 0.5 + 0.5) * count); }
        case 3u: { run = abs(dot(uv - vec2<f32>(0.5), along)) / spread; }
        case 4u: {
            let round_ = atan2(p.x, -p.y) / 6.2831853 - cx.a.z / 360.0;
            run = fract(round_ + 1.0);
        }
        case 6u: {
            let at = position.xy / (short / count);
            let cell = floor(at);
            let odd = f32((u32(cell.x) + u32(cell.y)) & 1u);
            run = odd * 0.5 + fract(at.x) * 0.5;
        }
        case 7u: {
            let grain = vec2<u32>(position.xy / 3.0);
            run = rand(grain.x, grain.y, 7u);
        }
        case 8u: { run = 0.5; }
        case 9u: {
            var rgb = vec3<f32>(0.0);
            if (a.a > 0.0) {
                rgb = a.rgb / a.a;
            }
            run = luma(rgb);
        }
        case 15u: {
            let cell = vec2<u32>(position.xy / (short / count));
            run = rand(cell.x, cell.y, 15u);
        }
        case 16u: {
            let across = vec2<f32>(-along.y, along.x);
            let stripe = u32(floor((dot(uv - vec2<f32>(0.5), across) / spread * 0.5 + 0.5) * count + 64.0));
            run = dot(uv - vec2<f32>(0.5), along) / spread * 0.5 + 0.5;
            if ((stripe & 1u) == 1u) {
                run = 1.0 - run;
            }
        }
        default: {
            // A shape out from the point, measured so it just covers the
            // frame's farthest corner at the end.
            let flip = vec2<f32>(1.0, -1.0);
            var far = max(
                max(reach(kind, (half - point * size / short) * flip), reach(kind, (vec2<f32>(-half.x, half.y) - point * size / short) * flip)),
                max(reach(kind, (-half - point * size / short) * flip), reach(kind, (vec2<f32>(half.x, -half.y) - point * size / short) * flip))
            );
            if (kind == 12u) {
                // A star's valleys reach no farther than 0.45 of its points,
                // so it grows until even they cover the farthest corner.
                let off = point * size / short;
                far = max(max(length(half - off), length(vec2<f32>(-half.x, half.y) - off)),
                          max(length(-half - off), length(vec2<f32>(half.x, -half.y) - off))) / 0.45;
            }
            run = reach(kind, p * flip) / max(far, 0.0001);
        }
    }
    if (cx.c.w > 0.5) {
        run = 1.0 - run;
    }
    var shown = progress;
    if (kind != 8u) {
        shown = 1.0 - smoothstep(progress * (1.0 + soft) - soft, progress * (1.0 + soft), run);
    }
    var out = mix(a, b, shown);
    let edge = cx.b.w;
    if (edge > 0.0 && kind != 8u && progress > 0.0 && progress < 1.0) {
        let line = progress * (1.0 + soft) - soft * 0.5;
        let band = 1.0 - clamp(abs(run - line) / edge, 0.0, 1.0);
        let alpha = max(out.a, band);
        out = vec4<f32>(mix(out.rgb, cx.c.rgb * alpha, band), alpha);
    }
    return out;
}
