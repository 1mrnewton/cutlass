
// The crosses that move, light or cover both pictures as they swap: a
// corner turning, a whip, a window flash, a wall of smoke and a burnt cut.
// The kinds after a plain swap, from 22.

// The frame in shorter sides.
fn frame_shape() -> vec2<f32> {
    return cx.size.xy / min(cx.size.x, cx.size.y);
}

// The way `angle` points, y down.
fn heading() -> vec2<f32> {
    let turned = radians(cx.a.z);
    return vec2<f32>(cos(turned), -sin(turned));
}

fn unmixed(c: vec4<f32>) -> vec3<f32> {
    if (c.a <= 0.0) {
        return vec3<f32>(0.0);
    }
    return c.rgb / c.a;
}

fn smooth_step01(t: f32) -> f32 {
    let x = clamp(t, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

// One ray at the corner of two walls: the outgoing picture on one, the
// incoming one on the other, a quarter turn apart. `v` is the ray's place
// on the screen, -1 to 1 both ways, x along the turn. `eye` is how far the
// camera stands from the corner's middle, in half pictures.
//
// Turned part way, the walls no longer reach the frame's edges, so the
// camera moves in just far enough that they do: `near` is the largest part
// of the frame they still cover, measured on the frame's diagonals.
fn corner_ray(v: vec2<f32>, theta: f32, eye: f32) -> vec4<f32> {
    let s = sin(theta);
    let c = cos(theta);
    let lens = eye - 1.0;
    // Where the seam and the walls' far ends stand on the screen.
    let seam = vec2<f32>(s - c, 1.0) * lens / (eye - s - c);
    var low = vec2<f32>(-seam.x, seam.y);
    if (s * eye > 1.0) {
        low = vec2<f32>(s + c, 1.0) * lens / (eye - s + c);
    }
    var high = seam;
    if (c * eye > 1.0) {
        high = vec2<f32>(s + c, 1.0) * lens / (eye - c + s);
    }
    let near = min(1.0, min(corner_cover(low, vec2<f32>(-seam.x, seam.y)), corner_cover(high, seam)));
    let at = v * near;
    let ray = vec3<f32>(at, -lens);
    var facing = vec2<f32>(s, c);
    let first = at.x >= seam.x;
    if (!first) {
        facing = vec2<f32>(-c, s);
    }
    let far = (1.0 - eye * facing.y) / dot(ray.xz, facing);
    let hit = vec3<f32>(0.0, 0.0, eye) + ray * far;
    let place = vec2<f32>(dot(hit.xz, vec2<f32>(facing.y, -facing.x)), hit.y) * 0.5 + vec2<f32>(0.5);
    // A wall turned away from the camera is darker.
    let light = 0.42 + 0.58 * facing.y;
    return vec4<f32>(clamp(place, vec2<f32>(0.0), vec2<f32>(1.0)), light, select(0.0, 1.0, first));
}

// How far along the frame's diagonal a wall reaches, from its far end
// `end` to the seam: both measured outwards, x along the turn.
fn corner_cover(end: vec2<f32>, seam: vec2<f32>) -> f32 {
    if (end.y >= end.x) {
        return end.x;
    }
    let slope = (seam.y - end.y) / max(end.x - seam.x, 0.0001);
    return (end.y + slope * end.x) / (1.0 + slope);
}

fn corner_cross(position: vec2<f32>) -> vec4<f32> {
    // The turn runs along one side of the frame, whichever `angle` is
    // nearer to.
    let way = heading();
    var axis = vec2<f32>(sign(way.x), 0.0);
    if (abs(way.y) > abs(way.x)) {
        axis = vec2<f32>(0.0, sign(way.y));
    }
    let eye = mix(8.0, 2.4, clamp(cx.a.w, 0.0, 1.0));
    let shutter = 0.03 * cx.size.w;
    let grain = hash12(position);
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 12; k = k + 1) {
        let fk = f32(k);
        // Spread over the pixel, for smooth edges, and over the time the
        // shutter is open, for the blur.
        let nudge = fract(vec2<f32>(0.7548777, 0.5698403) * (fk + 1.0)) - vec2<f32>(0.5);
        let when = cx.a.x + shutter * ((fk + grain) / 12.0 - 0.5);
        let v = ((position + nudge) / cx.size.xy) * 2.0 - vec2<f32>(1.0);
        let turned = vec2<f32>(dot(v, axis), dot(v, axis.yx));
        let hit = corner_ray(turned, smooth_step01(when) * 1.5707963, eye);
        let on = hit.xy - vec2<f32>(0.5);
        let uv = axis * on.x + axis.yx * on.y + vec2<f32>(0.5);
        var c = vec4<f32>(0.0);
        if (hit.w > 0.5) {
            c = textureSampleLevel(outgoing_picture, both_sampler, uv, 0.0);
        } else {
            c = textureSampleLevel(incoming_picture, both_sampler, uv, 0.0);
        }
        sum = sum + vec4<f32>(c.rgb * hit.z, c.a);
    }
    return sum / 12.0;
}

// The camera whipped along `angle`: a long smear that keeps fine streaks,
// because each thin row slides by its own amount and is a little lighter
// or darker. The pictures swap where it is fastest.
fn whip_cross(position: vec2<f32>) -> vec4<f32> {
    let shape = frame_shape();
    let progress = cx.a.x;
    let along = heading();
    let across = vec2<f32>(-along.y, along.x);
    let p = (position / cx.size.xy - vec2<f32>(0.5)) * shape;
    let fast = smooth_step01(1.0 - abs(progress - 0.5) * 2.0);
    let reach = cx.a.w * fast;
    let u = dot(p, along);
    let v = dot(p, across) + cx.b.w * fast * sin(u * 1.7 + 0.6);
    let row = fbm(vec2<f32>(u * 0.85 + progress * 4.0 + cx.size.z * 7.3, v * 150.0), 3) - 0.5;
    let streak = row * cx.size.w * fast;
    // The outgoing picture leaves along the way, the incoming one arrives.
    let second = progress >= 0.5;
    var gone = 0.35 * reach;
    if (second) {
        gone = -gone;
    }
    var light = vec3<f32>(0.0);
    var weight = 0.0;
    let steps = 40;
    for (var k = 0; k < steps; k = k + 1) {
        let slid = u - gone + streak * 1.1 * cx.a.w + reach * ((f32(k) + 0.5) / f32(steps) - 0.5);
        let q = along * slid + across * (v + streak * 0.05);
        let uv = q / shape + vec2<f32>(0.5);
        var c = vec4<f32>(0.0);
        if (second) {
            c = textureSampleLevel(incoming_picture, both_sampler, uv, 0.0);
        } else {
            c = textureSampleLevel(outgoing_picture, both_sampler, uv, 0.0);
        }
        // Squares, so bright spots draw bright lines as light does.
        let rgb = unmixed(c);
        light = light + rgb * rgb * c.a;
        weight = weight + c.a;
    }
    let alpha = weight / f32(steps);
    var rgb = sqrt(light / max(weight, 0.0001)) * (1.0 + streak * 0.9);
    rgb = rgb * mix(vec3<f32>(1.0), cx.c.rgb, fast);
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
}

// How much of the window `count` names covers `p`, measured from the
// frame's middle in shorter sides: 1 a box, 2 a band across the frame, 3
// an X from corner to corner, 4 half of the frame. `size` is its share of
// the frame.
fn window_matte(p: vec2<f32>, shape: vec2<f32>, size: f32) -> f32 {
    let half = shape * 0.5;
    let along = heading();
    let way = dot(p, along);
    let off = dot(p, vec2<f32>(-along.y, along.x));
    let wide = dot(half, abs(along));
    let tall = dot(half, abs(along.yx));
    let kind = u32(cx.b.x + 0.5);
    var d = max(abs(way) - wide * size, abs(off) - tall * size);
    if (kind == 2u) {
        d = abs(off) - tall * size;
    }
    if (kind == 3u) {
        // As a share of the frame, so the X looks as heavy in any shape.
        let bar = 0.31 * size * shape.x * shape.y;
        d = (abs(abs(p.x) * shape.y - abs(p.y) * shape.x) - bar) / length(shape);
    }
    if (kind >= 4u) {
        d = way - wide * (size * 2.0 - 1.0);
    }
    let one = 0.5 / min(cx.size.x, cx.size.y);
    return 1.0 - smoothstep(-one, one, d);
}

// A window onto the next shot that shows its ghost, flashes, then shows it
// clear, before the whole frame flashes and cuts. Hard steps, no easing.
// The flash keeps to where either picture is.
fn window_cross(position: vec2<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let shape = frame_shape();
    let progress = cx.a.x;
    let flash = vec4<f32>(cx.c.rgb, 1.0) * max(a.a, b.a);
    if (progress > 0.8) {
        return flash;
    }
    var inside = b;
    if (progress < 0.44) {
        inside = flash;
    }
    if (progress < 0.2) {
        inside = mix(b, flash, clamp(0.45 * cx.size.w, 0.0, 1.0));
    }
    let p = (position / cx.size.xy - vec2<f32>(0.5)) * shape;
    return mix(a, inside, window_matte(p, shape, clamp(cx.a.w, 0.0, 1.0)));
}

// A wall of smoke that rolls across the frame along `angle`, its middle
// ahead of its sides. The next picture follows under its thickest part.
fn smoke_cross(position: vec2<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let shape = frame_shape();
    let progress = cx.a.x;
    let sd = cx.size.z * 5.7;
    let along = heading();
    let across = vec2<f32>(-along.y, along.x);
    let p = (position / cx.size.xy - vec2<f32>(0.5)) * shape;
    let q = vec2<f32>(dot(p, across), dot(p, along));
    let half = vec2<f32>(dot(shape, abs(across)), dot(shape, abs(along))) * 0.5;
    // Slow clouds bend the wall and the wisps in it.
    let bend = vec2<f32>(
        fbm(q * 2.7 + sd + progress, 4),
        fbm(q * 2.7 + sd + 9.0 - progress, 4),
    ) - 0.5;
    let thick = 0.6 * clamp(cx.a.w, 0.05, 1.0);
    let margin = thick * 1.7 + 0.12;
    let lag = 0.4;
    let line = mix(-half.y - margin, half.y + lag + margin, progress);
    let side = q.x / half.x;
    // Below 0 the wall has passed.
    let front = q.y - line + lag * side * side + 0.55 * bend.y + 0.07 * sin(q.x * 6.0 + progress * 5.0 + sd);
    // Wisps wound round a point the wall has left behind.
    let post = q + bend * 0.45 - vec2<f32>(0.0, line - 0.75);
    let wound = atan2(post.x, post.y) * 2.6 + bend.x * 2.2;
    let out = length(post) * 8.0 - progress * 3.0;
    let wisp = fbm(vec2<f32>(wound + sd, out), 5);
    // The same smoke a little nearer the light, above and to the left.
    let lit = fbm(vec2<f32>(wound + sd + 0.12, out + 0.35), 3);
    // It trails off behind more slowly than it arrives.
    var deep = thick;
    if (front < 0.0) {
        deep = thick * 1.35;
    }
    let body = exp(-front * front / (deep * deep));
    let wisps = body * smoothstep(0.24, 0.7, wisp + 0.16 * body) * 1.2;
    // Thick enough along the line itself to hide the swap.
    let core = exp(-front * front / (thick * thick * 0.16));
    let dense = clamp(max(wisps, core * (0.88 + 0.3 * wisp)), 0.0, 1.0);
    let under = mix(b, a, smoothstep(-0.05, 0.05, front + (wisp - 0.5) * 0.12));
    let shade = clamp(0.8 + 0.17 * smoothstep(0.3, 0.8, wisp) + 0.55 * (wisp - lit), 0.7, 0.98);
    let smoke = vec4<f32>(cx.c.rgb * shade, 1.0) * max(a.a, b.a);
    return mix(under, smoke, dense);
}

// A burnt film cut: the outgoing picture flares for a moment, then the
// incoming one shows far too bright with the outgoing one ghosted in it,
// and settles. The gain works on light, so black stays black and it does
// not turn to fog. `soft` is the heat, `rough` the ghost and the colour
// the warmth.
fn burnt_cross(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let progress = cx.a.x;
    let caught = smooth_step01(progress / 0.18);
    let left = pow(1.0 - clamp((progress - 0.12) / 0.88, 0.0, 1.0), 2.2) * caught;
    let ghost = 0.5 * cx.size.w * left;
    let old = pow(unmixed(a), vec3<f32>(2.2)) * a.a * max(1.0 - caught, ghost);
    let next = pow(unmixed(b), vec3<f32>(2.2)) * b.a * caught;
    let alpha = clamp(max(mix(a.a, b.a, caught), a.a * ghost), 0.0, 1.0);
    let light = (old + next) / max(alpha, 0.0001);
    let gained = light * (1.0 + 14.0 * cx.a.w * left) * mix(vec3<f32>(1.0), cx.c.rgb, left);
    // A soft shoulder: only as the heat rises, so it ends on the picture.
    let rolled = gained * (1.0 + gained * 0.15 * left) / (1.0 + gained * 0.8 * left);
    let rgb = pow(clamp(rolled, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(rgb * alpha, alpha);
}

fn moving_cross(kind: u32, position: vec2<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    // Each starts on the outgoing picture and ends on the incoming one,
    // untouched.
    if (cx.a.x <= 0.0) {
        return a;
    }
    if (cx.a.x >= 1.0) {
        return b;
    }
    switch kind {
        case 22u: { return corner_cross(position); }
        case 23u: { return whip_cross(position); }
        case 24u: { return window_cross(position, a, b); }
        case 25u: { return smoke_cross(position, a, b); }
        default: { return burnt_cross(a, b); }
    }
}
