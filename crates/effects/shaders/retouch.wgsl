// Retouch's sums, as `retouch.rs` works them on the CPU. The renderer
// declares `retouch`, a `Retouch`, and the textures its passes read.

struct Retouch {
    // [0] Clear, Smooth, Whitening, Clear blemishes; [1] Dewrinkle, Even,
    // Smile lines, Dark circles; [2] width, height, face count; then four
    // a face: its box, its eyes, its nose and left mouth corner, its
    // right mouth corner and weight, all in shares of the picture.
    v: array<vec4<f32>, 35>,
};

struct RetouchFace {
    middle: vec2<f32>,
    half: vec2<f32>,
    along: vec2<f32>,
    down: vec2<f32>,
    eye0: vec2<f32>,
    eye1: vec2<f32>,
    nose: vec2<f32>,
    mouth0: vec2<f32>,
    mouth1: vec2<f32>,
    gap: f32,
    radii: vec3<i32>,
    weight: f32,
};

fn retouch_smooth01(t: f32) -> f32 {
    let c = clamp(t, 0.0, 1.0);
    return c * c * (3.0 - 2.0 * c);
}

fn retouch_luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

fn retouch_straight(c: vec4<f32>) -> vec4<f32> {
    if (c.a <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(min(c.rgb / c.a, vec3<f32>(1.0)), c.a);
}

fn retouch_inside(v: f32, low: f32, high: f32) -> f32 {
    return clamp(min((v - (low - 10.0)) / 10.0, ((high + 10.0) - v) / 10.0), 0.0, 1.0);
}

fn retouch_skin(c: vec3<f32>) -> f32 {
    let cb = (0.5 - 0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b) * 255.0;
    let cr = (0.5 + 0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b) * 255.0;
    return retouch_inside(cb, 77.0, 120.0) * retouch_inside(cr, 137.0, 173.0)
        * clamp((retouch_luma(c) - 0.04) / 0.06, 0.0, 1.0);
}

// What the box passes average for one straight pixel, in two fours.
fn retouch_taps(c: vec4<f32>) -> array<vec4<f32>, 2> {
    if (c.a <= 0.0) {
        return array<vec4<f32>, 2>(vec4<f32>(0.0), vec4<f32>(0.0));
    }
    let y = retouch_luma(c.rgb);
    let k = retouch_skin(c.rgb);
    return array<vec4<f32>, 2>(
        vec4<f32>(y, y * y, y, k),
        vec4<f32>(k * y, k, k * (c.r - y), k * (c.b - y)),
    );
}

fn retouch_size() -> vec2<f32> {
    return retouch.v[2].xy;
}

fn retouch_count() -> i32 {
    return i32(retouch.v[2].z + 0.5);
}

fn retouch_radius(share: f32, width: f32, low: f32, high: f32) -> i32 {
    return i32(clamp(floor(share * width + 0.5), low, high));
}

fn retouch_face(k: i32) -> RetouchFace {
    let size = retouch_size();
    let b = retouch.v[3 + 4 * k];
    let eyes = retouch.v[4 + 4 * k];
    let nm = retouch.v[5 + 4 * k];
    let mw = retouch.v[6 + 4 * k];
    let x0 = b.x * size.x;
    let y0 = b.y * size.y;
    let x1 = b.z * size.x;
    let y1 = b.w * size.y;
    let bw = x1 - x0;
    let bh = y1 - y0;
    var f: RetouchFace;
    f.eye0 = eyes.xy * size;
    f.eye1 = eyes.zw * size;
    f.nose = nm.xy * size;
    f.mouth0 = nm.zw * size;
    f.mouth1 = mw.xy * size;
    let d = f.eye1 - f.eye0;
    let gap = sqrt(d.x * d.x + d.y * d.y);
    if (gap > 0.15 * bw) {
        f.along = d / gap;
        f.gap = gap;
    } else {
        f.along = vec2<f32>(1.0, 0.0);
        f.gap = 0.4 * bw;
    }
    f.down = vec2<f32>(-f.along.y, f.along.x);
    f.middle = vec2<f32>(
        (x0 + x1) / 2.0 - 0.05 * bh * f.down.x,
        (y0 + y1) / 2.0 - 0.05 * bh * f.down.y,
    );
    f.half = vec2<f32>(0.56 * bw, 0.66 * bh);
    f.radii = vec3<i32>(
        retouch_radius(0.03, bw, 1.0, 32.0),
        retouch_radius(0.012, bw, 1.0, 12.0),
        retouch_radius(0.08, bw, 2.0, 64.0),
    );
    f.weight = clamp(mw.z, 0.0, 1.0);
    return f;
}

fn retouch_reach(f: RetouchFace, p: vec2<f32>) -> f32 {
    let d = p - f.middle;
    let u = (d.x * f.along.x + d.y * f.along.y) / f.half.x;
    let v = (d.x * f.down.x + d.y * f.down.y) / f.half.y;
    return sqrt(u * u + v * v);
}

fn retouch_near(f: RetouchFace, p: vec2<f32>, grow: f32) -> bool {
    let margin = grow * (f32(f.radii.z) + 1.0);
    let d = p - f.middle;
    let u = abs(d.x * f.along.x + d.y * f.along.y);
    let v = abs(d.x * f.down.x + d.y * f.down.y);
    let a = f.half.x + margin;
    let b = f.half.y + margin;
    let ua = u / a;
    let vb = v / b;
    return ua * ua + vb * vb < 1.0;
}

// The face whose work reaches `p`, or -1; see `owner` in retouch.rs.
fn retouch_owner(p: vec2<f32>, grow: f32) -> i32 {
    var best = -1;
    var nearest = 0.0;
    let count = min(retouch_count(), 8);
    for (var k = 0; k < count; k = k + 1) {
        let f = retouch_face(k);
        var inside = false;
        if (grow > 0.0) {
            inside = retouch_near(f, p, grow);
        } else {
            inside = retouch_reach(f, p) < 1.0;
        }
        if (!inside) {
            continue;
        }
        let reach = retouch_reach(f, p);
        if (best < 0 || reach < nearest) {
            best = k;
            nearest = reach;
        }
    }
    return best;
}

fn retouch_under_eyes(f: RetouchFace, p: vec2<f32>) -> f32 {
    let g = f.gap;
    var most = 0.0;
    for (var e = 0; e < 2; e = e + 1) {
        var eye = f.eye0;
        if (e == 1) {
            eye = f.eye1;
        }
        let middle = eye + 0.32 * g * f.down;
        let d = p - middle;
        let u = (d.x * f.along.x + d.y * f.along.y) / (0.36 * g);
        let v = (d.x * f.down.x + d.y * f.down.y) / (0.16 * g);
        most = max(most, retouch_smooth01((1.0 - sqrt(u * u + v * v)) / 0.5));
    }
    return most;
}

fn retouch_on_smile_lines(f: RetouchFace, p: vec2<f32>) -> f32 {
    let g = f.gap;
    var most = 0.0;
    for (var s = 0; s < 2; s = s + 1) {
        var side = -1.0;
        var mouth = f.mouth0;
        if (s == 1) {
            side = 1.0;
            mouth = f.mouth1;
        }
        let a = f.nose + side * 0.33 * g * f.along;
        let b = mouth + side * 0.12 * g * f.along + 0.06 * g * f.down;
        let ab = b - a;
        let span = ab.x * ab.x + ab.y * ab.y;
        var t = 0.0;
        if (span > 0.0) {
            t = clamp(((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / span, 0.0, 1.0);
        }
        let c = a + ab * t - p;
        let apart = sqrt(c.x * c.x + c.y * c.y) / (0.09 * g);
        most = max(most, retouch_smooth01((1.0 - apart) / 0.6));
    }
    return most;
}

// The straight colour `rgb` at `p` touched up for face `f`, from the box
// means `m0` and `m1` there; see `touched` in retouch.rs.
fn retouch_touched(f: RetouchFace, p: vec2<f32>, rgb: vec3<f32>, m0: vec4<f32>, m1: vec4<f32>) -> vec3<f32> {
    let ms = m0.x;
    let mss = m0.y;
    let mb = m0.z;
    let mk = m0.w;
    let region = retouch_smooth01((1.0 - retouch_reach(f, p)) / 0.25) * f.weight;
    let mask = region * retouch_smooth01((mk - 0.3) / 0.4) * clamp((ms - 0.06) / 0.08, 0.0, 1.0);
    if (mask <= 0.0) {
        return rgb;
    }
    var y = retouch_luma(rgb);
    var red = rgb.r - y;
    var blue = rgb.b - y;
    var wide = ms;
    var wide_red = red;
    var wide_blue = blue;
    if (m1.y > 0.02) {
        wide = m1.x / m1.y;
        wide_red = m1.z / m1.y;
        wide_blue = m1.w / m1.y;
    }
    let variance = max(mss - ms * ms, 0.0);
    let clear = retouch.v[0].x * mask;
    let smoothing = retouch.v[0].y * mask;
    let whiten = retouch.v[0].z * mask;
    let blemishes = retouch.v[0].w * mask;
    let dewrinkle = retouch.v[1].x * mask;
    let even = retouch.v[1].y * mask;
    let smile = retouch.v[1].z * mask;
    let circles_on = retouch.v[1].w * mask;
    let a = variance / (variance + 0.001225);
    let q = ms + a * (y - ms);
    y = y + 0.85 * smoothing * (q - y);
    let spot = clamp((ms - mb - 0.01) / 0.03, 0.0, 1.0) * blemishes;
    y = y + spot * max(ms - y, 0.0);
    red = red + 0.8 * spot * (wide_red - red);
    blue = blue + 0.8 * spot * (wide_blue - blue);
    let edge = variance / (variance + 0.0036);
    y = y + 0.9 * dewrinkle * (1.0 - edge) * max(ms - y, 0.0);
    y = y + 0.6 * even * (wide - ms);
    let circles = circles_on * retouch_under_eyes(f, p);
    y = y + circles * max(wide - y, 0.0);
    red = red + 0.6 * circles * (wide_red - red);
    blue = blue + 0.6 * circles * (wide_blue - blue);
    let lines = smile * retouch_on_smile_lines(f, p);
    y = y + 0.85 * lines * max(wide - y, 0.0);
    let clearing = 0.75 * clear;
    red = red + clearing * (wide_red - red);
    blue = blue + clearing * (wide_blue - blue);
    y = y + 0.6 * whiten * y * (1.0 - y);
    red = red * (1.0 - 0.3 * whiten);
    blue = blue * (1.0 - 0.3 * whiten);
    let r = y + red;
    let b = y + blue;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}
