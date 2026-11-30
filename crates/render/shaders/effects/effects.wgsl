
struct Effect {
    // The kernel: a block's code, or one of a block's own draws past
    // them; then a small number it reads, such as a blur's direction (0
    // across, 1 down).
    code: vec2<u32>,
    // The size of the picture this draw writes, in pixels.
    size: vec2<f32>,
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<uniform> fx: Effect;
// A second picture a draw may read: a working picture of its block's, or
// the picture again when the draw reads one only.
@group(0) @binding(3) var other: texture_2d<f32>;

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

// The picture so far at `uv`, already in the values the block works on.
fn fetch(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(source, linear_sampler, uv, 0.0);
}

fn pcg(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// A number in [0, 1] from three whole numbers.
fn rand(a: u32, b: u32, seed: u32) -> f32 {
    return f32(pcg(a ^ pcg(b ^ pcg(seed)))) / 4294967295.0;
}

fn straight(c: vec4<f32>) -> vec3<f32> {
    if (c.a <= 0.0) {
        return vec3<f32>(0.0);
    }
    return c.rgb / c.a;
}

fn premultiplied(rgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
}

fn transform(uv: vec2<f32>) -> vec4<f32> {
    let scale = fx.a.x;
    let turn = radians(fx.a.w);
    let d = (uv - vec2<f32>(0.5) - fx.a.yz) * fx.size;
    let c = cos(turn);
    let s = sin(turn);
    let back = vec2<f32>(c * d.x + s * d.y, -s * d.x + c * d.y) / scale;
    return fetch(back / fx.size + vec2<f32>(0.5));
}

fn rgb_split(uv: vec2<f32>) -> vec4<f32> {
    let shift = fx.a.xy;
    let red = fetch(uv + shift);
    let middle = fetch(uv);
    let blue = fetch(uv - shift);
    return vec4<f32>(red.r, middle.g, blue.b, max(middle.a, max(red.a, blue.a)));
}

fn slices(uv: vec2<f32>) -> vec4<f32> {
    let count = max(floor(fx.a.x), 1.0);
    let band = u32(floor(uv.y * count));
    let seed = u32(fx.a.z);
    if (rand(band, 1u, seed) < 0.5) {
        return fetch(uv);
    }
    let shift = (rand(band, 2u, seed) * 2.0 - 1.0) * fx.a.y;
    return fetch(uv + vec2<f32>(shift, 0.0));
}

// A Gaussian along one direction (`fx.code.y` 0 across, 1 down) of
// `fx.a.x` texels of the picture read, which is the size of the one
// written. Two texels a fetch: a pair of weights is one bilinear sample
// placed between them by their ratio.
fn gauss(uv: vec2<f32>) -> vec4<f32> {
    let sigma = fx.a.x;
    if (sigma < 0.2) {
        return fetch(uv);
    }
    var direction = vec2<f32>(1.0 / fx.size.x, 0.0);
    if (fx.code.y == 1u) {
        direction = vec2<f32>(0.0, 1.0 / fx.size.y);
    }
    let reach = min(i32(ceil(sigma * 3.0)), 24);
    let spread = 2.0 * sigma * sigma;
    var sum = fetch(uv);
    var total = 1.0;
    for (var k = 1; k <= reach; k = k + 2) {
        let near = f32(k);
        let wa = exp(-near * near / spread);
        let wb = select(0.0, exp(-(near + 1.0) * (near + 1.0) / spread), k + 1 <= reach);
        let pair = wa + wb;
        let offset = direction * (near + wb / pair);
        sum = sum + (fetch(uv + offset) + fetch(uv - offset)) * pair;
        total = total + 2.0 * pair;
    }
    return sum / total;
}

// Half the size through a 1 3 3 1 filter each way: four bilinear samples
// three quarters of a texel either side of the texel's middle. Unlike the
// plain mean of the two by two under it, the filter keeps a thin line
// where it was, so a blur drawn small does not move it.
fn halve(uv: vec2<f32>) -> vec4<f32> {
    let d = 0.75 / vec2<f32>(textureDimensions(source));
    return (fetch(uv + vec2<f32>(-d.x, -d.y)) + fetch(uv + vec2<f32>(d.x, -d.y))
        + fetch(uv + vec2<f32>(-d.x, d.y)) + fetch(uv + vec2<f32>(d.x, d.y))) * 0.25;
}

// `picture`, smaller than the one drawn, at `uv` through a cubic B-spline:
// four bilinear samples, so no seam of its texels shows when it is
// brought up to size.
fn bspline(picture: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(picture));
    let p = uv * dims - vec2<f32>(0.5);
    let i = floor(p);
    let f = p - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (vec2<f32>(1.0) - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (vec2<f32>(4.0) - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (vec2<f32>(1.0) + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let low = (i - vec2<f32>(1.0) + w1 / g0 + vec2<f32>(0.5)) / dims;
    let high = (i + vec2<f32>(1.0) + w3 / g1 + vec2<f32>(0.5)) / dims;
    return (textureSampleLevel(picture, linear_sampler, vec2<f32>(low.x, low.y), 0.0) * g0.x
        + textureSampleLevel(picture, linear_sampler, vec2<f32>(high.x, low.y), 0.0) * g1.x) * g0.y
        + (textureSampleLevel(picture, linear_sampler, vec2<f32>(low.x, high.y), 0.0) * g0.x
        + textureSampleLevel(picture, linear_sampler, vec2<f32>(high.x, high.y), 0.0) * g1.x) * g1.y;
}

// The picture read, smaller than the one drawn, brought up to its size.
fn smooth_up(uv: vec2<f32>) -> vec4<f32> {
    return bspline(source, uv);
}

// How much of a colour in light spreads as glow: the part of its
// brightest channel above `threshold`, eased in over `knee` either side
// of it, the colour's hue kept.
fn bright_part(c: vec4<f32>, threshold: f32, knee: f32) -> vec4<f32> {
    let top = max(c.r, max(c.g, c.b));
    let soft = clamp(top - threshold + knee, 0.0, 2.0 * knee);
    let eased = soft * soft / (4.0 * knee + 0.00001);
    let over = max(eased, top - threshold);
    return vec4<f32>(c.rgb * (over / max(top, 0.00001)), 0.0);
}

// The glow's first picture: the picture's bright part, `fx.code.y` times
// smaller, each of four samples thresholded before they are averaged so a
// lone bright pixel does not flicker as it moves.
fn glow_bright(uv: vec2<f32>) -> vec4<f32> {
    let step = 0.25 * f32(fx.code.y) / vec2<f32>(textureDimensions(source));
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let corner = vec2<f32>(f32(k & 1u), f32(k >> 1u)) * 2.0 - vec2<f32>(1.0);
        sum = sum + bright_part(fetch(uv + corner * step), fx.a.x, fx.a.y);
    }
    return sum * 0.25;
}

// One level of the glow on its way back up: the coarser levels, brought
// up and weighed by `fx.a.y`, and this level's own, weighed by `fx.a.x`.
fn glow_up(uv: vec2<f32>) -> vec4<f32> {
    return bspline(source, uv) * fx.a.y + textureSampleLevel(other, linear_sampler, uv, 0.0) * fx.a.x;
}

// The glow laid over the picture: its levels, brought up to size, scaled
// by `fx.a.x` and tinted by `fx.a.yzw`. Light is added, past the
// picture's edge too; nothing is clipped until the picture leaves the
// chain.
fn glow_add(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let glow = bspline(other, uv).rgb * fx.a.x * fx.a.yzw;
    return vec4<f32>(c.rgb + glow, c.a);
}

// A kept picture, `other`, over the picture so far, both in light; code.y
// 1 says the kept picture holds encoded values. a.x is the mode: 0 adds,
// 1 screens, 2 multiplies, 3 keeps the lighter, 4 is the kept picture
// itself. a.y mixes from the picture so far to the mode's result.
fn blend(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    var o = textureSampleLevel(other, linear_sampler, uv, 0.0);
    if (fx.code.y == 1u) {
        o = light_of(o);
    }
    var r = o;
    switch (u32(round(fx.a.x))) {
        case 0u: { r = vec4<f32>(c.rgb + o.rgb, c.a); }
        case 1u: {
            // Screen, which past white is an add.
            let lit = clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            r = vec4<f32>(c.rgb + o.rgb * (1.0 - lit), c.a);
        }
        case 2u: {
            // Where the kept picture is clear the picture so far stays.
            let top = o.rgb / max(o.a, 1e-6);
            r = vec4<f32>(c.rgb * mix(vec3<f32>(1.0), top, o.a), c.a);
        }
        case 3u: { r = vec4<f32>(max(c.rgb, o.rgb), c.a); }
        // The kept picture only where the subject is, or only where it is
        // not. Body blocks' WGSL comes after this, in the same module.
        case 5u: { r = mix(c, o, subject_share(uv, false)); }
        case 6u: { r = mix(c, o, 1.0 - subject_share(uv, true)); }
        default: {}
    }
    return mix(c, r, fx.a.y);
}

fn grade(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    var rgb = straight(c) + vec3<f32>(fx.a.x);
    rgb = (rgb - vec3<f32>(0.5)) * fx.a.y + vec3<f32>(0.5);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(luma), rgb, fx.a.z);
    return premultiplied(rgb, c.a);
}

fn flash(uv: vec2<f32>) -> vec4<f32> {
    return mix(fetch(uv), vec4<f32>(fx.a.yzw, 1.0), fx.a.x);
}

fn vignette(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    // How far out this pixel is, 1 at the corner: measured in the frame's
    // own shape, or with `round` in a true circle.
    let shape = mix(vec2<f32>(1.0), fx.size / min(fx.size.x, fx.size.y), fx.a.z);
    let d = length((uv - vec2<f32>(0.5)) * shape) / length(shape * 0.5);
    let dark = smoothstep(fx.a.y, fx.a.y + 0.5, d) * fx.a.x;
    return vec4<f32>(c.rgb * (1.0 - dark), c.a);
}

fn noise(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let pixel = vec2<u32>(uv * fx.size);
    let grain = (rand(pixel.x, pixel.y, u32(fx.a.y)) - 0.5) * fx.a.x;
    return vec4<f32>(clamp(c.rgb + vec3<f32>(grain * c.a), vec3<f32>(0.0), vec3<f32>(c.a)), c.a);
}

fn scanlines(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let line = u32(floor(uv.y * fx.a.y));
    if ((line & 1u) == 1u) {
        return vec4<f32>(c.rgb * (1.0 - fx.a.x), c.a);
    }
    return c;
}

fn mirror(uv: vec2<f32>) -> vec4<f32> {
    var p = uv;
    let side = u32(fx.a.x);
    if (side == 0u && p.x > 0.5) {
        p.x = 1.0 - p.x;
    } else if (side == 1u && p.x < 0.5) {
        p.x = 1.0 - p.x;
    } else if (side == 2u && p.y > 0.5) {
        p.y = 1.0 - p.y;
    } else if (side == 3u && p.y < 0.5) {
        p.y = 1.0 - p.y;
    }
    return fetch(p);
}

fn pixelate(uv: vec2<f32>) -> vec4<f32> {
    let cell = fx.a.x * min(fx.size.x, fx.size.y);
    if (cell < 1.0) {
        return fetch(uv);
    }
    let pixel = (floor(uv * fx.size / cell) + vec2<f32>(0.5)) * cell;
    return fetch(pixel / fx.size);
}

fn invert(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let rgb = straight(c);
    return premultiplied(mix(rgb, vec3<f32>(1.0) - rgb, fx.a.x), c.a);
}

// From the middle of the frame (or a point moved from it) to `uv`, in
// shorter sides; and back.
fn from_point(uv: vec2<f32>, point: vec2<f32>) -> vec2<f32> {
    return (uv - vec2<f32>(0.5) - point) * fx.size / min(fx.size.x, fx.size.y);
}

fn to_uv(p: vec2<f32>, point: vec2<f32>) -> vec2<f32> {
    return p * min(fx.size.x, fx.size.y) / fx.size + vec2<f32>(0.5) + point;
}

fn luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn zoom_blur(uv: vec2<f32>) -> vec4<f32> {
    let centre = vec2<f32>(0.5) + fx.a.yz;
    let toward = (centre - uv) * fx.a.x;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 32; k = k + 1) {
        sum = sum + fetch(uv + toward * (f32(k) / 31.0));
    }
    return sum / 32.0;
}

fn motion_blur(uv: vec2<f32>) -> vec4<f32> {
    let turn = radians(fx.a.y);
    let reach = fx.a.x * min(fx.size.x, fx.size.y);
    let step = vec2<f32>(cos(turn), -sin(turn)) * reach / fx.size / 16.0;
    var sum = vec4<f32>(0.0);
    for (var k = -16; k <= 16; k = k + 1) {
        sum = sum + fetch(uv + step * f32(k));
    }
    return sum / 33.0;
}

fn swirl(uv: vec2<f32>) -> vec4<f32> {
    let point = fx.a.zw;
    let p = from_point(uv, point);
    let r = length(p);
    let radius = max(fx.a.y, 0.0001);
    if (r >= radius) {
        return fetch(uv);
    }
    let falloff = 1.0 - r / radius;
    let turn = radians(fx.a.x) * falloff * falloff;
    let c = cos(turn);
    let s = sin(turn);
    return fetch(to_uv(vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y), point));
}

fn ripple(uv: vec2<f32>) -> vec4<f32> {
    let p = from_point(uv, vec2<f32>(0.0));
    let kind = u32(fx.a.w + 0.5);
    let wave = 6.2831853;
    var q = p;
    if (kind == 0u) {
        q.x = p.x + fx.a.x * sin(wave * (p.y / fx.a.y - fx.a.z));
    } else if (kind == 1u) {
        q.y = p.y + fx.a.x * sin(wave * (p.x / fx.a.y - fx.a.z));
    } else {
        let r = length(p);
        if (r > 0.0) {
            q = p + p / r * fx.a.x * sin(wave * (r / fx.a.y - fx.a.z));
        }
    }
    return fetch(to_uv(q, vec2<f32>(0.0)));
}

fn bulge(uv: vec2<f32>) -> vec4<f32> {
    let point = fx.a.zw;
    let p = from_point(uv, point);
    let n = length(p) / max(fx.a.y, 0.0001);
    if (n >= 1.0) {
        return fetch(uv);
    }
    let pull = 1.0 - fx.a.x * (1.0 - n * n);
    return fetch(to_uv(p * pull, point));
}

fn light_leak(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let p = from_point(uv, fx.a.yz);
    let d = length(p) / max(fx.a.w, 0.0001);
    let light = fx.b.xyz * fx.a.x * exp(-d * d * 2.0);
    // Screen: light only ever brightens.
    let rgb = vec3<f32>(1.0) - (vec3<f32>(1.0) - straight(c)) * (vec3<f32>(1.0) - light);
    return premultiplied(rgb, c.a);
}

fn hue(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let rgb = straight(c);
    // Turn about the grey axis, keeping brightness.
    let turn = radians(fx.a.x);
    let k = vec3<f32>(0.57735);
    let cs = cos(turn);
    let turned = rgb * cs + cross(k, rgb) * sin(turn) + k * dot(k, rgb) * (1.0 - cs);
    return premultiplied(turned, c.a);
}

fn tile(uv: vec2<f32>) -> vec4<f32> {
    let count = max(floor(fx.a.xy + vec2<f32>(0.5)), vec2<f32>(1.0));
    return fetch(fract(uv * count));
}

fn posterize(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let steps = max(floor(fx.a.x + 0.5), 2.0) - 1.0;
    return premultiplied(floor(straight(c) * steps + vec3<f32>(0.5)) / steps, c.a);
}

fn edges(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let px = 1.0 / fx.size;
    let tl = luma(fetch(uv + vec2<f32>(-px.x, -px.y)).rgb);
    let t = luma(fetch(uv + vec2<f32>(0.0, -px.y)).rgb);
    let tr = luma(fetch(uv + vec2<f32>(px.x, -px.y)).rgb);
    let l = luma(fetch(uv + vec2<f32>(-px.x, 0.0)).rgb);
    let r = luma(fetch(uv + vec2<f32>(px.x, 0.0)).rgb);
    let bl = luma(fetch(uv + vec2<f32>(-px.x, px.y)).rgb);
    let b = luma(fetch(uv + vec2<f32>(0.0, px.y)).rgb);
    let br = luma(fetch(uv + vec2<f32>(px.x, px.y)).rgb);
    let gx = tr + 2.0 * r + br - tl - 2.0 * l - bl;
    let gy = bl + 2.0 * b + br - tl - 2.0 * t - tr;
    let line = clamp(length(vec2<f32>(gx, gy)) * 2.0, 0.0, 1.0);
    let rgb = straight(c);
    let inked = rgb * (1.0 - line * fx.a.x);
    // Alone, each outline keeps the colour under it, lit up.
    let alone = min(rgb * 1.5 + vec3<f32>(0.2), vec3<f32>(1.0)) * line;
    return premultiplied(mix(inked, alone, fx.a.y), c.a);
}

fn gradient_map(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let rgb = straight(c);
    let level = clamp(luma(rgb), 0.0, 1.0);
    let palette = u32(fx.a.y + 0.5);
    var mapped = mix(vec3<f32>(fx.a.z, fx.a.w, fx.b.x), fx.b.yzw, level);
    if (palette == 1u) {
        var heat = array<vec3<f32>, 6>(
            vec3<f32>(0.0, 0.0, 0.0),
            vec3<f32>(0.1, 0.1, 0.8),
            vec3<f32>(0.8, 0.1, 0.6),
            vec3<f32>(1.0, 0.5, 0.0),
            vec3<f32>(1.0, 0.95, 0.2),
            vec3<f32>(1.0, 1.0, 1.0),
        );
        let at = level * 5.0;
        let index = min(u32(floor(at)), 4u);
        mapped = mix(heat[index], heat[index + 1u], at - f32(index));
    } else if (palette == 2u) {
        let hue = level * 0.85;
        mapped = clamp(
            abs(fract(vec3<f32>(hue) + vec3<f32>(1.0, 0.6666667, 0.3333333)) * 6.0 - vec3<f32>(3.0))
                - vec3<f32>(1.0),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    }
    return premultiplied(mix(rgb, mapped, fx.a.x), c.a);
}

fn grid(uv: vec2<f32>) -> vec4<f32> {
    let count = max(floor(fx.a.xy + vec2<f32>(0.5)), vec2<f32>(1.0));
    let local = fract(uv * count);
    // Each cell shows the middle of the frame at the cell's own shape.
    let cell = fx.size / count;
    let fill = max(cell.x / fx.size.x, cell.y / fx.size.y);
    let region = cell / (fill * fx.size) / max(fx.a.z, 1.0);
    return fetch(vec2<f32>(0.5) + (local - vec2<f32>(0.5)) * region);
}

fn spotlight(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let d = length(from_point(uv, fx.a.yz));
    let lit = 1.0 - smoothstep(fx.a.w, fx.a.w + fx.b.x + 0.0001, d);
    return vec4<f32>(c.rgb * (1.0 - fx.a.x * (1.0 - lit)), c.a);
}

fn reveal(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = fx.a.x;
    if (progress >= 1.0) {
        return c;
    }
    let kind = u32(fx.a.y + 0.5);
    let turn = radians(fx.a.z);
    let along = vec2<f32>(cos(turn), -sin(turn));
    // How far through the run this pixel is, 0 to 1.
    var run = 0.0;
    let p = from_point(uv, vec2<f32>(0.0));
    let half = fx.size / min(fx.size.x, fx.size.y) * 0.5;
    if (kind == 1u) {
        run = length(p) / length(half);
    } else if (kind == 3u) {
        let reach = (abs(along.x) + abs(along.y)) * 0.5;
        run = abs(dot(uv - vec2<f32>(0.5), along)) / reach;
    } else if (kind == 4u) {
        // Clockwise from straight up, then on from `angle`.
        let round = atan2(p.x, -p.y) / 6.2831853 - fx.a.z / 360.0;
        run = fract(round + 1.0);
    } else if (kind == 5u) {
        run = (abs(p.x) + abs(p.y)) / (half.x + half.y);
    } else if (kind == 6u) {
        let count = max(floor(fx.b.x + 0.5), 1.0);
        let at = uv * fx.size / (min(fx.size.x, fx.size.y) / count);
        let cell = floor(at);
        let odd = f32((u32(cell.x) + u32(cell.y)) & 1u);
        run = odd * 0.5 + fract(at.x) * 0.5;
    } else if (kind == 7u) {
        let grain = vec2<u32>(uv * fx.size / 3.0);
        run = rand(grain.x, grain.y, 7u);
    } else if (kind >= 8u) {
        // The drawn mattes: ink from the middle, a brush, a paper tear.
        let shape = half * 2.0;
        let one = 1.0 / min(fx.size.x, fx.size.y);
        var matte = 0.0;
        if (kind == 8u) {
            matte = ink_matte(p, progress, fx.b.y, fx.b.z, length(half), one);
        } else if (kind == 9u) {
            matte = brush_matte(p, shape, progress, fx.b.y, fx.b.x, turn, 0.6 * fx.b.z);
        } else {
            matte = tear_matte(p, shape, progress, fx.b.y, fx.b.z, along, one).x;
        }
        return vec4<f32>(c.rgb * matte, c.a);
    } else {
        let reach = (abs(along.x) + abs(along.y)) * 0.5;
        run = dot(uv - vec2<f32>(0.5), along) / reach * 0.5 + 0.5;
        if (kind == 2u) {
            run = fract(run * max(floor(fx.b.x + 0.5), 1.0));
        }
    }
    let soft = fx.a.w;
    let shown = 1.0 - smoothstep(progress * (1.0 + soft) - soft, progress * (1.0 + soft), run);
    return vec4<f32>(c.rgb * shown, c.a);
}

fn blocks(uv: vec2<f32>) -> vec4<f32> {
    let tall = max(fx.a.y * min(fx.size.x, fx.size.y), 2.0);
    let cell = floor(uv * fx.size / vec2<f32>(tall * 2.5, tall));
    let cx = u32(cell.x + 1000.0);
    let cy = u32(cell.y + 1000.0);
    let seed = u32(fx.a.w);
    if (rand(cx, cy, seed) >= fx.a.x) {
        return fetch(uv);
    }
    let push = vec2<f32>(rand(cx, cy, seed + 1u), rand(cx, cy, seed + 2u)) * 2.0 - vec2<f32>(1.0);
    let c = fetch(uv + push * fx.a.z * vec2<f32>(1.0, 0.3));
    if (rand(cx, cy, seed + 3u) < fx.b.x) {
        return vec4<f32>(c.b, c.r, c.g, c.a);
    }
    return c;
}

fn rays(uv: vec2<f32>) -> vec4<f32> {
    let base = fetch(uv);
    let toward = (vec2<f32>(0.5) + fx.a.yz - uv) * fx.a.w;
    var light = vec3<f32>(0.0);
    for (var k = 0; k < 40; k = k + 1) {
        let t = f32(k) / 39.0;
        let c = fetch(uv + toward * t);
        light = light + max(straight(c) - vec3<f32>(fx.b.x), vec3<f32>(0.0)) * c.a * (1.0 - t);
    }
    return covered(vec4<f32>(base.rgb + light / 10.0 * fx.a.x, base.a));
}

fn focus(uv: vec2<f32>) -> vec4<f32> {
    let kind = u32(fx.a.y + 0.5);
    let p = from_point(uv, vec2<f32>(0.0));
    let sharp = fx.a.z * 0.5;
    var weight = 0.0;
    if (kind == 0u) {
        weight = smoothstep(sharp, sharp + 0.25, abs(uv.y - 0.5 - fx.a.w));
    } else {
        weight = smoothstep(sharp, sharp + 0.4, length(p));
    }
    var sum = vec4<f32>(0.0);
    if (kind == 2u) {
        // Taps along an arc around the middle.
        let spin = radians(fx.b.x) * weight * min(fx.a.x * 10.0, 1.0);
        for (var k = -16; k <= 16; k = k + 1) {
            let a = spin * f32(k) / 16.0;
            let q = vec2<f32>(p.x * cos(a) - p.y * sin(a), p.x * sin(a) + p.y * cos(a));
            sum = sum + fetch(to_uv(q, vec2<f32>(0.0)));
        }
        return sum / 33.0;
    }
    // The blur's radius here, in pixels. A wide one is taken from `other`,
    // the picture made `shrink` times smaller, so its taps stay close
    // enough to blend instead of showing as copies; a narrow one from the
    // picture itself, whose 48 taps are at most two pixels apart up to
    // eight pixels out. The two cross over from four to eight pixels.
    let wide = fx.a.x * weight * min(fx.size.x, fx.size.y);
    let reach = wide / fx.size;
    let shrink = max(fx.b.y, 1.0);
    let coarse = select(0.0, smoothstep(4.0, 8.0, wide), shrink > 1.0);
    if (coarse < 1.0) {
        sum = disc(source, uv, reach) * (1.0 - coarse);
    }
    if (coarse > 0.0) {
        sum = sum + disc(other, uv, reach) * coarse;
    }
    return sum;
}

// The mean of `picture` over a disc `reach` wide each way around `uv`:
// 48 taps on a sunflower spiral.
fn disc(picture: texture_2d<f32>, uv: vec2<f32>, reach: vec2<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 48; k = k + 1) {
        let r = sqrt((f32(k) + 0.5) / 48.0);
        let turn = f32(k) * 2.3999632;
        let at = uv + vec2<f32>(cos(turn), sin(turn)) * r * reach;
        sum = sum + textureSampleLevel(picture, linear_sampler, at, 0.0);
    }
    return sum / 48.0;
}

fn place(uv: vec2<f32>) -> vec4<f32> {
    let short = min(fx.size.x, fx.size.y);
    // Behind the card: clear, or a soft, dim copy of the picture.
    var behind = vec4<f32>(0.0);
    if (fx.c.y > 0.0) {
        let reach = fx.c.y * short / fx.size;
        var sum = vec4<f32>(0.0);
        for (var k = 0; k < 48; k = k + 1) {
            let r = sqrt((f32(k) + 0.5) / 48.0);
            let turn = f32(k) * 2.3999632;
            sum = sum + fetch(uv + vec2<f32>(cos(turn), sin(turn)) * r * reach);
        }
        behind = sum / 48.0;
        behind = vec4<f32>(behind.rgb * (1.0 - fx.c.z), behind.a);
    }
    // Pixels from the placed middle, turned back and scaled back.
    let d = (uv - vec2<f32>(0.5) - fx.a.yz) * fx.size;
    let turn = radians(-fx.a.w);
    let r = vec2<f32>(d.x * cos(turn) - d.y * sin(turn), d.x * sin(turn) + d.y * cos(turn));
    let scale = fx.a.x * fx.b.xy;
    if (scale.x <= 0.0001 || scale.y <= 0.0001) {
        return behind;
    }
    let back = r / scale / fx.size + vec2<f32>(0.5);
    let edge = fx.b.w * short * fx.a.x;
    let foot = fx.c.x * short * fx.a.x;
    if (edge <= 0.0 && foot <= 0.0 && fx.c.w <= 0.0 && fx.d.x <= 0.0) {
        if (any(back < vec2<f32>(0.0)) || any(back > vec2<f32>(1.0))) {
            return behind;
        }
        let card = fetch(back) * fx.b.z;
        return card + behind * (1.0 - card.a);
    }
    // A print: the picture on white paper, the bottom edge `foot` deeper.
    let half = scale * fx.size * 0.5;
    let paper_middle = vec2<f32>(0.0, foot * 0.5);
    let paper_half = half + vec2<f32>(edge, edge + foot * 0.5);
    if (fx.c.w > 0.0) {
        // A soft shadow below and to the right, as light from above left
        // casts it.
        let soft = max(fx.c.w * short * fx.a.x, 1.0);
        let fall = vec2<f32>(0.3, 0.6) * soft;
        let distance = rounded_box(r - paper_middle - fall, paper_half, 0.0);
        let shade = (1.0 - smoothstep(-soft, soft, distance)) * 0.45 * fx.b.z;
        behind = vec4<f32>(behind.rgb * (1.0 - shade), shade + behind.a * (1.0 - shade));
    }
    var paper_edge = rounded_box(r - paper_middle, paper_half, 0.0);
    if (fx.d.x > 0.0) {
        // A torn edge: a big slow wander, a middle wobble and fine teeth,
        // measured on the print so the tear travels with it.
        let at = r / (short * fx.a.x) * 1080.0;
        let sd = fx.d.y;
        let wander = (fbm(at * 0.005 + sd * 7.0, 4) - 0.5) * 90.0
            + (fbm(at * 0.03 + sd * 3.0, 3) - 0.5) * 16.0
            + (fbm(at * 0.22 + sd, 2) - 0.5) * 3.5;
        paper_edge = paper_edge + wander * fx.d.x * short * fx.a.x / 1080.0;
    }
    let paper = 1.0 - smoothstep(-0.5, 0.5, paper_edge);
    let photo = 1.0 - smoothstep(-0.5, 0.5, rounded_box(r, half, 0.0));
    let picture = fetch(clamp(back, vec2<f32>(0.0), vec2<f32>(1.0)));
    let white = vec4<f32>(0.97, 0.97, 0.96, 1.0);
    let card = mix(white, picture, photo) * paper * fx.b.z;
    return card + behind * (1.0 - card.a);
}

fn stretch(uv: vec2<f32>) -> vec4<f32> {
    let scale = max(fx.a.xy, vec2<f32>(0.0001));
    let back = (uv - vec2<f32>(0.5)) / scale + vec2<f32>(0.5);
    let outside = any(back < vec2<f32>(0.0)) || any(back > vec2<f32>(1.0));
    if (outside && fx.a.z >= 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return fetch(back);
}

fn dust(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    var rgb = straight(c);
    let seed = u32(fx.a.z);
    let p = from_point(uv, vec2<f32>(0.0)) + vec2<f32>(4.0);
    let room = max(fx.a.w, 0.001);
    let cell = floor(p / room);
    let cx = u32(cell.x);
    let cy = u32(cell.y);
    if (rand(cx, cy, seed) < fx.a.x * 0.35) {
        let middle = (cell + vec2<f32>(rand(cx, cy, seed + 1u), rand(cx, cy, seed + 2u))) * room;
        let radius = room * (0.08 + 0.25 * rand(cx, cy, seed + 3u));
        let speck = 1.0 - smoothstep(radius * 0.6, radius, length(p - middle));
        let light = rand(cx, cy, seed + 4u) < 0.3;
        if (light) {
            rgb = mix(rgb, vec3<f32>(0.95), speck * 0.8);
        } else {
            rgb = mix(rgb, vec3<f32>(0.05), speck * 0.85);
        }
    }
    for (var k = 0u; k < 3u; k = k + 1u) {
        if (rand(k, 7u, seed) < fx.a.y) {
            let x = rand(k, 8u, seed) + 0.01 * sin(uv.y * 9.0 + f32(k));
            let width = 1.2 / fx.size.x;
            let line = 1.0 - smoothstep(0.0, width, abs(uv.x - x));
            rgb = mix(rgb, vec3<f32>(0.1), line * 0.6);
        }
    }
    return premultiplied(rgb, c.a);
}

fn kaleido(uv: vec2<f32>) -> vec4<f32> {
    let count = floor(fx.a.x + 0.5);
    if (count < 2.0) {
        return fetch(uv);
    }
    let point = fx.a.zw;
    let p = from_point(uv, point);
    let turn = radians(fx.a.y);
    let wedge = 6.2831853 / count;
    var angle = atan2(p.y, p.x) - turn;
    angle = angle - floor(angle / wedge) * wedge;
    if (angle > wedge * 0.5) {
        angle = wedge - angle;
    }
    angle = angle + turn;
    let r = length(p);
    return fetch(to_uv(vec2<f32>(cos(angle), sin(angle)) * r, point));
}

fn fringe(uv: vec2<f32>) -> vec4<f32> {
    let centre = vec2<f32>(0.5) + fx.a.yz;
    let out = centre + (uv - centre) * (1.0 - fx.a.x);
    let inside = centre + (uv - centre) * (1.0 + fx.a.x);
    let middle = fetch(uv);
    let red = fetch(out);
    let blue = fetch(inside);
    return vec4<f32>(red.r, middle.g, blue.b, max(middle.a, max(red.a, blue.a)));
}

fn halftone(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let short = min(fx.size.x, fx.size.y);
    let cell = fx.a.x * short;
    if (cell < 2.0) {
        return c;
    }
    // A grid turned on its side, 45 degrees as printers turn theirs.
    let pixel = uv * fx.size;
    let k = cos(radians(fx.a.w));
    let j = sin(radians(fx.a.w));
    let turned = vec2<f32>(k * pixel.x - j * pixel.y, j * pixel.x + k * pixel.y);
    let middle_turned = (floor(turned / cell) + vec2<f32>(0.5)) * cell;
    let middle = vec2<f32>(k * middle_turned.x + j * middle_turned.y, -j * middle_turned.x + k * middle_turned.y);
    let sample = straight(fetch(middle / fx.size));
    let light = clamp((luma(sample) - 0.5) * fx.b.x + 0.5 + fx.b.y, 0.0, 1.0);
    let radius = sqrt(1.0 - light) * cell * 0.7;
    // Uneven inking pushes each dot's edge in or out a little.
    let wobble = (hash12(middle_turned / cell) - 0.5) * 0.12 * fx.b.z * cell;
    // A dot under a pixel wide fades out rather than leaving half a pixel.
    let dot_cover = (1.0 - smoothstep(radius - 0.75, radius + 0.75, length(turned - middle_turned) + wobble))
        * min(radius / 0.75, 1.0);
    let ink = mix(vec3<f32>(0.05), sample, fx.a.z);
    let printed = mix(vec3<f32>(0.97), ink, dot_cover);
    return premultiplied(mix(straight(c), printed, fx.a.y), c.a);
}

// How far `p` is outside a rectangle `half` each way with corners rounded
// by `round`; negative inside.
fn rounded_box(p: vec2<f32>, half: vec2<f32>, round: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(round);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - round;
}

fn prints(uv: vec2<f32>) -> vec4<f32> {
    let count = min(u32(fx.a.x + 0.5), 4u);
    let input = fetch(uv);
    if (count == 0u) {
        return input;
    }
    let short = min(fx.size.x, fx.size.y);
    // Behind: a soft, pale copy of the picture.
    var back = input;
    if (fx.b.z > 0.0) {
        let reach = fx.b.z * short / fx.size;
        var sum = vec4<f32>(0.0);
        for (var k = 0; k < 48; k = k + 1) {
            let r = sqrt((f32(k) + 0.5) / 48.0);
            let turn = f32(k) * 2.3999632;
            sum = sum + fetch(uv + vec2<f32>(cos(turn), sin(turn)) * r * reach);
        }
        back = sum / 48.0;
    }
    var rgb = mix(straight(back), vec3<f32>(1.0), fx.b.w);
    let p = from_point(uv, vec2<f32>(0.0));
    let frame_half = fx.size / short * 0.5;
    let pixel = 1.0 / short;
    var places = array<vec2<f32>, 4>(
        vec2<f32>(0.02, -0.06),
        vec2<f32>(0.26, -0.1),
        vec2<f32>(-0.22, 0.1),
        vec2<f32>(0.1, 0.16),
    );
    var leans = array<f32, 4>(-1.0, 0.7, -0.45, 0.9);
    // Where each print flies in from, in shorter sides from its place,
    // and how far it is turned as it sets off.
    var starts = array<vec2<f32>, 4>(
        vec2<f32>(0.15, 1.3),
        vec2<f32>(1.5, 0.35),
        vec2<f32>(-1.5, -0.3),
        vec2<f32>(0.9, -1.3),
    );
    var spins = array<f32, 4>(-8.0, 28.0, -32.0, 20.0);
    let border = fx.b.y;
    // Back to front, each print over what is behind it.
    for (var i = 0u; i < count; i = i + 1u) {
        let flight = clamp(fx.c.x - 0.6 * f32(i), 0.0, 1.0);
        if (flight <= 0.0) {
            continue;
        }
        // Fast at first, slowing as it lands.
        let left = pow(1.0 - flight, 3.0);
        let half = frame_half * fx.a.y * (1.0 - 0.2 * f32(i)) * (1.0 + 0.15 * left);
        let turn = radians(fx.a.w + fx.b.x * leans[i] + spins[i] * left);
        let c = cos(turn);
        let s = sin(turn);
        let d = p - places[i] * fx.a.z - starts[i] * left;
        let local = vec2<f32>(c * d.x + s * d.y, -s * d.x + c * d.y);
        let edge = half + vec2<f32>(border);
        // A soft shadow below and to the right.
        let fall = d - vec2<f32>(0.01, 0.016);
        let shadow_local = vec2<f32>(c * fall.x + s * fall.y, -s * fall.x + c * fall.y);
        let shadow = 1.0 - smoothstep(-0.01, 0.05, rounded_box(shadow_local, edge, border * 0.4));
        rgb = rgb * (1.0 - shadow * 0.35);
        let card = 1.0 - smoothstep(-pixel, pixel, rounded_box(local, edge, border * 0.4));
        let photo = 1.0 - smoothstep(-pixel, pixel, rounded_box(local, half, border * 1.2));
        let picture = straight(fetch(local / half * 0.5 + vec2<f32>(0.5)));
        let face = mix(vec3<f32>(0.96, 0.96, 0.95), picture, photo);
        rgb = mix(rgb, face, card);
    }
    return premultiplied(rgb, max(input.a, back.a));
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return kernel(in.position.xy / fx.size);
}

// The chain's last draw, straight into the canvas format: from encoded
// values, or from light.
@fragment
fn fs_last_encoded(in: Out) -> @location(0) vec4<f32> {
    return held(kernel(in.position.xy / fx.size));
}

@fragment
fn fs_last_light(in: Out) -> @location(0) vec4<f32> {
    return held(encoded_of(kernel(in.position.xy / fx.size)));
}

// A step's last draw when the next step wants the other values.
@fragment
fn fs_into_encoded(in: Out) -> @location(0) vec4<f32> {
    return encoded_of(kernel(in.position.xy / fx.size));
}

@fragment
fn fs_into_light(in: Out) -> @location(0) vec4<f32> {
    return light_of(kernel(in.position.xy / fx.size));
}

fn kernel(uv: vec2<f32>) -> vec4<f32> {
    switch (fx.code.x) {
        case 0u: { return transform(uv); }
        case 1u: { return rgb_split(uv); }
        case 2u: { return slices(uv); }
        // 3, the blur, is drawn by its plan: GAUSS, HALVE and SMOOTH_UP.
        case 4u: { return grade(uv); }
        case 5u: { return flash(uv); }
        case 6u: { return vignette(uv); }
        case 7u: { return noise(uv); }
        case 8u: { return scanlines(uv); }
        case 9u: { return mirror(uv); }
        case 10u: { return pixelate(uv); }
        case 11u: { return invert(uv); }
        case 12u: { return zoom_blur(uv); }
        case 13u: { return motion_blur(uv); }
        case 14u: { return swirl(uv); }
        case 15u: { return ripple(uv); }
        case 16u: { return bulge(uv); }
        // 17, the glow, is drawn by its plan: GLOW_BRIGHT, HALVE, GLOW_UP
        // and GLOW_ADD.
        case 18u: { return light_leak(uv); }
        case 19u: { return hue(uv); }
        case 20u: { return tile(uv); }
        case 21u: { return posterize(uv); }
        case 22u: { return edges(uv); }
        case 23u: { return gradient_map(uv); }
        case 24u: { return grid(uv); }
        case 25u: { return spotlight(uv); }
        case 26u: { return reveal(uv); }
        case 27u: { return stretch(uv); }
        case 28u: { return dust(uv); }
        case 29u: { return kaleido(uv); }
        case 30u: { return fringe(uv); }
        case 31u: { return halftone(uv); }
        case 32u: { return prints(uv); }
        case 33u: { return blocks(uv); }
        case 34u: { return rays(uv); }
        case 35u: { return focus(uv); }
        case 36u: { return place(uv); }
        case 37u: { return blend(uv); }
        case 38u: { return leak(uv); }
        case 39u: { return burn(uv); }
        case 40u: { return bokeh(uv); }
        case 41u: { return flare(uv); }
        case 42u: { return motes(uv); }
        case 43u: { return embers(uv); }
        case 44u: { return snow(uv); }
        case 45u: { return rain(uv); }
        case 46u: { return sparks(uv); }
        case 47u: { return fog(uv); }
        case 48u: { return smoke(uv); }
        case 49u: { return film_grain(uv); }
        case 50u: { return film_damage(uv); }
        case 51u: { return grime(uv); }
        case 52u: { return flicker(uv); }
        case 53u: { return tape(uv); }
        case 54u: { return band_tear(uv); }
        case 55u: { return paper(uv); }
        case 56u: { return crumple(uv); }
        case 57u: { return burn_away(uv); }
        case 58u: { return subject_outline(uv); }
        case 59u: { return subject_aura(uv); }
        case 60u: { return subject_flames(uv); }
        case 61u: { return subject_sparks(uv); }
        case 62u: { return subject_echo(uv); }
        case 100u: { return gauss(uv); }
        case 101u: { return halve(uv); }
        case 102u: { return smooth_up(uv); }
        case 103u: { return glow_bright(uv); }
        case 104u: { return glow_up(uv); }
        case 105u: { return glow_add(uv); }
        default: { return fetch(uv); }
    }
}
