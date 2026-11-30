
struct ColourParams {
    // Width, height, grain seed, blur radius.
    frame: vec4<u32>,
    v: array<vec4<f32>, 8>,
    hsl: array<vec4<f32>, 8>,
    // At each of 256 steps: the all-channel curve, then red, green, blue.
    curves: array<vec4<f32>, 256>,
};

fn colour_luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

fn colour_smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = clamp((value - low) / (high - low), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn colour_midtones(level: f32) -> f32 {
    let l = clamp(level, 0.0, 1.0);
    return 4.0 * l * (1.0 - l);
}

// Straight colour, each channel at most 1; black where nothing is drawn.
fn colour_straight(c: vec4<f32>) -> vec3<f32> {
    if (c.a <= 0.0) {
        return vec3<f32>(0.0);
    }
    return min(c.rgb / c.a, vec3<f32>(1.0));
}

fn colour_out(rgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
}

// The value `x` wrapped into 0 up to `m`, as Rust's rem_euclid.
fn colour_wrap(x: f32, m: f32) -> f32 {
    return x - m * floor(x / m);
}

// Chroma key. v[0]: key colour, strength. v[1]: shadow, reach, soft, key luma.
// v[2].x: the share of the soft edge clean up takes out.
fn chroma_of(c: vec3<f32>) -> vec2<f32> {
    let y = colour_luma(c);
    let scale = max(y, 0.1);
    return vec2<f32>((c.b - y) * 0.539 / scale, (c.r - y) * 0.635 / scale);
}

fn chroma_key(c: vec4<f32>) -> vec4<f32> {
    if (c.a <= 0.0) {
        return c;
    }
    let key = colour_params.v[0].xyz;
    let shadow = colour_params.v[1].x;
    let reach = colour_params.v[1].y;
    let soft = colour_params.v[1].z;
    let key_luma = colour_params.v[1].w;
    let colour = colour_straight(c);
    let d = chroma_of(colour) - chroma_of(key);
    let distance = sqrt(d.x * d.x + d.y * d.y);
    var keep = colour_smooth(reach, reach + soft, distance);
    let choke = colour_params.v[2].x;
    if (choke > 0.0) {
        keep = clamp((keep - choke) / (1.0 - choke), 0.0, 1.0);
    }
    if (shadow > 0.0 && keep < 1.0) {
        let darker = clamp((key_luma - colour_luma(colour)) / max(key_luma, 1e-3), 0.0, 1.0);
        keep = max(keep, darker * shadow);
    }
    if (keep >= 1.0) {
        return c;
    }
    let spill = 1.0 - keep;
    let grey = vec3<f32>(colour_luma(colour));
    let alpha = c.a * keep;
    let excess = (colour - grey) * (key - vec3<f32>(key_luma));
    let pulled = grey + (colour - grey) * (1.0 - spill);
    let cleaned = select(colour, pulled, excess > vec3<f32>(0.0));
    return vec4<f32>(clamp(cleaned, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
}

// Grade. v[0]: which curves are on. v[1], v[2], v[3]: the lift, gamma and
// gain offsets. v[4].x: 1 when any HSL colour is set.
fn grade_look_up(column: u32, value: f32) -> f32 {
    let position = clamp(value, 0.0, 1.0) * 255.0;
    let low = u32(floor(position));
    let high = min(low + 1u, 255u);
    let t = position - f32(low);
    return colour_params.curves[low][column] * (1.0 - t) + colour_params.curves[high][column] * t;
}

fn grade_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let high = max(c.r, max(c.g, c.b));
    let low = min(c.r, min(c.g, c.b));
    let light = (high + low) / 2.0;
    let range = high - low;
    if (range <= 1e-6) {
        return vec3<f32>(0.0, 0.0, light);
    }
    let saturation = range / max(1.0 - abs(2.0 * light - 1.0), 1e-6);
    var hue = 0.0;
    if (high == c.r) {
        hue = 60.0 * colour_wrap((c.g - c.b) / range, 6.0);
    } else if (high == c.g) {
        hue = 60.0 * ((c.b - c.r) / range + 2.0);
    } else {
        hue = 60.0 * ((c.r - c.g) / range + 4.0);
    }
    return vec3<f32>(hue, min(saturation, 1.0), light);
}

fn grade_from_hsl(hue: f32, saturation: f32, light: f32) -> vec3<f32> {
    let chroma = (1.0 - abs(2.0 * light - 1.0)) * saturation;
    let sector = colour_wrap(hue, 360.0) / 60.0;
    let second = chroma * (1.0 - abs(colour_wrap(sector, 2.0) - 1.0));
    var rgb = vec3<f32>(chroma, 0.0, second);
    switch u32(sector) {
        case 0u: { rgb = vec3<f32>(chroma, second, 0.0); }
        case 1u: { rgb = vec3<f32>(second, chroma, 0.0); }
        case 2u: { rgb = vec3<f32>(0.0, chroma, second); }
        case 3u: { rgb = vec3<f32>(0.0, second, chroma); }
        case 4u: { rgb = vec3<f32>(second, 0.0, chroma); }
        default: {}
    }
    return rgb + vec3<f32>(light - chroma / 2.0);
}

fn grade_weight(index: u32, hue: f32) -> f32 {
    var centres = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 310.0);
    let centre = centres[index];
    var next = centres[(index + 1u) % 8u];
    if (index == 7u) {
        next = next + 360.0;
    }
    var previous = centres[(index + 7u) % 8u];
    if (index == 0u) {
        previous = previous - 360.0;
    }
    var delta = colour_wrap(hue - centre, 360.0);
    if (delta > 180.0) {
        delta = delta - 360.0;
    }
    var reach = centre - previous;
    if (delta >= 0.0) {
        reach = next - centre;
    }
    return max(1.0 - abs(delta) / reach, 0.0);
}

fn grade_hsl(colour: vec3<f32>) -> vec3<f32> {
    let hsl = grade_to_hsl(colour);
    if (hsl.y <= 1e-4) {
        return colour;
    }
    var turn = 0.0;
    var scale = 0.0;
    var lift = 0.0;
    for (var index = 0u; index < 8u; index = index + 1u) {
        let weight = grade_weight(index, hsl.x);
        if (weight > 0.0) {
            let setting = colour_params.hsl[index];
            turn = turn + setting.x * weight;
            scale = scale + setting.y * weight;
            lift = lift + setting.z * weight;
        }
    }
    let saturation = clamp(hsl.y * (1.0 + scale), 0.0, 1.0);
    let light = clamp(hsl.z + lift * 0.3 * saturation, 0.0, 1.0);
    return grade_from_hsl(hsl.x + turn * 30.0, saturation, light);
}

fn grade_pixel(c: vec4<f32>) -> vec4<f32> {
    if (c.a <= 0.0) {
        return c;
    }
    var colour = colour_straight(c);
    let on = colour_params.v[0];
    if (on.x > 0.5) {
        colour = vec3<f32>(
            grade_look_up(0u, colour.r),
            grade_look_up(0u, colour.g),
            grade_look_up(0u, colour.b),
        );
    }
    if (on.y > 0.5) {
        colour.r = grade_look_up(1u, colour.r);
    }
    if (on.z > 0.5) {
        colour.g = grade_look_up(2u, colour.g);
    }
    if (on.w > 0.5) {
        colour.b = grade_look_up(3u, colour.b);
    }
    let lift = colour_params.v[1].xyz;
    let gamma = colour_params.v[2].xyz;
    let gain = colour_params.v[3].xyz;
    let lifted = colour + lift * (vec3<f32>(1.0) - colour);
    let gained = max(lifted * (vec3<f32>(1.0) + gain), vec3<f32>(0.0));
    let power = vec3<f32>(1.0) / max(vec3<f32>(1.0) + gamma, vec3<f32>(0.1));
    colour = select(pow(gained, power), vec3<f32>(0.0), gained <= vec3<f32>(0.0));
    if (colour_params.v[4].x > 0.5) {
        colour = grade_hsl(colour);
    }
    return colour_out(colour, c.a);
}

// Adjust. v[0]: exposure gain, warmth, tint, lift. v[1]: contrast,
// highlights, shadows, whites. v[2]: blacks, brilliance, saturation, hue
// turn in radians. v[3]: fade, clarity, sharpen, vignette. v[4].x: grain.
fn adjust_tone(colour: vec3<f32>) -> vec3<f32> {
    let p0 = colour_params.v[0];
    let p1 = colour_params.v[1];
    let p2 = colour_params.v[2];
    var c = colour * p0.x;
    c.r = c.r * (1.0 + p0.y);
    c.b = c.b * (1.0 - p0.y);
    c.g = c.g * (1.0 - p0.z);
    c = c + vec3<f32>(p0.w);
    if (p1.x != 1.0) {
        c = (c - vec3<f32>(0.5)) * p1.x + vec3<f32>(0.5);
    }
    let level = clamp(colour_luma(c), 0.0, 1.0);
    let shift = 0.25
        * (p1.y * colour_smooth(0.5, 1.0, level)
            + p1.z * (1.0 - colour_smooth(0.0, 0.5, level))
            + p1.w * colour_smooth(0.75, 1.0, level)
            + p2.x * (1.0 - colour_smooth(0.0, 0.25, level)))
        + 0.2 * p2.y * colour_midtones(level);
    c = c + vec3<f32>(shift);
    if (p2.z != 1.0) {
        let grey = vec3<f32>(colour_luma(c));
        c = grey + (c - grey) * p2.z;
    }
    if (p2.w != 0.0) {
        let s = sin(p2.w);
        let cs = cos(p2.w);
        let third = (1.0 - cs) / 3.0;
        let root = sqrt(1.0 / 3.0) * s;
        let a = cs + third;
        let b = third - root;
        let k = third + root;
        c = vec3<f32>(
            c.r * a + c.g * b + c.b * k,
            c.r * k + c.g * a + c.b * b,
            c.r * b + c.g * k + c.b * a,
        );
    }
    let fade = colour_params.v[3].x;
    if (fade != 0.0) {
        c = c * (1.0 - 0.35 * fade) + vec3<f32>(0.15 * fade);
    }
    return c;
}

fn adjust_hash(x: u32, y: u32, seed: u32) -> f32 {
    var h = (x * 0x8da6b343u) ^ (y * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
    h = h ^ (h >> 13u);
    h = h * 0x5bd1e995u;
    h = h ^ (h >> 15u);
    return f32(h & 0x00ffffffu) / 16777215.0;
}

// Straight `colour` with the vignette and grain at `pixel`, premultiplied
// by `alpha`.
fn adjust_finish(colour: vec3<f32>, alpha: f32, pixel: vec2<u32>) -> vec4<f32> {
    var c = colour;
    let vignette = colour_params.v[3].w;
    if (vignette != 0.0) {
        let size = vec2<f32>(f32(colour_params.frame.x), f32(colour_params.frame.y));
        let d = (vec2<f32>(pixel) + vec2<f32>(0.5)) / size * 2.0 - vec2<f32>(1.0);
        let distance = sqrt(d.x * d.x + d.y * d.y) / 1.4142135;
        c = c * (1.0 - vignette * colour_smooth(0.35, 1.0, distance));
    }
    let grain = colour_params.v[4].x;
    if (grain != 0.0) {
        let noise = adjust_hash(pixel.x, pixel.y, colour_params.frame.z) - 0.5;
        c = c + vec3<f32>(noise * grain * 0.25);
    }
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
}

// The work that does not look at neighbours, as unrounded straight colour;
// nothing where nothing is drawn.
fn adjust_toned(c: vec4<f32>) -> vec4<f32> {
    if (c.a <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, c.a);
    }
    return vec4<f32>(adjust_tone(colour_straight(c)), c.a);
}

// How much a straight colour reads as skin, 0 to 1, as `skin_weight` in
// lut.rs: Cb 77 to 120 and Cr 137 to 173 out of 255, fading over 6.
fn colour_skin(rgb: vec3<f32>) -> f32 {
    let cb = (0.5 - 0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b) * 255.0;
    let cr = (0.5 + 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b) * 255.0;
    let b = clamp(min((cb - 71.0) / 6.0, (126.0 - cb) / 6.0), 0.0, 1.0);
    let r = clamp(min((cr - 131.0) / 6.0, (179.0 - cr) / 6.0), 0.0, 1.0);
    return b * r;
}

// LUT. v[0]: strength, points a side, 1 to hold skin back.
fn lut_pixel(c: vec4<f32>) -> vec4<f32> {
    if (c.a <= 0.0) {
        return c;
    }
    let colour = colour_straight(c);
    let strength = colour_params.v[0].x;
    let size = i32(colour_params.v[0].y + 0.5);
    let position = clamp(colour, vec3<f32>(0.0), vec3<f32>(1.0)) * f32(size - 1);
    let low = min(vec3<i32>(floor(position)), vec3<i32>(size - 2));
    let part = position - vec3<f32>(low);
    var mapped = vec3<f32>(0.0);
    for (var corner = 0; corner < 8; corner = corner + 1) {
        let d = vec3<i32>(corner & 1, (corner >> 1u) & 1, (corner >> 2u) & 1);
        let w = select(vec3<f32>(1.0) - part, part, d == vec3<i32>(1));
        let weight = w.x * w.y * w.z;
        if (weight != 0.0) {
            mapped = mapped + textureLoad(colour_lut, low + d, 0).rgb * weight;
        }
    }
    var mix = strength;
    if (colour_params.v[0].z > 0.5) {
        mix = strength * (1.0 - colour_skin(colour));
    }
    return colour_out(colour + (mapped - colour) * mix, c.a);
}
