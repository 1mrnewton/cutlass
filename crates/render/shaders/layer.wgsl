
struct Params {
    picture_x: vec4<f32>,
    picture_y: vec4<f32>,
    oriented_x: vec4<f32>,
    oriented_y: vec4<f32>,
    texture_x: vec4<f32>,
    texture_y: vec4<f32>,
    // Picture width and height, oriented width and height.
    sizes: vec4<f32>,
    // Texture width and height, opacity, kind: 0 rgba, 1 yuv, 2 yuv with
    // Cb and Cr interleaved in one texture.
    source: vec4<f32>,
    // Tone after the matrix: source curve, destination curve (0 Rec.709,
    // 1 HLG, 2 PQ), PQ reference nits, and 1 when it changes the sample.
    tone: vec4<f32>,
    // Linear gamut adaptation rows; w is 1 on the first row when there is
    // one. On the second row w is the matrix of a yuv picture (0 BT.709,
    // 1 BT.601, 2 BT.2020), and on the third 1 when its samples are full
    // range.
    adapt_r: vec4<f32>,
    adapt_g: vec4<f32>,
    adapt_b: vec4<f32>,
    // The canvas-to-picture map's divisor row: a picture seen at an angle
    // is at (picture_x . p, picture_y . p) / (picture_w . p). A flat one
    // has (0, 0, 1).
    picture_w: vec4<f32>,
    // How a yuv picture is stored: luma columns and rows to one chroma
    // sample, how many of its codes one 8-bit code is (1, 4 at 10 bits, 16
    // at 12), and its largest code.
    planes: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var tex0: texture_2d<f32>;
@group(0) @binding(2) var tex1: texture_2d<f32>;
@group(0) @binding(3) var tex2: texture_2d<f32>;

struct Out {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Out {
    // One triangle that covers the whole canvas.
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    var out: Out;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn map(row_x: vec4<f32>, row_y: vec4<f32>, p: vec2<f32>) -> vec2<f32> {
    let q = vec3<f32>(p, 1.0);
    return vec2<f32>(dot(row_x.xyz, q), dot(row_y.xyz, q));
}

// The curves in the color crate's transfer module.
const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.55991073;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;
const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;

fn decode_curve(encoded: vec3<f32>, curve: f32, nits: f32) -> vec3<f32> {
    let e = clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0));
    if (curve < 0.5) {
        return select(
            pow((e + 0.099) / 1.099, vec3<f32>(1.0 / 0.45)),
            e / 4.5,
            e < vec3<f32>(0.081),
        );
    }
    if (curve < 1.5) {
        return select(
            (exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0,
            e * e / 3.0,
            e <= vec3<f32>(0.5),
        );
    }
    let raised = pow(e, vec3<f32>(1.0 / PQ_M2));
    let ratio = max(raised - PQ_C1, vec3<f32>(0.0)) / (PQ_C2 - PQ_C3 * raised);
    let light = select(10000.0 * pow(ratio, vec3<f32>(1.0 / PQ_M1)), vec3<f32>(0.0), raised <= vec3<f32>(PQ_C1));
    return clamp(light / nits, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn encode_curve(linear: vec3<f32>, curve: f32, nits: f32) -> vec3<f32> {
    let l = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    if (curve < 0.5) {
        return select(1.099 * pow(l, vec3<f32>(0.45)) - 0.099, 4.5 * l, l < vec3<f32>(0.018));
    }
    if (curve < 1.5) {
        return select(
            HLG_A * log(max(12.0 * l - HLG_B, vec3<f32>(1.0e-6))) + HLG_C,
            sqrt(3.0 * l),
            l <= vec3<f32>(1.0 / 12.0),
        );
    }
    let y = clamp(l * nits / 10000.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym = pow(y, vec3<f32>(PQ_M1));
    let signal = pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), vec3<f32>(PQ_M2));
    return select(signal, vec3<f32>(0.0), l * nits <= vec3<f32>(0.0));
}

fn tone(rgb: vec3<f32>) -> vec3<f32> {
    if (params.tone.w < 0.5) {
        return rgb;
    }
    var linear = decode_curve(rgb, params.tone.x, params.tone.z);
    if (params.adapt_r.w > 0.5) {
        linear = clamp(
            vec3<f32>(
                dot(params.adapt_r.xyz, linear),
                dot(params.adapt_g.xyz, linear),
                dot(params.adapt_b.xyz, linear),
            ),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    }
    return encode_curve(linear, params.tone.y, params.tone.z);
}

fn outside(p: vec2<f32>, size: vec2<f32>) -> bool {
    return p.x < 0.0 || p.y < 0.0 || p.x >= size.x || p.y >= size.y;
}

// A sample's code. A wide one has its high byte in green, which is 0 in a
// texture of 8-bit samples.
fn code(sample: vec4<f32>) -> f32 {
    return sample.r * 255.0 + sample.g * 255.0 * 256.0;
}

// Picture pixel `index`, through the crop and the file turn to the
// texture. A pixel the crop leaves outside the source is clear.
fn picture_pixel(index: vec2<f32>) -> vec4<f32> {
    let oriented = map(params.oriented_x, params.oriented_y, index + 0.5);
    if (outside(oriented, params.sizes.zw)) {
        return vec4<f32>(0.0);
    }
    let stored = map(params.texture_x, params.texture_y, floor(oriented) + 0.5);
    let size = params.source.xy;
    let texel = vec2<i32>(clamp(floor(stored), vec2<f32>(0.0), size - 1.0));
    if (params.source.w < 0.5) {
        return textureLoad(tex0, texel, 0);
    }
    let chroma = texel / vec2<i32>(params.planes.xy);
    // The range and the matrix the stream names, as the CPU conversion:
    // studio swing is (Y - 16) / 219 and (C - 128) / 224, full range
    // Y / 255 and (C - 128) / 255, the levels of a wider sample as many
    // times larger as it has more codes.
    let shift = params.planes.z;
    var y = code(textureLoad(tex0, texel, 0));
    var cb = 0.0;
    var cr = 0.0;
    if (params.source.w > 1.5) {
        let cbcr = textureLoad(tex1, chroma, 0).rg * 255.0;
        cb = cbcr.x - 128.0;
        cr = cbcr.y - 128.0;
    } else {
        cb = code(textureLoad(tex1, chroma, 0)) - 128.0 * shift;
        cr = code(textureLoad(tex2, chroma, 0)) - 128.0 * shift;
    }
    if (params.adapt_b.w > 0.5) {
        y = y / params.planes.w;
        cb = cb / params.planes.w;
        cr = cr / params.planes.w;
    } else {
        y = (y - 16.0 * shift) / (219.0 * shift);
        cb = cb / (224.0 * shift);
        cr = cr / (224.0 * shift);
    }
    var kr = 0.2126;
    var kb = 0.0722;
    if (params.adapt_g.w > 1.5) {
        kr = 0.2627;
        kb = 0.0593;
    } else if (params.adapt_g.w > 0.5) {
        kr = 0.299;
        kb = 0.114;
    }
    let kg = 1.0 - kr - kb;
    let rgb = tone(clamp(
        vec3<f32>(
            y + 2.0 * (1.0 - kr) * cr,
            y - 2.0 * kb * (1.0 - kb) / kg * cb - 2.0 * kr * (1.0 - kr) / kg * cr,
            y + 2.0 * (1.0 - kb) * cb,
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    ));
    // Each channel is stored as a byte, as the CPU picture holds it.
    return vec4<f32>(round(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) / 255.0, 1.0);
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    // `position.xy` is the canvas pixel center, and `picture` the matching
    // point of the placed picture, where pixel i spans i to i + 1.
    let canvas = vec3<f32>(in.position.xy, 1.0);
    // At or behind the camera's plane there is no picture.
    let w = dot(params.picture_w.xyz, canvas);
    if (!(w > 0.0)) {
        discard;
    }
    let picture = vec2<f32>(dot(params.picture_x.xyz, canvas), dot(params.picture_y.xyz, canvas)) / w;
    if (outside(picture, params.sizes.xy)) {
        discard;
    }
    // How the picture point moves for one canvas pixel right (`across`)
    // and one down (`down`): d(u)/d(x) = (a - u g) / w and so on, as
    // Projective::step. Under an angle these change across the picture.
    let g = params.picture_w.xy;
    let du = (params.picture_x.xy - picture.x * g) / w;
    let dv = (params.picture_y.xy - picture.y * g) / w;
    let across = vec2<f32>(du.x, dv.x);
    let down = vec2<f32>(du.y, dv.y);
    // `step` is picture pixels to one canvas pixel along the coarser
    // picture axis.
    let step = max(length(du), length(dv));
    // A picture drawn smaller than its size is the mean of a grid of reads
    // over the patch of picture one canvas pixel covers, one read per
    // picture pixel each way, at most MAX_TAPS: one read would skip pixels
    // between canvas pixels, and a fine pattern would break into stripes
    // that crawl as it moves. At its size or larger it is one read.
    let taps = vec2<i32>(
        clamp(i32(ceil(length(across) - TAP_SLACK)), 1, MAX_TAPS),
        clamp(i32(ceil(length(down) - TAP_SLACK)), 1, MAX_TAPS),
    );
    if (taps.x == 1 && taps.y == 1) {
        return read(picture, step) * params.source.z;
    }
    var sum = vec4<f32>(0.0);
    for (var j = 0; j < taps.y; j = j + 1) {
        let fy = (f32(j) + 0.5) / f32(taps.y) - 0.5;
        for (var i = 0; i < taps.x; i = i + 1) {
            let fx = (f32(i) + 0.5) / f32(taps.x) - 0.5;
            sum = sum + read(picture + across * fx + down * fy, step);
        }
    }
    return sum / f32(taps.x * taps.y) * params.source.z;
}

// Reads per canvas pixel along each way a shrunk picture is read, at most:
// past eight times smaller the reads stand further apart than a pixel.
const MAX_TAPS: i32 = 8;
// So a picture at its size, whose slope comes out a hair over 1 in f32,
// is still read once.
const TAP_SLACK: f32 = 0.001;

// The picture at `picture`, read `step` picture pixels to one canvas pixel.
fn read(picture: vec2<f32>, step: f32) -> vec4<f32> {
    // Bilinear between the four nearest pixel centers, the edge pixel
    // repeated past the edge.
    let at = picture - 0.5;
    let base = floor(at);
    let weight = at - base;
    let last = params.sizes.xy - 1.0;
    let near = clamp(base, vec2<f32>(0.0), last);
    let far = clamp(base + 1.0, vec2<f32>(0.0), last);
    let top = mix(
        picture_pixel(near),
        picture_pixel(vec2<f32>(far.x, near.y)),
        weight.x,
    );
    let bottom = mix(
        picture_pixel(vec2<f32>(near.x, far.y)),
        picture_pixel(far),
        weight.x,
    );
    var color = mix(top, bottom, weight.y);
    // A picture drawn larger than its size is read more and more through
    // a cubic B-spline over the sixteen nearest pixels, all of it from 1.25
    // times its size, as the CPU path does: bilinear weights soften fine
    // noise more between pixel centers than on them, which shows as a grid
    // on an enlarged noisy picture.
    let t = clamp((1.0 - step) / 0.2, 0.0, 1.0);
    let share = t * t * (3.0 - 2.0 * t);
    if (share > 0.0) {
        let wx = spline_weights(weight.x);
        let wy = spline_weights(weight.y);
        var spline = vec4<f32>(0.0);
        for (var j = 0; j < 4; j = j + 1) {
            let cy = clamp(base.y - 1.0 + f32(j), 0.0, last.y);
            var line = vec4<f32>(0.0);
            for (var i = 0; i < 4; i = i + 1) {
                let cx = clamp(base.x - 1.0 + f32(i), 0.0, last.x);
                line = line + picture_pixel(vec2<f32>(cx, cy)) * wx[i];
            }
            spline = spline + line * wy[j];
        }
        color = mix(color, spline, share);
    }
    return color;
}

// The cubic B-spline's weights for the four pixels around a point `f` past
// the second one's center.
fn spline_weights(f: f32) -> vec4<f32> {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4<f32>(
        (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0,
        (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0,
        (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0,
        f3 / 6.0,
    );
}
