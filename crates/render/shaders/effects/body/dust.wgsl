// How long the dust lasts, as a share of the front's way over the subject.
const DUST_LIFE: f32 = 0.6;
const DUST_STEPS: i32 = 12;
// How far the hole is looked out of, in directions and steps.
const FILL_WAYS: i32 = 16;
const FILL_STEPS: i32 = 8;

// The dust map is two pictures in one, side by side along the longer way:
// first the noises, then the picture behind the subject. Where `uv` of
// one of them is in it, `half` being which.
fn dust_place(uv: vec2<f32>, half: f32) -> vec2<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(other));
    let at = clamp(uv, texel, vec2<f32>(1.0) - texel);
    if (fx.size.x >= fx.size.y) {
        return vec2<f32>((at.x + half) * 0.5, at.y);
    }
    return vec2<f32>(at.x, (at.y + half) * 0.5);
}

// The dust map. The noises are the flow, then when the front takes each
// place, 0 to 1 over the subject whatever its size, then the threads'
// noise. a: the angle, the threads' shapes a shorter side and the seed.
// `other` is the subject's middle and the current picture what is behind
// it.
fn dust_map(whole: vec2<f32>) -> vec4<f32> {
    let wide = fx.size.x >= fx.size.y;
    let place = select(whole.y, whole.x, wide) * 2.0;
    let uv = select(vec2<f32>(whole.x, fract(place)), vec2<f32>(fract(place), whole.y), wide);
    if (place >= 1.0) {
        return fetch(uv);
    }
    let middle = textureSampleLevel(other, linear_sampler, vec2<f32>(0.5), 0.0);
    let p = from_middle(uv);
    let a = radians(fx.a.x);
    let along = dot(p - middle.xy, vec2<f32>(cos(a), sin(a))) / (4.4 * middle.z) + 0.5;
    let away = hash22(vec2<f32>(fx.a.z, 7.13)) * 61.0;
    let q = p * 5.0 + away;
    let ragged = (fbm(p * 4.5 + away + vec2<f32>(4.0), 4) - 0.5) * 0.7;
    return vec4<f32>(
        fbm(q, 4) - 0.5,
        fbm(q + vec2<f32>(23.0, 31.0), 4) - 0.5,
        clamp(1.0 - along + ragged, 0.0, 1.0),
        fbm(p * fx.a.y + away + vec2<f32>(8.0), 4),
    );
}

// The picture with what is round the subject carried over it: the nearest
// of it each way, the nearer the more. The steps grow, so a few of them
// cross a subject that fills the frame. Drawn small and then blurred, so
// it is cheap and has no lines in it.
fn behind_subject(uv: vec2<f32>) -> vec4<f32> {
    if (subject_at(uv) < 0.02) {
        return fetch(uv);
    }
    let axis = short_uv();
    let start = hash12(floor(uv * fx.size));
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var way = 0; way < FILL_WAYS; way = way + 1) {
        let a = (f32(way) + start) * TAU / f32(FILL_WAYS);
        let dir = vec2<f32>(cos(a), sin(a)) * axis;
        var far = 0.015 + 0.02 * fract(f32(way) * 0.618 + start);
        for (var k = 0; k < FILL_STEPS; k = k + 1) {
            let at = uv + dir * far;
            if (!in_frame(at)) {
                break;
            }
            if (subject_at(at) < 0.02) {
                let weight = 1.0 / (far * far);
                sum = sum + fetch(at) * weight;
                total = total + weight;
                break;
            }
            far = far * 1.7;
        }
    }
    return sum / max(total, 0.0001);
}

// progress, reverse, angle, drift | grain, fill, seed, colour
//
// `other` is the dust map. A pixel looks back along the flow for what the
// front let go of at each age, so a grain is carried on smoothly from
// frame to frame.
fn subject_dust(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = clamp(mix(fx.a.x, 1.0 - fx.a.x, step(0.5, fx.a.y)), 0.0, 1.0);
    if (progress <= 0.0 || !has_subject() || !in_frame(uv)) {
        return c;
    }
    let go = progress * (1.06 + DUST_LIFE) - 0.03;
    let axis = short_uv();
    let a = radians(fx.a.z);
    let way = vec2<f32>(cos(a), sin(a));
    let here = textureSampleLevel(other, linear_sampler, dust_place(uv, 0.0), 0.0);

    // The subject's soft rim goes with it, or it would leave its outline.
    var body = subject_at(uv);
    let one = 1.5 / fx.size;
    body = max(body, max(
        max(subject_at(uv + vec2<f32>(one.x, 0.0)), subject_at(uv - vec2<f32>(one.x, 0.0))),
        max(subject_at(uv + vec2<f32>(0.0, one.y)), subject_at(uv - vec2<f32>(0.0, one.y))),
    ));
    let gone = body * smoothstep(here.b - 0.02, here.b + 0.02, go);
    var left = c;
    if (gone > 0.0) {
        let behind = textureSampleLevel(other, linear_sampler, dust_place(uv, 1.0), 0.0) * fx.b.y;
        left = mix(c, behind, gone);
    }

    let apart = DUST_LIFE / f32(DUST_STEPS);
    let ahead = fract(go / apart);
    let size = max(0.0036 * fx.b.x, 1.5 / min(fx.size.x, fx.size.y));
    let tint = emitter_colour(fx.b.w);
    var dust = vec3<f32>(0.0);
    for (var k = 0; k < DUST_STEPS; k = k + 1) {
        let age = (f32(k) + ahead) * apart;
        let old = age / DUST_LIFE;
        let carried = (way * 0.8 + here.rg * 2.6) * fx.a.w * old;
        let at = uv - carried * axis;
        let was = textureSampleLevel(other, linear_sampler, dust_place(at, 0.0), 0.0);
        // Let go of this long ago, to the nearest step.
        let born = 1.0 - abs(go - was.b - age) / (apart * 1.5);
        if (born <= 0.0 || !in_frame(at)) {
            continue;
        }
        let body_there = subject_at(at);
        if (body_there <= 0.01) {
            continue;
        }
        // A grain is a dot in a cell of the subject it came from; the
        // older the dust, the fewer are left.
        let p = from_middle(at) / size;
        let cell = floor(p);
        let lot = hash22(cell + vec2<f32>(fx.b.z, 0.0));
        let dot_there = 1.0 - smoothstep(0.25, 0.55, length(p - cell - vec2<f32>(0.5)));
        let grain = dot_there * step(lot.x, 0.7 * (1.0 - 0.8 * old));
        let line = thread(was.a, 14.0);
        let own = fetch(at).rgb;
        dust = dust + (own * grain + tint * (1.3 * grain * lot.y + 0.75 * line * (0.4 + grain)))
            * born * body_there * (1.0 - old * old) * smoothstep(0.0, 0.05, go);
    }
    return glowed(left, dust);
}
