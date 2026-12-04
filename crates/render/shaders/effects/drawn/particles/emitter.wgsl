// amount, time, seed, x | y, count, every, speed | aim, fan, gravity, drag
// | life, size, grow, shape | from, to, spin, fade

// A colour packed as 0xRRGGBB in a whole number. Rounded, not raised by a
// half: past 2^23 a float holds no halves, and white plus a half is 2^24.
fn emitter_colour(packed: f32) -> vec3<f32> {
    let c = u32(clamp(round(packed), 0.0, 16777215.0));
    return vec3<f32>(f32((c >> 16u) & 255u), f32((c >> 8u) & 255u), f32(c & 255u)) / 255.0;
}

// Where a particle thrown at `v0` is after `age` seconds: the air slows
// it, gravity pulls it down.
fn emitter_flight(v0: vec2<f32>, age: f32, drag: f32, gravity: f32) -> vec2<f32> {
    var k = age;
    if (drag > 0.0001) {
        k = (1.0 - exp(-drag * age)) / drag;
    }
    return v0 * k + vec2<f32>(0.0, gravity) * age * age * 0.5;
}

// How much of a pixel `inside` shorter sides inside an edge covers.
fn emitter_cover(inside: f32, pixel: f32) -> f32 {
    return clamp(inside / pixel + 0.5, 0.0, 1.0);
}

fn emitter(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let amount = clamp(fx.a.x, 0.0, 1.0);
    let kind = floor(fx.d.w + 0.5);
    if (amount <= 0.0) {
        if (kind >= 4.0) {
            return vec4<f32>(0.0);
        }
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let shape = frame_shape();
    let origin = vec2<f32>(fx.a.w, fx.b.x);
    // Shorter sides from where they are thrown, y down.
    let p = (uv - origin) * shape;
    let n = i32(clamp(fx.b.y, 1.0, 300.0));
    let every = fx.b.z;
    let speed = fx.b.w;
    let life = max(fx.d.x, 0.05);
    let size = max(fx.d.y, 0.0);
    let born_colour = emitter_colour(fx.e.x);
    let dying_colour = emitter_colour(fx.e.y);
    let fade = clamp(fx.e.w, 0.0, 1.0);
    let pixel = 1.0 / max(min(fx.size.x, fx.size.y), 1.0);
    var out = vec4<f32>(0.0);
    // A burst that lives longer than the time to the next one is still
    // flying: the last two are drawn.
    var bursts = 1;
    if (every > 0.0) {
        bursts = 2;
    }
    for (var b = 0; b < bursts; b = b + 1) {
        var burst = 0.0;
        var since = t;
        if (every > 0.0) {
            burst = floor(t / every) - f32(b);
            if (burst < 0.0) {
                continue;
            }
            since = t - burst * every;
        }
        for (var i = 0; i < n; i = i + 1) {
            let fi = f32(i);
            var generation = burst;
            var age = since;
            if (every <= 0.0) {
                // A steady stream: each of the n is thrown again every
                // `life` seconds, the first throws spread over the first.
                let born = fi * life / f32(n);
                if (t < born) {
                    continue;
                }
                let cycles = (t - born) / life;
                generation = floor(cycles);
                age = (cycles - generation) * life;
            }
            let h = hash22(vec2<f32>(fi * 3.1 + 1.0, seed * 7.3 + generation * 13.0));
            let h2 = hash22(vec2<f32>(fi * 5.7 + 9.0, seed * 2.9 + generation * 5.0));
            let lives = life * (0.6 + 0.4 * h2.x);
            if (every > 0.0) {
                age = since - h2.y * 0.05;
            }
            if (age < 0.0 || age > lives) {
                continue;
            }
            let a = (fx.c.x + (h.x - 0.5) * fx.c.y) * TAU;
            let v0 = vec2<f32>(cos(a), sin(a)) * speed * (0.4 + 0.6 * h.y);
            let at = emitter_flight(v0, age, fx.c.w, fx.c.z);
            let share = age / lives;
            let r = size * mix(1.0, max(fx.d.z, 0.0), share);
            if (r <= 0.0) {
                continue;
            }
            let d = p - at;
            var alpha = amount;
            if (fade > 0.0) {
                alpha = alpha * clamp((1.0 - share) / fade, 0.0, 1.0);
            }
            let colour = mix(born_colour, dying_colour, share);
            // Turning one way or the other, from a random start.
            var way = 1.0;
            if (h2.x < 0.5) {
                way = -1.0;
            }
            let angle = (h.y + way * fx.e.z * age) * TAU;
            var paint = vec4<f32>(0.0);
            if (kind < 0.5) {
                if (dot(d, d) > (r + 2.0 * pixel) * (r + 2.0 * pixel)) {
                    continue;
                }
                let cover = emitter_cover(r - length(d), pixel) * alpha;
                paint = vec4<f32>(colour * cover, cover);
            } else if (kind < 1.5) {
                let tail = emitter_flight(v0, max(age - 0.06, 0.0), fx.c.w, fx.c.z);
                let seg = at - tail;
                let along = clamp(dot(p - tail, seg) / max(dot(seg, seg), 0.0000001), 0.0, 1.0);
                let off = length(p - tail - seg * along);
                if (off > r + 2.0 * pixel) {
                    continue;
                }
                let cover = emitter_cover(r - off, pixel) * alpha * (0.35 + 0.65 * along);
                paint = vec4<f32>(colour * cover, cover);
            } else if (kind < 2.5) {
                if (dot(d, d) > (1.5 * r + 2.0 * pixel) * (1.5 * r + 2.0 * pixel)) {
                    continue;
                }
                // A paper rectangle twice as long as wide, spinning and
                // tumbling so it narrows and widens.
                let cs = cos(angle);
                let sn = sin(angle);
                var l = vec2<f32>(cs * d.x + sn * d.y, -sn * d.x + cs * d.y);
                let tumble = max(abs(cos((h2.y + fx.e.z * age * 1.3) * TAU)), 0.15);
                l.x = l.x / tumble;
                let cover = emitter_cover(r - abs(l.x), pixel)
                    * emitter_cover(0.5 * r - abs(l.y), pixel) * alpha;
                paint = vec4<f32>(colour * cover, cover);
            } else {
                // A copy of the picture's square `size` out each way round
                // the point, at its own size, turned, tinted by its colour.
                let scale = r / max(size, 0.000001);
                if (abs(d.x) > 1.5 * r + 2.0 * pixel || abs(d.y) > 1.5 * r + 2.0 * pixel) {
                    continue;
                }
                let cs = cos(fx.e.z * way * age * TAU);
                let sn = sin(fx.e.z * way * age * TAU);
                let l = vec2<f32>(cs * d.x + sn * d.y, -sn * d.x + cs * d.y) / max(scale, 0.000001);
                if (abs(l.x) > size || abs(l.y) > size) {
                    continue;
                }
                let copy = fetch(origin + l / shape);
                paint = vec4<f32>(copy.rgb * colour, copy.a) * alpha;
            }
            out = paint + out * (1.0 - paint.a);
        }
    }
    if (kind >= 3.5) {
        return out;
    }
    return out + c * (1.0 - out.a);
}
