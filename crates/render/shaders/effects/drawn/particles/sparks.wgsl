// Where a spark thrown at `v0` is after `age` seconds: air slows it,
// gravity pulls it.
fn spark_flight(v0: vec2<f32>, age: f32, drag: f32, gravity: f32) -> vec2<f32> {
    let k = (1.0 - exp(-drag * age)) / drag;
    return v0 * k + vec2<f32>(0.0, 0.9 * gravity) * age * age * 0.5;
}

// amount, time, seed, x | y, count, speed, gravity | life, aim, fan, every
// | hue
fn sparks(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let speed = fx.b.z;
    let gravity = fx.b.w;
    let life = fx.c.x;
    let every = fx.c.w;
    let p = (uv - vec2<f32>(fx.a.w, fx.b.x)) * frame_shape();
    var burst = 0.0;
    var since = t;
    if (every > 0.0) {
        burst = floor(t / every);
        since = t - burst * every;
    }
    var light = vec3<f32>(0.0);
    let n = i32(clamp(fx.b.y, 1.0, 120.0));
    for (var i = 0; i < n; i = i + 1) {
        let fi = f32(i);
        let h = hash22(vec2<f32>(fi * 3.1 + 1.0, seed * 7.3 + burst * 13.0));
        let h2 = hash22(vec2<f32>(fi * 5.7 + 9.0, seed * 2.9 + burst * 5.0));
        let lives = life * (0.35 + 0.65 * h2.x);
        let age = since - h2.y * 0.08;
        if (age < 0.0 || age > lives) {
            continue;
        }
        let a = (fx.c.y + (h.x - 0.5) * fx.c.z) * TAU;
        let v0 = vec2<f32>(cos(a), sin(a)) * speed * (0.35 + 1.1 * h.y * h.y);
        let drag = 0.9 + 1.2 * h2.x;
        let head = spark_flight(v0, age, drag, gravity);
        let tail = spark_flight(v0, max(age - 0.06, 0.0), drag, gravity);
        // How far this pixel is from the streak between tail and head.
        let seg = head - tail;
        let along = clamp(dot(p - tail, seg) / max(dot(seg, seg), 0.000001), 0.0, 1.0);
        let d = length(p - tail - seg * along);
        let left = 1.0 - age / lives;
        let glow = exp(-d * d / (0.0000035 + 0.000004 * h2.y)) * (0.35 + 0.65 * along);
        // Hot at first, then cooling from white through yellow to red.
        let heat = turned_hue(
            mix(vec3<f32>(1.0, 0.25, 0.04), vec3<f32>(1.0, 0.85, 0.6), smoothstep(0.15, 0.7, left)),
            fx.d.x,
        );
        light = light + heat * glow * smoothstep(0.0, 0.25, left) * 1.6;
    }
    // The flash at the point of the burst.
    let flash = exp(-since * 14.0) * exp(-dot(p, p) / 0.0015);
    light = light + turned_hue(vec3<f32>(1.0, 0.8, 0.5), fx.d.x) * flash;
    return screened(c, light * fx.a.x);
}
