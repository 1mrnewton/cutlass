
const TAU: f32 = 6.2831853;
const PI: f32 = 3.1415927;

// A random number 0..1 for a point.
fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// A random number 0..1 for a point in space, or a point and a time.
fn hash13(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 = p3 + dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

// Two random numbers 0..1 for a point.
fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

// Smooth random hills 0..1, one hill a unit.
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash12(i);
    let b = hash12(i + vec2<f32>(1.0, 0.0));
    let c = hash12(i + vec2<f32>(0.0, 1.0));
    let d = hash12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// The same hills in three dimensions: with time as the third, they boil.
fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let n000 = hash13(i);
    let n100 = hash13(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash13(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash13(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash13(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash13(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash13(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash13(i + vec3<f32>(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z,
    );
}

// Clouds 0..1: hills on hills, each layer half the size and strength.
fn fbm(at: vec2<f32>, layers: i32) -> f32 {
    var p = at;
    var sum = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var i = 0; i < layers; i = i + 1) {
        sum = sum + amp * vnoise(p);
        total = total + amp;
        p = p * 2.03 + vec2<f32>(17.1, 9.7);
        amp = amp * 0.5;
    }
    return sum / total;
}

// Clouds that change with time, the third number.
fn fbm3(at: vec3<f32>, layers: i32) -> f32 {
    var p = at;
    var sum = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var i = 0; i < layers; i = i + 1) {
        sum = sum + amp * vnoise3(p);
        total = total + amp;
        p = p * 2.03 + vec3<f32>(17.1, 9.7, 3.3);
        amp = amp * 0.5;
    }
    return sum / total;
}

// A point turned by an angle.
fn turn(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

// Fractal noise 0..1 at `p`, `z` its third number (time, so it boils in
// place), with `layers` of finer shapes, of a `kind`: 0 soft clouds, 1
// turbulent creases, 2 thin bright ridges, 3 clouds pushed through
// themselves. Each kind is spread to fill most of 0..1.
fn fractal(p: vec2<f32>, z: f32, layers: i32, kind: u32) -> f32 {
    let count = clamp(layers, 1, 8);
    if (kind == 0u) {
        return spread_grey(fbm3(vec3<f32>(p, z), count), 2.2);
    }
    if (kind == 3u) {
        let q = vec2<f32>(
            fbm3(vec3<f32>(p, z), count),
            fbm3(vec3<f32>(p + vec2<f32>(5.2, 1.3), z + 2.7), count),
        );
        let w = fbm3(vec3<f32>(p + 3.0 * (q - vec2<f32>(0.5)), z), count);
        return spread_grey(w, 2.4);
    }
    // Creases need noise that crosses its middle on curves, not on the
    // grid value noise is built on: gradient noise, each layer turned.
    var at = vec3<f32>(p, z);
    var sum = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var i = 0; i < count; i = i + 1) {
        let g = abs(gnoise3(at));
        var v = clamp(g * 1.8, 0.0, 1.0);
        if (kind == 2u) {
            // Bright only close to where the noise crosses its middle.
            // |g| is under 0.08 on about a third of the plane.
            let r = 1.0 - clamp(g * 12.0, 0.0, 1.0);
            v = r * r;
        }
        sum = sum + amp * v;
        total = total + amp;
        at = vec3<f32>(turn(at.xy, 0.62) * 2.03 + vec2<f32>(17.1, 9.7), at.z * 2.03 + 3.3);
        amp = amp * 0.5;
    }
    let v = sum / total;
    if (kind == 2u) {
        return clamp(v * 2.2, 0.0, 1.0);
    }
    return clamp(v * 1.9 - 0.1, 0.0, 1.0);
}

// Three random numbers -1..1 for a point in space: a direction.
fn hash33(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx) * 2.0 - vec3<f32>(1.0);
}

// Gradient noise about -1..1 in three dimensions: a random slope at each
// whole point, blended smoothly. It is 0 on the grid points but crosses 0
// on curves between them, so its creases are not square.
fn gnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let c000 = dot(hash33(i), f);
    let c100 = dot(hash33(i + vec3<f32>(1.0, 0.0, 0.0)), f - vec3<f32>(1.0, 0.0, 0.0));
    let c010 = dot(hash33(i + vec3<f32>(0.0, 1.0, 0.0)), f - vec3<f32>(0.0, 1.0, 0.0));
    let c110 = dot(hash33(i + vec3<f32>(1.0, 1.0, 0.0)), f - vec3<f32>(1.0, 1.0, 0.0));
    let c001 = dot(hash33(i + vec3<f32>(0.0, 0.0, 1.0)), f - vec3<f32>(0.0, 0.0, 1.0));
    let c101 = dot(hash33(i + vec3<f32>(1.0, 0.0, 1.0)), f - vec3<f32>(1.0, 0.0, 1.0));
    let c011 = dot(hash33(i + vec3<f32>(0.0, 1.0, 1.0)), f - vec3<f32>(0.0, 1.0, 1.0));
    let c111 = dot(hash33(i + vec3<f32>(1.0, 1.0, 1.0)), f - vec3<f32>(1.0, 1.0, 1.0));
    return mix(
        mix(mix(c000, c100, u.x), mix(c010, c110, u.x), u.y),
        mix(mix(c001, c101, u.x), mix(c011, c111, u.x), u.y),
        u.z,
    );
}

// `v` pulled out from mid grey by `gain`, kept in 0..1: clouds sit in a
// narrow band about the middle until spread.
fn spread_grey(v: f32, gain: f32) -> f32 {
    return clamp((v - 0.5) * gain + 0.5, 0.0, 1.0);
}
