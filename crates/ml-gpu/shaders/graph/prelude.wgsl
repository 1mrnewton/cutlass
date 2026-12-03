// Shared by every graph shader: the flat index of a one-sided dispatch
// spread over two sides, and the activations.

const SPREAD: u32 = 16776960u; // 65535 * 256

fn flat(id: vec3<u32>) -> u32 {
    return id.x + id.y * SPREAD;
}

// The CPU's erf (Abramowitz and Stegun 7.1.26).
fn erf_of(x: f32) -> f32 {
    let t = 1.0 / fma(0.3275911, abs(x), 1.0);
    var q = 1.0614054;
    q = fma(q, t, -1.453152);
    q = fma(q, t, 1.4214137);
    q = fma(q, t, -0.28449674);
    q = fma(q, t, 0.2548296);
    let v = fma(-q * t, exp(-x * x), 1.0);
    return select(v, -v, x < 0.0);
}

fn sigmoid_of(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -88.0, 88.0)));
}

// The kinds are numbered as graph.rs numbers them.
fn activate(x: f32, kind: u32, a: f32, b: f32, slope: f32) -> f32 {
    switch kind {
        case 1u: { return max(x, 0.0); }
        case 2u: { return min(max(x, a), b); }
        case 3u: { return select(x, x * a, x < 0.0); }
        case 4u: { return select(x, x * slope, x < 0.0); }
        case 5u: { return 0.5 * x * (1.0 + erf_of(x * 0.70710678)); }
        case 6u: { return sigmoid_of(x); }
        case 7u: { return x * sigmoid_of(x); }
        case 8u: { return tanh(clamp(x, -15.0, 15.0)); }
        case 9u: { return x * clamp(x + 3.0, 0.0, 6.0) / 6.0; }
        case 10u: { return clamp(fma(a, x, b), 0.0, 1.0); }
        case 11u: { return fma(a, x, b); }
        default: { return x; }
    }
}
