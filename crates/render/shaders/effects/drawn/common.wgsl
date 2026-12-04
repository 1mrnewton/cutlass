// The frame's sides in shorter sides: 1 for the shorter, more for the
// longer.
fn frame_shape() -> vec2<f32> {
    return fx.size / min(fx.size.x, fx.size.y);
}

// `uv` from the middle of the frame, in shorter sides.
fn from_middle(uv: vec2<f32>) -> vec2<f32> {
    return (uv - vec2<f32>(0.5)) * frame_shape();
}

// How far the frame's edge is from the middle, going along `dir`.
fn edge_reach(dir: vec2<f32>) -> f32 {
    let shape = frame_shape();
    return min(0.5 * shape.x / max(abs(dir.x), 0.001), 0.5 * shape.y / max(abs(dir.y), 0.001));
}

// The film frame a time falls in: marks that are new on every frame
// change this often.
fn film_frame(time: f32) -> f32 {
    return floor(time * 24.0 + 0.5);
}

// A pinch of noise, so soft dark light does not turn into steps.
fn dither(uv: vec2<f32>, time: f32) -> f32 {
    return (hash13(vec3<f32>(uv * fx.size, film_frame(time))) - 0.5) / 200.0;
}

// Light laid over the picture: it only ever brightens.
fn screened(c: vec4<f32>, light: vec3<f32>) -> vec4<f32> {
    let lit = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    return premultiplied(vec3<f32>(1.0) - (vec3<f32>(1.0) - straight(c)) * (vec3<f32>(1.0) - lit), c.a);
}

// Shade laid over the picture: it only ever darkens.
fn multiplied(c: vec4<f32>, shade: vec3<f32>) -> vec4<f32> {
    return premultiplied(straight(c) * clamp(shade, vec3<f32>(0.0), vec3<f32>(1.0)), c.a);
}

// Grey laid over the picture: lighter than mid grey lifts it, darker
// pulls it down, and pure black and white are left alone.
fn overlaid(c: vec4<f32>, grey: vec3<f32>) -> vec4<f32> {
    let base = straight(c);
    let low = 2.0 * base * grey;
    let high = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - base) * (vec3<f32>(1.0) - grey);
    return premultiplied(select(high, low, base < vec3<f32>(0.5)), c.a);
}

// The way light comes in from: `side` in turns (0 right, 0.25 bottom,
// 0.5 left, 0.75 top), or picked by the seed when it is under 0.
fn side_way(side: f32, seed: f32, salt: f32) -> vec2<f32> {
    var part = side;
    if (side < 0.0) {
        part = hash12(vec2<f32>(seed * 3.7, salt));
    }
    return vec2<f32>(cos(part * TAU), sin(part * TAU));
}

// `rgb` turned `degrees` round the colour wheel about the grey axis,
// keeping its brightness, as the hue block turns a picture.
fn turned_hue(rgb: vec3<f32>, degrees: f32) -> vec3<f32> {
    if (degrees == 0.0) {
        return rgb;
    }
    let turn = radians(degrees);
    let k = vec3<f32>(0.57735);
    let cs = cos(turn);
    return rgb * cs + cross(k, rgb) * sin(turn) + k * dot(k, rgb) * (1.0 - cs);
}
