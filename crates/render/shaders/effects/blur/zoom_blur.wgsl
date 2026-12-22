// amount, x, y, clear | fringe
fn zoom_blur(uv: vec2<f32>) -> vec4<f32> {
    if (fx.a.w > 0.0 || fx.b.x > 0.0) {
        return zoom_rush(uv);
    }
    let centre = vec2<f32>(0.5) + fx.a.yz;
    let toward = (centre - uv) * fx.a.x;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 32; k = k + 1) {
        sum = sum + fetch(uv + toward * (f32(k) / 31.0));
    }
    return sum / 32.0;
}

// The same smear, growing from a sharp circle round the point, with red
// taken from further out and blue from further in.
fn zoom_rush(uv: vec2<f32>) -> vec4<f32> {
    let inward = vec2<f32>(0.5) + fx.a.yz - uv;
    var rush = 1.0;
    if (fx.a.w > 0.0) {
        rush = smoothstep(fx.a.w, fx.a.w * 4.0, length(from_point(uv, fx.a.yz)));
    }
    let toward = inward * fx.a.x * rush;
    let split = inward * fx.b.x * rush;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 32; k = k + 1) {
        let at = uv + toward * (f32(k) / 31.0);
        let middle = fetch(at);
        if (fx.b.x <= 0.0) {
            sum = sum + middle;
        } else {
            sum = sum + vec4<f32>(fetch(at - split).r, middle.g, fetch(at + split).b, middle.a);
        }
    }
    return sum / 32.0;
}
