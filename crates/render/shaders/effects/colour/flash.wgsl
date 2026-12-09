// a: amount, red, green, blue. b: cover. With cover 1 see-through parts
// are mixed toward the colour too; with 0 only what is drawn is coloured
// and its alpha kept.
fn flash(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let covered = mix(c, vec4<f32>(fx.a.yzw, 1.0), fx.a.x);
    let kept = premultiplied(mix(straight(c), fx.a.yzw, fx.a.x), c.a);
    return mix(kept, covered, fx.b.x);
}
