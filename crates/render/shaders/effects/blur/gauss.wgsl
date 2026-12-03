// A Gaussian along one direction (`fx.code.y` 0 across, 1 down) of
// `fx.a.x` texels of the picture read, which is the size of the one
// written. Two texels a fetch: a pair of weights is one bilinear sample
// placed between them by their ratio.
fn gauss(uv: vec2<f32>) -> vec4<f32> {
    let sigma = fx.a.x;
    if (sigma < 0.2) {
        return fetch(uv);
    }
    var direction = vec2<f32>(1.0 / fx.size.x, 0.0);
    if (fx.code.y == 1u) {
        direction = vec2<f32>(0.0, 1.0 / fx.size.y);
    }
    let reach = min(i32(ceil(sigma * 3.0)), 24);
    let spread = 2.0 * sigma * sigma;
    var sum = fetch(uv);
    var total = 1.0;
    for (var k = 1; k <= reach; k = k + 2) {
        let near = f32(k);
        let wa = exp(-near * near / spread);
        let wb = select(0.0, exp(-(near + 1.0) * (near + 1.0) / spread), k + 1 <= reach);
        let pair = wa + wb;
        let offset = direction * (near + wb / pair);
        sum = sum + (fetch(uv + offset) + fetch(uv - offset)) * pair;
        total = total + 2.0 * pair;
    }
    return sum / total;
}
