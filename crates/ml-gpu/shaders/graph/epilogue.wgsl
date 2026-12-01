// A convolution's finish: bias, scale, residual, then the activation,
// read from `extra` (bias, then scale, then PReLU slopes, `out_c` each)
// as `p.flags` says. Each shader that uses it declares `extra`,
// `residual` and `p` with `flags`, `out_c`, `act`, `act_a` and `act_b`.

fn finish(sum: f32, channel: u32, at: u32) -> f32 {
    var v = sum;
    if ((p.flags & 1u) != 0u) {
        v += extra[channel];
    }
    if ((p.flags & 2u) != 0u) {
        v *= extra[p.out_c + channel];
    }
    if ((p.flags & 8u) != 0u) {
        v += f32(residual[at]);
    }
    var slope = 0.0;
    if ((p.flags & 4u) != 0u) {
        slope = extra[2u * p.out_c + channel];
    }
    return activate(v, p.act, p.act_a, p.act_b, slope);
}
