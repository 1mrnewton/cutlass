// Group norm's statistics from group_parts.wgsl's parts: an invocation
// for each image's group joins its parts' counts, means and summed
// squares (Chan, Golub and LeVeque's pairwise update), and gives `stats`
// the mean and 1 / sqrt(variance + eps), as group_stats.wgsl does.

struct Params {
    count: u32,
    chunks: u32,
    eps: f32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> parts: array<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= p.count) {
        return;
    }
    var count = 0.0;
    var mean = 0.0;
    var squares = 0.0;
    for (var c = 0u; c < p.chunks; c++) {
        let part = (at * p.chunks + c) * 3u;
        let n = parts[part];
        if (n > 0.0) {
            let delta = parts[part + 1u] - mean;
            let total = count + n;
            mean += delta * n / total;
            squares += parts[part + 2u] + delta * delta * count * n / total;
            count = total;
        }
    }
    stats[at * 2u] = mean;
    stats[at * 2u + 1u] = inverseSqrt(squares / max(count, 1.0) + p.eps);
}
