// How much of the light a shiny surface sends back, whatever it is made of:
// across, how squarely it is seen; down, how rough it is. Red is the part
// that takes the metal's colour, green the part that is added near the edge,
// where every surface mirrors. A microfacet surface of the GGX kind with
// Smith's shadowing and Schlick's edge.

const PI = 3.14159265;
const GOLDEN = 2.39996323;
const SIDE = 64.0;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    // The first and last texels are at 0 and 1.
    let at = floor(position.xy) / (SIDE - 1.0);
    let seen = max(at.x, 1e-3);
    let rough = max(at.y, 0.02);
    let square = rough * rough * rough * rough;
    let view = vec3<f32>(sqrt(1.0 - seen * seen), 0.0, seen);
    let count = 1024u;
    var own = 0.0;
    var edge = 0.0;
    for (var index = 0u; index < count; index++) {
        let part = (f32(index) + 0.5) / f32(count);
        let turn = f32(index) * GOLDEN;
        let up2 = (1.0 - part) / (1.0 + (square - 1.0) * part);
        let up = sqrt(up2);
        let out = sqrt(max(1.0 - up2, 0.0));
        let facet = vec3<f32>(out * cos(turn), out * sin(turn), up);
        let meets = dot(view, facet);
        let falls = 2.0 * meets * up - seen;
        if falls > 0.0 && meets > 0.0 {
            let a = falls * sqrt(square + (1.0 - square) * seen * seen);
            let b = seen * sqrt(square + (1.0 - square) * falls * falls);
            let open = 2.0 * falls * seen / (a + b);
            let share = open * meets / (up * seen);
            let grazing = pow(1.0 - meets, 5.0);
            own += (1.0 - grazing) * share;
            edge += grazing * share;
        }
    }
    return vec4<f32>(own / f32(count), edge / f32(count), 0.0, 1.0);
}
