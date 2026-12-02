fn kernel(uv: vec2<f32>) -> vec4<f32> {
    switch (fx.code.x) {
        case 0u: { return transform(uv); }
        case 1u: { return rgb_split(uv); }
        case 2u: { return slices(uv); }
        // 3, the blur, is drawn by its plan: GAUSS, HALVE and SMOOTH_UP.
        case 4u: { return grade(uv); }
        case 5u: { return flash(uv); }
        case 6u: { return vignette(uv); }
        case 7u: { return noise(uv); }
        case 8u: { return scanlines(uv); }
        case 9u: { return mirror(uv); }
        case 10u: { return pixelate(uv); }
        case 11u: { return invert(uv); }
        case 12u: { return zoom_blur(uv); }
        case 13u: { return motion_blur(uv); }
        case 14u: { return swirl(uv); }
        case 15u: { return ripple(uv); }
        case 16u: { return bulge(uv); }
        // 17, the glow, is drawn by its plan: GLOW_BRIGHT, HALVE, GLOW_UP
        // and GLOW_ADD.
        case 18u: { return light_leak(uv); }
        case 19u: { return hue(uv); }
        case 20u: { return tile(uv); }
        case 21u: { return posterize(uv); }
        case 22u: { return edges(uv); }
        case 23u: { return gradient_map(uv); }
        case 24u: { return grid(uv); }
        case 25u: { return spotlight(uv); }
        case 26u: { return reveal(uv); }
        case 27u: { return stretch(uv); }
        case 28u: { return dust(uv); }
        case 29u: { return kaleido(uv); }
        case 30u: { return fringe(uv); }
        case 31u: { return halftone(uv); }
        case 32u: { return prints(uv); }
        case 33u: { return blocks(uv); }
        case 34u: { return rays(uv); }
        case 35u: { return focus(uv); }
        case 36u: { return place(uv); }
        case 37u: { return blend(uv); }
        case 38u: { return leak(uv); }
        case 39u: { return burn(uv); }
        case 40u: { return bokeh(uv); }
        case 41u: { return flare(uv); }
        case 42u: { return motes(uv); }
        case 43u: { return embers(uv); }
        case 44u: { return snow(uv); }
        case 45u: { return rain(uv); }
        case 46u: { return sparks(uv); }
        case 47u: { return fog(uv); }
        case 48u: { return smoke(uv); }
        case 49u: { return film_grain(uv); }
        case 50u: { return film_damage(uv); }
        case 51u: { return grime(uv); }
        case 52u: { return flicker(uv); }
        case 53u: { return tape(uv); }
        case 54u: { return band_tear(uv); }
        case 55u: { return paper(uv); }
        case 56u: { return crumple(uv); }
        case 57u: { return burn_away(uv); }
        case 58u: { return subject_outline(uv); }
        case 59u: { return subject_aura(uv); }
        case 60u: { return subject_flames(uv); }
        case 61u: { return subject_sparks(uv); }
        case 62u: { return subject_echo(uv); }
        case 63u: { return fractal_noise(uv); }
        case 64u: { return displace(uv); }
        case 100u: { return gauss(uv); }
        case 101u: { return halve(uv); }
        case 102u: { return smooth_up(uv); }
        case 103u: { return glow_bright(uv); }
        case 104u: { return glow_up(uv); }
        case 105u: { return glow_add(uv); }
        default: { return fetch(uv); }
    }
}
