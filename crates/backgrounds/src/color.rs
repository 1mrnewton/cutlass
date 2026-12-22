//! Colours are mixed in Oklab, so a blend from blue to yellow does not pass
//! through grey. The constants are the shader's, digit for digit.

#![allow(clippy::excessive_precision, clippy::unreadable_literal)]

use crate::math::{Vec3, max, v3};

fn lin1(c: f32) -> f32 {
    let k = max(c, 0.0);
    if k <= 0.04045 {
        k / 12.92
    } else {
        ((k + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb1(c: f32) -> f32 {
    let k = max(c, 0.0);
    if k <= 0.0031308 {
        k * 12.92
    } else {
        1.055 * k.powf(1.0 / 2.4) - 0.055
    }
}

pub(crate) fn to_lin(c: Vec3) -> Vec3 {
    c.map(lin1)
}

pub(crate) fn to_srgb(c: Vec3) -> Vec3 {
    c.map(srgb1)
}

pub(crate) fn oklab(c: Vec3) -> Vec3 {
    let l = to_lin(c);
    let lms = v3(
        0.4122214708 * l.x + 0.5363325363 * l.y + 0.0514459929 * l.z,
        0.2119034982 * l.x + 0.6806995451 * l.y + 0.1073969566 * l.z,
        0.0883024619 * l.x + 0.2817188376 * l.y + 0.6299787005 * l.z,
    );
    let s = lms.map(|v| max(v, 0.0).powf(1.0 / 3.0));
    v3(
        0.2104542553 * s.x + 0.7936177850 * s.y - 0.0040720468 * s.z,
        1.9779984951 * s.x - 2.4285922050 * s.y + 0.4505937099 * s.z,
        0.0259040371 * s.x + 0.7827717662 * s.y - 0.8086757660 * s.z,
    )
}

pub(crate) fn from_oklab(c: Vec3) -> Vec3 {
    let l_ = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z;
    let m_ = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z;
    let s_ = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    to_srgb(v3(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ))
}
