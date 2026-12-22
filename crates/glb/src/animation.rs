//! Animations as data: what moves, and its values over time.

use std::collections::HashMap;

use serde_json::Value;

use crate::accessor::{Accessor, Component};
use crate::document::Document;
use crate::limits::{Cap, Limits};
use crate::{Animation, Channel, GlbError, Interpolation, Local, Node, Target, Track, json};

/// Letters of an animation's name kept for the picker.
const NAME: usize = 128;

pub(crate) fn read(
    document: &Document<'_>,
    nodes: &[Node],
    places: &[usize],
    limits: &Limits,
) -> Result<Vec<Animation>, GlbError> {
    let items = json::list(&document.root, "animations")?;
    Cap::Animations.hold(items.len(), limits.animations)?;
    let mut keys = 0;
    items
        .iter()
        .map(|item| animation(document, item, nodes, places, limits, &mut keys))
        .collect()
}

fn animation(
    document: &Document<'_>,
    item: &Value,
    nodes: &[Node],
    places: &[usize],
    limits: &Limits,
    keys: &mut usize,
) -> Result<Animation, GlbError> {
    let samplers = json::list(item, "samplers")?;
    let mut out = Animation {
        name: json::shown(json::text(item, "name")?.unwrap_or(""), NAME),
        seconds: 0.0,
        tracks: Vec::new(),
        channels: Vec::new(),
    };
    // One sampler may serve several channels.
    let mut read: HashMap<(usize, usize), usize> = HashMap::new();
    for channel in json::list(item, "channels")? {
        let aim = channel.get("target").ok_or(GlbError::Field("target"))?;
        let target = match json::text(aim, "path")? {
            Some("translation") => Target::Translation,
            Some("rotation") => Target::Rotation,
            Some("scale") => Target::Scale,
            Some("weights") => Target::Weights,
            // An extension's own kind of target.
            Some(_) => continue,
            None => return Err(GlbError::Field("path")),
        };
        let Some(node) = json::whole(aim, "node")? else {
            continue;
        };
        let node = *places.get(node).ok_or(GlbError::Field("node"))?;
        let width = match target {
            Target::Translation | Target::Scale => 3,
            Target::Rotation => 4,
            Target::Weights => nodes[node].weights.len(),
        };
        // Nothing to move: no morph targets, or a node placed by a matrix,
        // which the format does not let an animation touch.
        let fixed = matches!(nodes[node].local, Local::Matrix(_)) && target != Target::Weights;
        if width == 0 || fixed {
            continue;
        }
        let sampler = json::whole(channel, "sampler")?.ok_or(GlbError::Field("sampler"))?;
        let track = match read.get(&(sampler, width)) {
            Some(track) => *track,
            None => {
                let item = samplers.get(sampler).ok_or(GlbError::Field("sampler"))?;
                let track = track(document, item, target, width, limits, keys)?;
                out.seconds = track.times.last().map_or(0.0, |last| last.max(out.seconds));
                out.tracks.push(track);
                read.insert((sampler, width), out.tracks.len() - 1);
                out.tracks.len() - 1
            }
        };
        out.channels.push(Channel {
            node,
            target,
            track,
        });
    }
    Ok(out)
}

fn track(
    document: &Document<'_>,
    item: &Value,
    target: Target,
    width: usize,
    limits: &Limits,
    keys: &mut usize,
) -> Result<Track, GlbError> {
    let interpolation = match json::text(item, "interpolation")? {
        None | Some("LINEAR") => Interpolation::Linear,
        Some("STEP") => Interpolation::Step,
        Some("CUBICSPLINE") => Interpolation::Cubic,
        Some(_) => return Err(GlbError::Field("interpolation")),
    };
    let open = |key: &'static str| -> Result<Accessor<'_>, GlbError> {
        let index = json::whole(item, key)?.ok_or(GlbError::Field(key))?;
        let accessor = Accessor::open(document, index)?;
        // Without bytes of its own a short file could claim any number of
        // keys.
        if !accessor.has_base() || accessor.component == Component::U32 {
            return Err(GlbError::Field(key));
        }
        Ok(accessor)
    };
    let (input, output) = (open("input")?, open("output")?);
    // Weights are written one number an element, the rest whole.
    let each = if target == Target::Weights { 1 } else { width };
    let values = if interpolation == Interpolation::Cubic {
        3
    } else {
        1
    };
    let expected = input
        .count
        .checked_mul(values)
        .and_then(|count| count.checked_mul(width / each));
    if input.width != 1 || output.width != each || expected != Some(output.count) {
        return Err(GlbError::Damaged(
            "an animation's keys and values do not match",
        ));
    }
    Cap::Keys.spend(keys, input.count.saturating_mul(width / each), limits.keys)?;
    let mut times = Vec::with_capacity(input.count);
    let mut before = 0.0;
    for key in 0..input.count {
        let [time] = input.numbers::<1>(key)?;
        if time < before {
            return Err(GlbError::Damaged("an animation's keys are out of order"));
        }
        if time > limits.animation_seconds {
            return Err(GlbError::Limit(
                Cap::AnimationSeconds,
                limits.animation_seconds as u64,
            ));
        }
        before = time;
        times.push(time);
    }
    let mut numbers = Vec::with_capacity(output.count.saturating_mul(each));
    for value in 0..output.count {
        numbers.extend_from_slice(&output.numbers::<4>(value)?[..each]);
    }
    Ok(Track {
        times,
        values: numbers,
        width,
        interpolation,
    })
}
