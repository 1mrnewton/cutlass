//! Effects on the phone: the bundled list and your own, and adding one at
//! the playhead.

use std::path::PathBuf;

use cutlass_model::{Draft, EffectTarget, MaterialId, TrackType};
use cutlass_session::{Micros, Request, SegmentId};

use crate::media::{fresh, room};
use crate::{FfiError, PhoneHost};

/// How long a new effect clip lasts.
pub const NEW_EFFECT_LENGTH: Micros = cutlass_editor::EFFECT_LENGTH;

/// An effect the picker shows. `id` is what [`crate::PhoneHost::add_effect`]
/// takes, and [`crate::draw_tiles`] draws its playing tile from. Your own
/// effects have `mine` set, and no tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneEffect {
    pub id: String,
    pub name: String,
    /// Its shelf category; "Yours" for your own.
    pub category: String,
    pub mine: bool,
}

/// Every effect the app can run, in picker order: the ones it ships, then
/// your own.
#[must_use]
pub fn phone_effects() -> Vec<PhoneEffect> {
    phone_effects_in("", "")
}

/// The effects in `category` (any, when empty) that every word of `query`
/// finds by name, other names or category, the closest first; in picker
/// order for no words.
#[must_use]
pub fn phone_effects_in(query: &str, category: &str) -> Vec<PhoneEffect> {
    cutlass_editor::found_effects(query)
        .into_iter()
        .filter(|card| category.is_empty() || card.category == category)
        .map(|card| {
            let mine = cutlass_effects::is_mine(&card.effect_id);
            PhoneEffect {
                id: card.effect_id,
                name: card.name,
                category: card.category,
                mine,
            }
        })
        .collect()
}

/// The effect shelf's categories that hold an effect, in shelf order.
#[must_use]
pub fn phone_effect_categories() -> Vec<String> {
    cutlass_editor::effect_categories()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// One of an effect clip's own controls.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneEffectControl {
    /// What [`crate::PhoneHost::set_effect_control`] takes.
    pub id: String,
    pub name: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    /// `value` as the slider shows it, such as `150%`.
    pub label: String,
}

impl PhoneHost {
    /// Read the effects saved with "Save as preset" from `folder` and save
    /// new ones there from now on. A folder that is not there holds none.
    pub fn keep_effects_folder(&mut self, folder: PathBuf) {
        // A file that is not a recipe of yours is left off the shelf.
        let _refused = cutlass_effects::load_mine(&folder);
        self.effects_folder = Some(folder);
    }

    /// The effect clip `segment_id`'s own controls with their values at
    /// `time`; `None` for a clip that is not an effect.
    #[must_use]
    pub fn effect_controls(
        &self,
        segment_id: &SegmentId,
        time: Micros,
    ) -> Option<Vec<PhoneEffectControl>> {
        let controls = cutlass_editor::effect_controls(self.draft(), segment_id, time)?;
        Some(
            controls
                .into_iter()
                .map(|(control, value)| PhoneEffectControl {
                    label: cutlass_editor::control_label(&control, value),
                    id: control.id,
                    name: control.name,
                    value: f64::from(value),
                    min: f64::from(control.min),
                    max: f64::from(control.max),
                    default: f64::from(control.default),
                })
                .collect(),
        )
    }

    /// Set the effect clip `segment_id`'s control `id` to `value`, keyed at
    /// `time` when it is keyed. One undo step.
    pub fn set_effect_control(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        id: &str,
        value: f64,
    ) -> Result<(), FfiError> {
        crate::clip::unlocked(self.draft(), segment_id)?;
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let request = cutlass_editor::effect_control_request(
            self.draft(),
            segment_id,
            time,
            id,
            value,
            MaterialId::new(ids.make("effect")),
        )
        .ok_or_else(|| refused("the effect has no such setting"))?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// The effects "Save as preset" keeps from effect clip `segment_id` at
    /// `time`: it and the ones it runs with on its clip, bottom first.
    fn preset_stack(
        &self,
        segment_id: &SegmentId,
        time: Micros,
    ) -> Vec<(
        &'static cutlass_effects::Recipe,
        std::collections::BTreeMap<String, f32>,
    )> {
        cutlass_editor::effect_preset_time(self.draft(), segment_id, time)
            .map_or_else(Vec::new, |time| {
                cutlass_eval::effect_stack(self.draft(), segment_id, time)
            })
    }

    /// How many effects "Save as preset" on effect clip `segment_id` keeps
    /// together; 0 when it is not an effect.
    #[must_use]
    pub fn effect_preset_size(&self, segment_id: &SegmentId, time: Micros) -> usize {
        self.preset_stack(segment_id, time).len()
    }

    /// Keep effect clip `segment_id`, with the effects it runs with on its
    /// clip and their values at `time`, as one effect of your own named
    /// `name`, under Yours for every project. Returns its name.
    pub fn save_effect_preset(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        name: &str,
    ) -> Result<String, FfiError> {
        let folder = self
            .effects_folder
            .clone()
            .ok_or_else(|| refused("there is no presets folder"))?;
        let stack = self.preset_stack(segment_id, time);
        let recipe = cutlass_effects::merge_stack(name.trim(), &stack)
            .map_err(|error| refused(&error.to_string()))?;
        cutlass_effects::save_mine(&folder, &recipe)
            .map_err(|error| refused(&error.to_string()))?;
        Ok(recipe.name)
    }

    /// Take your own effect `effect_id` off the shelf. The projects using
    /// it keep it.
    pub fn forget_effect_preset(&mut self, effect_id: &str) -> Result<(), FfiError> {
        let folder = self
            .effects_folder
            .clone()
            .ok_or_else(|| refused("there is no presets folder"))?;
        if !cutlass_effects::is_mine(effect_id) {
            return Err(refused("that is not your effect"));
        }
        cutlass_effects::remove_mine(&folder, effect_id)
            .map_err(|error| refused(&error.to_string()))
    }
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

/// What an effect clip can run over, for the phone's Applies to sheet:
/// what it runs over now, and the overlay clips it can run over alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectAims {
    pub current: EffectTarget,
    /// Video clips off the main row: those drawn at the time asked for,
    /// then the one it runs over now if that is not among them. Top row
    /// first, as the timeline lists them.
    pub clips: Vec<AimClip>,
}

/// An overlay clip an effect can run over alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AimClip {
    pub segment_id: SegmentId,
    pub name: String,
}

impl PhoneHost {
    /// What effect clip `effect` runs over, and the overlay clips at `at`
    /// it could run over instead.
    pub fn effect_aims(&self, effect: &SegmentId, at: Micros) -> Result<EffectAims, FfiError> {
        let draft = self.draft();
        let current = effect_clip(draft, effect)?.effect_target();
        let mut clips: Vec<AimClip> = Vec::new();
        for track in draft.tracks.iter().filter(|track| track.is_sub_video()) {
            for segment in &track.segments {
                let start = segment.target.start.0;
                let end = start.saturating_add(segment.target.duration.0);
                let here = start <= at.0 && at.0 < end;
                let aimed = current == EffectTarget::Clip(segment.id.clone());
                if here || aimed {
                    clips.push(AimClip {
                        segment_id: segment.id.clone(),
                        name: crate::timeline::clip_name(draft, segment),
                    });
                }
            }
        }
        Ok(EffectAims { current, clips })
    }

    /// Run effect clip `effect` over `target`, as one undo step. Over one
    /// clip it follows that clip, as an effect added on the clip does;
    /// over every video or the main video alone it follows none.
    pub fn aim_effect(
        &mut self,
        effect: &SegmentId,
        target: &EffectTarget,
    ) -> Result<(), FfiError> {
        let draft = self.draft();
        let segment = effect_clip(draft, effect)?;
        if &segment.effect_target() == target {
            return Ok(());
        }
        let mut requests = Vec::new();
        if in_linkage(draft, effect) {
            requests.push(Request::Unlink {
                segment_id: effect.clone(),
            });
        }
        match target {
            EffectTarget::AllVideos => requests.push(Request::BindEffect {
                segment_id: effect.clone(),
                clip: None,
            }),
            EffectTarget::MainVideo => requests.push(Request::EffectOnMainVideo {
                segment_id: effect.clone(),
            }),
            EffectTarget::Clip(clip) => {
                let overlay = draft
                    .tracks
                    .iter()
                    .filter(|track| track.is_sub_video())
                    .any(|track| track.segments.iter().any(|segment| &segment.id == clip));
                if !overlay {
                    return Err(refused("an effect runs over one overlay clip"));
                }
                requests.push(Request::BindEffect {
                    segment_id: effect.clone(),
                    clip: Some(clip.clone()),
                });
                if !in_linkage(draft, clip) {
                    requests.push(Request::Link {
                        owner: clip.clone(),
                        dependent: effect.clone(),
                    });
                }
            }
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

/// The recipe effect clip `effect`, on an effect row.
fn effect_clip<'a>(
    draft: &'a Draft,
    effect: &SegmentId,
) -> Result<&'a cutlass_model::Segment, FfiError> {
    draft
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Effect)
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == effect)
        .ok_or_else(|| refused("that is not an effect clip"))
}

/// Whether `id` is in any linkage pair, as owner or dependent.
fn in_linkage(draft: &Draft, id: &SegmentId) -> bool {
    draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .any(|pair| &pair.dependent == id || &pair.owner == id)
}

/// The requests that add `effect_id` at `at` for [`NEW_EFFECT_LENGTH`] over
/// the main video alone, so overlays stay over it, and the new clip's id.
/// It goes on the first effect row with room, else on a new one.
pub(crate) fn add_requests(
    draft: &Draft,
    effect_id: &str,
    at: Micros,
) -> (Vec<Request>, SegmentId) {
    let (request, segment_id) = add_request(draft, effect_id, at);
    let mut requests = vec![request];
    if draft.main_track().is_some() {
        requests.push(Request::EffectOnMainVideo {
            segment_id: segment_id.clone(),
        });
    }
    (requests, segment_id)
}

/// The request that adds `effect_id` at `at` for [`NEW_EFFECT_LENGTH`], and
/// the new clip's id. It goes on the first effect row with room, else on a
/// new one.
pub(crate) fn add_request(draft: &Draft, effect_id: &str, at: Micros) -> (Request, SegmentId) {
    let (track_id, segment_id, taken) = room(draft, TrackType::Effect, at, NEW_EFFECT_LENGTH);
    let request = Request::AddEffect {
        track_id,
        segment_id: segment_id.clone(),
        material_id: MaterialId::new(fresh(&taken, "effect")),
        start: Micros(at.0.max(0)),
        duration: NEW_EFFECT_LENGTH,
        effect_id: effect_id.to_owned(),
    };
    (request, segment_id)
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use crate::tests::{Roots, Temp, fixture, still};
    use crate::{phone_effect_categories, phone_effects, phone_effects_in};

    #[test]
    fn a_new_effect_runs_over_the_main_video_and_can_be_aimed_elsewhere() {
        use cutlass_model::EffectTarget;
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(4_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let overlay = host.add_overlay(&id, Micros(0)).unwrap();
        let effect = host.add_effect("recipe/shake", Micros(0)).unwrap();
        let aims = host.effect_aims(&effect, Micros(500_000)).unwrap();
        assert_eq!(aims.current, EffectTarget::MainVideo);
        assert_eq!(
            aims.clips
                .iter()
                .map(|clip| &clip.segment_id)
                .collect::<Vec<_>>(),
            [&overlay]
        );

        host.aim_effect(&effect, &EffectTarget::Clip(overlay.clone()))
            .unwrap();
        let aims = host.effect_aims(&effect, Micros(0)).unwrap();
        assert_eq!(aims.current, EffectTarget::Clip(overlay.clone()));
        // It follows the overlay, as an effect added on it does.
        assert!(super::in_linkage(host.draft(), &effect));

        host.aim_effect(&effect, &EffectTarget::AllVideos).unwrap();
        let aims = host.effect_aims(&effect, Micros(0)).unwrap();
        assert_eq!(aims.current, EffectTarget::AllVideos);
        assert!(!super::in_linkage(host.draft(), &effect));

        host.undo().unwrap();
        assert_eq!(
            host.effect_aims(&effect, Micros(0)).unwrap().current,
            EffectTarget::Clip(overlay.clone())
        );
        // The main clip is not an overlay, and an overlay is not an effect.
        let main = host.draft().main_track().unwrap().segments[0].id.clone();
        assert!(host.aim_effect(&effect, &EffectTarget::Clip(main)).is_err());
        assert!(host.effect_aims(&overlay, Micros(0)).is_err());
    }

    #[test]
    fn the_shelf_is_searched_by_other_names_with_the_name_typed_first() {
        let names = |query: &str, category: &str| -> Vec<String> {
            let found = phone_effects_in(query, category);
            found.into_iter().map(|effect| effect.name).collect()
        };
        assert!(names("negative", "").contains(&"Invert".to_owned()));
        assert_eq!(names("blur", "")[0], "Blur");
        assert_eq!(names("8mm", "Retro"), ["Super 8"]);
        assert!(names("8mm", "Blur").is_empty());
    }

    #[test]
    fn an_effect_is_set_saved_as_yours_and_taken_off_the_shelf() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let folder = temp.path.join("Presets").join("Effects");
        let mut host = roots.create();
        host.keep_effects_folder(folder.clone());
        let id = host
            .import_probed(&fixture("pattern.png"), still(4_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let shipped = phone_effects();
        let effect = shipped
            .iter()
            .find(|effect| {
                cutlass_effects::recipe(&effect.id)
                    .is_some_and(|recipe| !recipe.controls.is_empty())
            })
            .unwrap();
        assert!(!effect.mine);
        let clip = host.add_effect(&effect.id, Micros(0)).unwrap();

        let controls = host.effect_controls(&clip, Micros(500_000)).unwrap();
        let first = &controls[0];
        assert_eq!(first.value, first.default);
        assert!(!first.label.is_empty());
        let wanted = first.min + (first.max - first.min) / 4.0;
        host.set_effect_control(&clip, Micros(500_000), &first.id, wanted)
            .unwrap();
        let now = host.effect_controls(&clip, Micros(500_000)).unwrap();
        assert!((now[0].value - wanted).abs() < 1e-4);
        assert!(
            host.set_effect_control(&clip, Micros(0), "no_such_control", 1.0)
                .is_err()
        );
        host.undo().unwrap();
        assert_eq!(
            host.effect_controls(&clip, Micros(500_000)).unwrap()[0].value,
            first.default
        );
        host.redo().unwrap();

        assert_eq!(host.effect_preset_size(&clip, Micros(500_000)), 1);
        let name = host
            .save_effect_preset(&clip, Micros(500_000), "  My Phone Look  ")
            .unwrap();
        assert_eq!(name, "My Phone Look");
        let yours = phone_effects_in("", "Yours");
        let mine = yours
            .iter()
            .find(|effect| effect.name == "My Phone Look")
            .unwrap();
        assert!(mine.mine);
        assert!(phone_effect_categories().contains(&"Yours".to_owned()));
        assert!(
            phone_effects_in("phone lo", "")
                .iter()
                .any(|effect| effect.id == mine.id)
        );
        host.forget_effect_preset(&mine.id).unwrap();
        assert!(
            !phone_effects_in("", "Yours")
                .iter()
                .any(|effect| effect.id == mine.id)
        );
        assert!(host.forget_effect_preset(&effect.id).is_err());
    }
}
