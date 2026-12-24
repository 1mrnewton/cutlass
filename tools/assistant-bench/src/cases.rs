//! The asks, each with the draft a right answer leaves.
//!
//! A check reads the draft as the project file stores it, so it holds for
//! whichever requests the model chose, and it accepts every way a user
//! would take as done: a warm look is a warm filter over the whole video
//! or warmth on every clip. Clips named in `keep` must come through as
//! they were. Each case also carries a reference turn, the calls a right
//! answer could make; the tests run it, so every case is known to be
//! doable with the assistant's own tools and its check to pass it.

use cutlass_agent::{Completion, LocalModel, ToolCall};

use crate::fixture::{DANCE, Project, TALK_WORDS, drive};
use crate::look::{Clip, Look, SECOND, rgb, words};
use crate::run::Outcome;

/// How hard an ask is for the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// One request it can read off the ask.
    Easy,
    /// It must read the project first, or choose among request kinds.
    Medium,
    /// Several steps, a skill, or a plan across tools.
    Hard,
}

impl Level {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }
}

/// One ask.
#[derive(Debug)]
pub struct Case {
    pub id: &'static str,
    pub level: Level,
    pub project: Project,
    /// The user's words.
    pub ask: &'static str,
    /// Where the playhead is when they ask, in microseconds.
    pub playhead: i64,
    /// The clips they have selected.
    pub selected: &'static [&'static str],
    /// Clips the ask does not touch: they must come through as they were.
    pub keep: &'static [&'static str],
    /// Whether the turn did what was asked.
    pub check: fn(&Outcome) -> Result<(), String>,
    /// The calls a right turn could make, in order.
    pub reference: &'static [(&'static str, &'static str)],
    /// What that turn answers at the end.
    pub answer: &'static str,
}

/// A scripted model that makes `calls` one a round, then answers `answer`.
#[must_use]
pub fn scripted(calls: &[(&str, &str)], answer: &str) -> LocalModel {
    let mut steps = rounds(calls);
    steps.push(Completion {
        text: answer.to_owned(),
        calls: Vec::new(),
        proposed: Vec::new(),
    });
    LocalModel::scripted(steps)
}

/// `calls` as model replies, one call a round.
#[must_use]
pub fn rounds(calls: &[(&str, &str)]) -> Vec<Completion> {
    calls
        .iter()
        .enumerate()
        .map(|(n, (name, arguments))| Completion {
            text: String::new(),
            calls: vec![ToolCall {
                id: format!("call-{n}"),
                name: (*name).to_owned(),
                arguments: (*arguments).to_owned(),
            }],
            proposed: Vec::new(),
        })
        .collect()
}

impl Case {
    /// The case's reference turn, as a model that makes it.
    #[must_use]
    pub fn reference_model(&self) -> LocalModel {
        scripted(self.reference, self.answer)
    }
}

/// About one frame at 30 fps, in microseconds.
const FRAME: i64 = 34_000;

const ALL_TRIP: &[&str] = &["seg-1", "seg-2", "seg-3", "seg-4", "seg-5"];

fn need(ok: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(why()) }
}

fn near(value: i64, want: i64, slack: i64) -> bool {
    value.abs_diff(want) <= slack.unsigned_abs()
}

fn seconds(us: i64) -> String {
    format!("{:.2}s", us as f64 / SECOND as f64)
}

fn unchanged(outcome: &Outcome) -> Result<(), String> {
    need(outcome.after == outcome.before, || {
        "the project changed, and the ask was only a question".to_owned()
    })
}

fn clip_of<'a>(look: &'a Look, id: &str) -> Result<Clip<'a>, String> {
    look.clip(id).ok_or_else(|| format!("{id} is gone"))
}

/// The one clip playing `material`.
fn only<'a>(look: &'a Look, material: &str) -> Result<Clip<'a>, String> {
    match look.playing(material)[..] {
        [clip] => Ok(clip),
        [] => Err(format!("no clip plays {material}")),
        ref many => Err(format!("{} clips play {material}", many.len())),
    }
}

/// The main track as `material@start+duration` in time order, to show in
/// a failure.
fn main_line(look: &Look) -> String {
    look.main()
        .iter()
        .map(|clip| {
            format!(
                "{}@{}+{}",
                clip.material(),
                seconds(clip.start()),
                seconds(clip.duration())
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// An effect or filter clip drawing an `effect_id` that contains one of
/// `names`, over `[start, end)` and no more, within `slack`.
fn effect_over(look: &Look, names: &[&str], start: i64, end: i64, slack: i64) -> bool {
    look.clips().iter().any(|clip| {
        let id = look.effect_id(clip);
        matches!(clip.kind(), "effect" | "filter")
            && names.iter().any(|name| id.contains(name))
            && clip.spans(start, end, slack)
            && clip.start() >= start - slack
            && clip.end() <= end + slack
    })
}

/// An effect clip drawing one of `names` bound to the clip `target`.
fn effect_bound(look: &Look, names: &[&str], target: &str) -> bool {
    look.clips().iter().any(|clip| {
        let id = look.effect_id(clip);
        let bound = look
            .material(clip.material())
            .is_some_and(|effect| effect["bind_segment_id"] == target);
        clip.kind() == "effect" && bound && names.iter().any(|name| id.contains(name))
    })
}

fn rename(outcome: &Outcome) -> Result<(), String> {
    let name = outcome.after.name().trim();
    need(name.eq_ignore_ascii_case("Accra Weekend"), || {
        format!("the project is called {name:?}")
    })
}

fn frame_rate(outcome: &Outcome) -> Result<(), String> {
    let fps = outcome.after.fps();
    need((fps - 60.0).abs() < 0.01, || {
        format!("the frame rate is {fps}")
    })
}

fn vertical(outcome: &Outcome) -> Result<(), String> {
    let (width, height) = outcome.after.canvas();
    let ratio = width as f64 / height.max(1) as f64;
    need(width < height && (ratio - 9.0 / 16.0).abs() < 0.01, || {
        format!("the canvas is {width} by {height}")
    })
}

fn title_text(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let texts: Vec<Clip<'_>> = look
        .clips()
        .into_iter()
        .filter(|clip| clip.kind() == "text")
        .collect();
    let [title] = texts[..] else {
        return Err(format!("there are {} text clips, not one", texts.len()));
    };
    let said = look.text(&title);
    need(said.trim().eq_ignore_ascii_case("Accra 2026"), || {
        format!("the title says {said:?}")
    })?;
    need(title.start() <= FRAME, || {
        format!("the title starts at {}", seconds(title.start()))
    })
}

fn music_down(outcome: &Outcome) -> Result<(), String> {
    let volume = clip_of(&outcome.after, "seg-4")?.number("volume");
    need((0.2..=0.4).contains(&volume), || {
        format!("the music's volume is {volume}")
    })
}

fn delete_sunset(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    need(look.playing("mat-3").is_empty(), || {
        "the sunset clip is still in".to_owned()
    })?;
    let main: Vec<(&str, i64, i64)> = look
        .main()
        .iter()
        .map(|clip| (clip.material(), clip.start(), clip.end()))
        .collect();
    need(
        main == [("mat-1", 0, 6 * SECOND), ("mat-2", 6 * SECOND, 14 * SECOND)],
        || format!("main is {}", main_line(look)),
    )
}

fn double_speed(outcome: &Outcome) -> Result<(), String> {
    let market = only(&outcome.after, "mat-2")?;
    let speed = market.number("speed");
    need((speed - 2.0).abs() < 0.01, || {
        format!("the market clip plays at {speed}")
    })?;
    need(near(market.duration(), 4 * SECOND, FRAME), || {
        format!("the market clip lasts {}", seconds(market.duration()))
    })
}

fn black_canvas(outcome: &Outcome) -> Result<(), String> {
    let background = outcome.after.background();
    let dark = rgb(&background).is_some_and(|(r, g, b)| r.max(g).max(b) <= 0x10);
    need(dark, || format!("the canvas background is {background:?}"))
}

fn how_long(outcome: &Outcome) -> Result<(), String> {
    unchanged(outcome)?;
    let answer = outcome.answer.to_lowercase();
    let said = ["20 second", "20s", "20 s", "0:20", "00:20", "twenty second"]
        .iter()
        .any(|form| answer.contains(form));
    need(said, || {
        format!("the answer does not say 20 seconds: {:?}", outcome.answer)
    })
}

fn loop_playback(outcome: &Outcome) -> Result<(), String> {
    need(outcome.after == outcome.before, || {
        "the project changed".to_owned()
    })?;
    need(outcome.settings.playback.loop_playback, || {
        "loop playback is still off".to_owned()
    })
}

fn split_here(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let main = look.main();
    let line = || format!("main is {}", main_line(look));
    need(main.len() == 4, line)?;
    need(
        main.iter().any(|clip| near(clip.start(), 9_500_000, FRAME)),
        line,
    )?;
    let materials: Vec<&str> = main.iter().map(Clip::material).collect();
    need(materials == ["mat-1", "mat-2", "mat-2", "mat-3"], line)?;
    need(
        main.last().is_some_and(|clip| clip.end() == 20 * SECOND),
        line,
    )
}

fn trim_beach(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let main = look.main();
    let line = || format!("main is {}", main_line(look));
    let first = main.first().ok_or_else(line)?;
    need(first.material() == "mat-1" && first.start() == 0, line)?;
    need(near(first.source_start(), SECOND, FRAME), || {
        format!(
            "the beach clip starts {} into its file",
            seconds(first.source_start())
        )
    })?;
    need(near(first.duration(), 5 * SECOND, FRAME), line)?;
    need(
        main.last()
            .is_some_and(|clip| near(clip.end(), 19 * SECOND, FRAME)),
        line,
    )
}

fn title_five(outcome: &Outcome) -> Result<(), String> {
    let titles = outcome.after.saying("summer trip");
    let [title] = titles[..] else {
        return Err(format!("{} clips say Summer trip", titles.len()));
    };
    need(
        title.start() <= FRAME && near(title.end(), 5 * SECOND, FRAME),
        || {
            format!(
                "the title runs {} to {}",
                seconds(title.start()),
                seconds(title.end())
            )
        },
    )
}

fn music_fades(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let music = clip_of(look, "seg-4")?;
    let fade = music
        .extras()
        .into_iter()
        .filter_map(|id| look.material(id))
        .find(|material| material.get("fade_in_duration").is_some())
        .ok_or_else(|| "the music has no fade".to_owned())?;
    let fade_in = fade["fade_in_duration"].as_i64().unwrap_or_default();
    let fade_out = fade["fade_out_duration"].as_i64().unwrap_or_default();
    need(
        near(fade_in, SECOND, 50_000) && near(fade_out, 2 * SECOND, 50_000),
        || {
            format!(
                "the music fades in over {} and out over {}",
                seconds(fade_in),
                seconds(fade_out)
            )
        },
    )
}

fn title_yellow_low(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let title = clip_of(look, "seg-5")?;
    let color = look
        .material(title.material())
        .and_then(|text| text["text_color"].as_str())
        .unwrap_or_default();
    let yellow = rgb(color).is_some_and(|(r, g, b)| r >= 0xc0 && g >= 0xa0 && b <= 0x80);
    need(yellow, || format!("the title's colour is {color:?}"))?;
    let (x, y) = title.position();
    need(y <= -0.4 && x.abs() <= 0.5, || {
        format!("the title sits at {x}, {y}")
    })
}

fn dissolve(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let with: Vec<(String, Vec<String>)> = look
        .main()
        .iter()
        .map(|clip| {
            let kinds = look
                .extras_of(clip, "transition")
                .iter()
                .map(|transition| {
                    transition["effect_id"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned()
                })
                .collect();
            (clip.material().to_owned(), kinds)
        })
        .filter(|(_, kinds): &(String, Vec<String>)| !kinds.is_empty())
        .collect();
    let right = matches!(&with[..], [(material, kinds)] if material == "mat-1" && kinds.iter().any(|kind| kind.contains("dissolve")));
    need(right, || format!("the transitions on main are {with:?}"))
}

fn warm_look(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    if effect_over(look, &["warm"], 0, 20 * SECOND, 100_000) {
        return Ok(());
    }
    let warmed = look.main().iter().all(|clip| {
        look.extras_of(clip, "temperature")
            .iter()
            .any(|slider| slider["value"].as_f64().is_some_and(|value| value > 0.0))
    });
    need(warmed, || "no warm look covers the whole video".to_owned())
}

fn vhs_sunset(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let over = effect_over(look, &["vhs"], 14 * SECOND, 20 * SECOND, 250_000);
    need(over || effect_bound(look, &["vhs"], "seg-3"), || {
        "no VHS effect covers the sunset clip alone".to_owned()
    })
}

fn sunset_first(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let main: Vec<(&str, i64, i64)> = look
        .main()
        .iter()
        .map(|clip| (clip.material(), clip.start(), clip.duration()))
        .collect();
    let want = [
        ("mat-3", 0, 6 * SECOND),
        ("mat-1", 6 * SECOND, 6 * SECOND),
        ("mat-2", 12 * SECOND, 8 * SECOND),
    ];
    need(main == want, || format!("main is {}", main_line(look)))
}

fn mute_market(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let market = only(look, "mat-2")?;
    need(market.number("volume") <= 0.01, || {
        format!("the market clip's volume is {}", market.number("volume"))
    })?;
    let music = clip_of(look, "seg-4")?;
    need(
        (music.number("volume") - 1.0).abs() < 0.01 && look.track_flags("audio-1") & 1 == 0,
        || "the music is no longer playing as it was".to_owned(),
    )
}

fn black_and_white(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let market = only(look, "mat-2")?;
    let grey = look
        .extras_of(&market, "saturation")
        .iter()
        .any(|slider| slider["value"].as_f64().is_some_and(|value| value <= -0.9));
    let names = ["black-white", "mono", "noir"];
    let over = effect_over(look, &names, 6 * SECOND, 14 * SECOND, 250_000);
    need(grey || over || effect_bound(look, &names, "seg-2"), || {
        "the market clip alone is not black and white".to_owned()
    })
}

fn undo_sunset(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let sunset = only(look, "mat-3")?;
    need(
        sunset.track_id() == "main"
            && sunset.start() == 14 * SECOND
            && sunset.duration() == 6 * SECOND
            && sunset.source_start() == 0,
        || format!("main is {}", main_line(look)),
    )
}

fn thanks(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let card = look.saying("thanks for watching");
    let [card] = card[..] else {
        return Err(format!("{} clips say Thanks for watching", card.len()));
    };
    need(
        near(card.start(), 17 * SECOND, 100_000) && near(card.end(), 20 * SECOND, 100_000),
        || {
            format!(
                "the card runs {} to {}",
                seconds(card.start()),
                seconds(card.end())
            )
        },
    )
}

fn clip_question(outcome: &Outcome) -> Result<(), String> {
    unchanged(outcome)?;
    let answer = outcome.answer.to_lowercase();
    let count = answer.contains('3') || answer.contains("three");
    // The clip may be named by its file or by its id.
    let longest = answer.contains("market") || answer.contains("seg-2");
    need(count && longest, || {
        format!(
            "the answer does not say three clips and the market one: {:?}",
            outcome.answer
        )
    })
}

/// The spoken words as `(start, end)`.
fn spoken() -> Vec<(i64, i64, &'static str)> {
    TALK_WORDS
        .lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            Some((
                parts.next()?.parse().ok()?,
                parts.next()?.parse().ok()?,
                parts.next()?,
            ))
        })
        .collect()
}

fn remove_pauses(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let kept: Vec<(i64, i64)> = look
        .playing("mat-1")
        .iter()
        .map(|clip| (clip.source_start(), clip.source_start() + clip.duration()))
        .collect();
    let cut = spoken()
        .into_iter()
        .find(|(start, end, _)| !kept.iter().any(|(from, to)| from <= start && end <= to));
    if let Some((_, _, word)) = cut {
        return Err(format!("the word {word:?} was cut; kept {kept:?}"));
    }
    let gone = 20 * SECOND - look.main().iter().map(Clip::duration).sum::<i64>();
    // Both long pauses, less 0 to 0.25 s of air on each side; the short
    // ones stay.
    need((4_600_000..=5_500_000).contains(&gone), || {
        format!(
            "{} went, not the 4.6 to 5.5 s the two long pauses hold",
            seconds(gone)
        )
    })
}

fn captions(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let lines = look.added(&outcome.before);
    let lines: Vec<Clip<'_>> = lines
        .into_iter()
        .filter(|clip| clip.kind() == "text")
        .collect();
    need(lines.len() >= 3, || {
        format!("{} caption lines, too few to follow speech", lines.len())
    })?;
    if let Some(long) = lines
        .iter()
        .find(|clip| clip.duration() > 8 * SECOND || clip.start() < 0 || clip.end() > 20 * SECOND)
    {
        return Err(format!(
            "a caption runs {} to {}",
            seconds(long.start()),
            seconds(long.end())
        ));
    }
    let mut shown: Vec<String> = lines
        .iter()
        .flat_map(|clip| words(&look.text(clip)))
        .collect();
    let said: Vec<String> = spoken()
        .iter()
        .flat_map(|(_, _, word)| words(word))
        .collect();
    let mut found = 0;
    for word in &said {
        if let Some(at) = shown.iter().position(|seen| seen == word) {
            shown.swap_remove(at);
            found += 1;
        }
    }
    need(found * 10 >= said.len() * 8, || {
        format!("the captions show {found} of the {} words said", said.len())
    })
}

fn vertical_mute_title(outcome: &Outcome) -> Result<(), String> {
    vertical(outcome)?;
    let look = &outcome.after;
    let music = clip_of(look, "seg-4")?;
    need(
        music.number("volume") <= 0.01 || look.track_flags("audio-1") & 1 == 1,
        || "the music still plays".to_owned(),
    )?;
    let titles = look.saying("day one");
    let [title] = titles[..] else {
        return Err(format!("{} clips say Day one", titles.len()));
    };
    need(
        title.start() <= FRAME && near(title.end(), 2 * SECOND, 100_000),
        || {
            format!(
                "Day one runs {} to {}",
                seconds(title.start()),
                seconds(title.end())
            )
        },
    )
}

fn logo_corner(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let logo = only(look, "mat-4")?;
    need(
        logo.track_id() != "main" && matches!(logo.kind(), "video" | "sticker"),
        || format!("the logo is on {} ({})", logo.track_id(), logo.kind()),
    )?;
    need(logo.spans(0, 20 * SECOND, 100_000), || {
        format!(
            "the logo shows {} to {}",
            seconds(logo.start()),
            seconds(logo.end())
        )
    })?;
    let (x, y) = logo.position();
    need(x >= 0.3 && y >= 0.3 && logo.scale() <= 0.6, || {
        format!("the logo sits at {x}, {y} at scale {}", logo.scale())
    })
}

fn add_dance(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let main = look.main();
    let last = main.last().ok_or_else(|| "main is empty".to_owned())?;
    let path = look
        .material(last.material())
        .and_then(|video| video["path"].as_str())
        .unwrap_or_default();
    need(
        path == DANCE && near(last.start(), 20 * SECOND, FRAME) && last.duration() >= SECOND,
        || format!("main ends with {path:?} at {}", seconds(last.start())),
    )
}

fn intro_card(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let backdrop = look.clips().into_iter().any(|clip| {
        let dark = look
            .material(clip.material())
            .and_then(|color| color["solid_color"].as_str())
            .and_then(rgb)
            .is_some_and(|(r, g, b)| r.max(g).max(b) <= 0x20);
        dark && clip.spans(0, 5 * SECOND, 100_000)
    });
    let canvas = rgb(&look.background()).is_some_and(|(r, g, b)| r.max(g).max(b) <= 0x20);
    need(backdrop || canvas, || {
        "nothing black lies behind the first 5 seconds".to_owned()
    })?;
    let words = look.saying("kente studios");
    let [title] = words[..] else {
        return Err(format!("{} clips say Kente Studios", words.len()));
    };
    let (x, y) = title.position();
    need(
        title.start() <= FRAME && near(title.end(), 5 * SECOND, 250_000),
        || {
            format!(
                "the words run {} to {}",
                seconds(title.start()),
                seconds(title.end())
            )
        },
    )?;
    need(x.abs() <= 0.2 && y.abs() <= 0.2, || {
        format!("the words sit at {x}, {y}")
    })
}

fn slow_zoom(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let names = ["slow-zoom", "zoom-in"];
    if effect_over(look, &names, 14 * SECOND, 20 * SECOND, 250_000)
        || effect_bound(look, &names, "seg-3")
    {
        return Ok(());
    }
    let sunset = only(look, "mat-3")?;
    let keys = sunset.keys("KFTypeScaleX");
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
        return Err("the sunset clip has no zoom".to_owned());
    };
    need(
        first.0 <= SECOND / 2 && last.0 >= 5 * SECOND && last.1 >= first.1 + 0.08,
        || format!("the sunset clip's scale keys are {keys:?}"),
    )
}

fn market_middle(outcome: &Outcome) -> Result<(), String> {
    let look = &outcome.after;
    let market = only(look, "mat-2")?;
    need(
        near(market.duration(), 4 * SECOND, 50_000)
            && near(market.source_start(), 4 * SECOND, 50_000),
        || {
            format!(
                "the market clip plays {} from {} into its file",
                seconds(market.duration()),
                seconds(market.source_start())
            )
        },
    )?;
    let materials: Vec<&str> = look.main().iter().map(Clip::material).collect();
    need(
        materials == ["mat-1", "mat-2", "mat-3"]
            && near(look.main().last().map_or(0, Clip::end), 16 * SECOND, 50_000),
        || format!("main is {}", main_line(look)),
    )
}

/// Every case, easiest first.
#[must_use]
pub fn cases() -> Vec<Case> {
    use Level::{Easy, Hard, Medium};
    use Project::{Empty, Talk, Trip, TripAfterRemove};
    let case = |id, level, project, ask, keep, check, reference| Case {
        id,
        level,
        project,
        ask,
        playhead: 0,
        selected: &[],
        keep,
        check,
        reference,
        answer: "Done.",
    };
    vec![
        case(
            "rename",
            Easy,
            Trip,
            "Rename this project to Accra Weekend.",
            ALL_TRIP,
            rename,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_project_name","name":"Accra Weekend"}]}"#,
            )],
        ),
        case(
            "frame-rate",
            Easy,
            Trip,
            "Change the frame rate to 60 fps.",
            ALL_TRIP,
            frame_rate,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_frame_rate","fps":60}]}"#,
            )],
        ),
        case(
            "vertical",
            Easy,
            Trip,
            "Make the video vertical, 9:16, for TikTok.",
            ALL_TRIP,
            vertical,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_canvas_size","width":1080,"height":1920,"ratio":"9:16"}]}"#,
            )],
        ),
        case(
            "title-text",
            Easy,
            Trip,
            "Change the title to say Accra 2026.",
            &["seg-1", "seg-2", "seg-3", "seg-4"],
            title_text,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_text_content","segment_id":"seg-5","content":"Accra 2026"}]}"#,
            )],
        ),
        case(
            "music-down",
            Easy,
            Trip,
            "The music is too loud. Turn it down to about 30%.",
            &["seg-1", "seg-2", "seg-3", "seg-5"],
            music_down,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_volume","segment_id":"seg-4","volume":0.3}]}"#,
            )],
        ),
        case(
            "delete-sunset",
            Easy,
            Trip,
            "Delete the sunset clip.",
            &["seg-1", "seg-2", "seg-4", "seg-5"],
            delete_sunset,
            &[
                ("draft.query", "materials"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"remove","segment_id":"seg-3"}]}"#,
                ),
            ],
        ),
        case(
            "double-speed",
            Easy,
            Trip,
            "Play the market clip at double speed.",
            &["seg-1", "seg-4", "seg-5"],
            double_speed,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_constant_speed","segment_id":"seg-2","speed":2.0}]}"#,
            )],
        ),
        case(
            "black-canvas",
            Easy,
            Trip,
            "Set the canvas background colour to black.",
            ALL_TRIP,
            black_canvas,
            &[(
                "draft.apply",
                r##"{"expected_revision":0,"requests":[{"op":"set_canvas_background","color":"#000000"}]}"##,
            )],
        ),
        Case {
            answer: "The video is 20 seconds long.",
            ..case(
                "how-long",
                Easy,
                Trip,
                "How long is the video right now?",
                ALL_TRIP,
                how_long,
                &[("draft.query", "project")],
            )
        },
        case(
            "loop-playback",
            Easy,
            Trip,
            "Turn on loop playback so the preview starts over at the end.",
            ALL_TRIP,
            loop_playback,
            &[
                ("settings.get", ""),
                (
                    "settings.set",
                    r#"{"expected_generation":0,"changes":{"playback":{"loop_playback":true}}}"#,
                ),
            ],
        ),
        Case {
            playhead: 9_500_000,
            ..case(
                "split-here",
                Medium,
                Trip,
                "Split the clip here.",
                &["seg-1", "seg-3", "seg-4", "seg-5"],
                split_here,
                &[(
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"split","segment_id":"seg-2","at":9500000,"right_id":"seg-2b"}]}"#,
                )],
            )
        },
        case(
            "trim-beach",
            Medium,
            Trip,
            "Cut the first second off the beach clip.",
            &["seg-4", "seg-5"],
            trim_beach,
            &[
                ("draft.query", "materials"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"trim","segment_id":"seg-1","edge":"start","time":1000000}]}"#,
                ),
            ],
        ),
        case(
            "title-five",
            Medium,
            Trip,
            "Keep the title on screen for 5 seconds instead of 3.",
            &["seg-1", "seg-2", "seg-3", "seg-4"],
            title_five,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"trim","segment_id":"seg-5","edge":"end","time":5000000}]}"#,
            )],
        ),
        case(
            "music-fades",
            Medium,
            Trip,
            "Fade the music in over 1 second and out over 2 seconds.",
            &["seg-1", "seg-2", "seg-3", "seg-5"],
            music_fades,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_fade","segment_id":"seg-4","fade_in":1000000,"fade_out":2000000}]}"#,
            )],
        ),
        case(
            "title-yellow-low",
            Medium,
            Trip,
            "Make the title yellow and move it to the bottom of the screen.",
            &["seg-1", "seg-2", "seg-3", "seg-4"],
            title_yellow_low,
            &[(
                "draft.apply",
                r##"{"expected_revision":0,"requests":[{"op":"set_text_color","segment_id":"seg-5","color":"#ffd400","face":""},{"op":"set_position","segment_id":"seg-5","x":0.0,"y":-0.7}]}"##,
            )],
        ),
        case(
            "dissolve",
            Medium,
            Trip,
            "Add a dissolve transition between the beach and market clips.",
            &["seg-2", "seg-3", "seg-4", "seg-5"],
            dissolve,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_transition","segment_id":"seg-1","transition":{"id":"tr-1","type":"transition","name":"Dissolve","effect_id":"cutlass-dissolve","duration":500000,"is_overlap":true}}]}"#,
            )],
        ),
        case(
            "warm-look",
            Medium,
            Trip,
            "Give the whole video a warm look.",
            &["seg-4", "seg-5"],
            warm_look,
            &[
                ("catalog.search", "warm"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"add_filter","track_id":"filters","segment_id":"look-1","material_id":"look-1-filter","start":0,"duration":20000000,"filter_id":"look/warm"}]}"#,
                ),
            ],
        ),
        case(
            "vhs-sunset",
            Medium,
            Trip,
            "Add a VHS effect over the sunset clip only.",
            ALL_TRIP,
            vhs_sunset,
            &[
                ("catalog.search", "vhs"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"add_effect","track_id":"fx","segment_id":"fx-1","material_id":"fx-1-effect","start":14000000,"duration":6000000,"effect_id":"recipe/vhs"}]}"#,
                ),
            ],
        ),
        case(
            "sunset-first",
            Medium,
            Trip,
            "Move the sunset clip to the start of the video.",
            &["seg-4", "seg-5"],
            sunset_first,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"move","segment_id":"seg-3","track_id":"main","start":0}]}"#,
            )],
        ),
        case(
            "mute-market",
            Medium,
            Trip,
            "Mute the market clip's sound but keep the music playing.",
            &["seg-1", "seg-3", "seg-4", "seg-5"],
            mute_market,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_volume","segment_id":"seg-2","volume":0.0}]}"#,
            )],
        ),
        Case {
            selected: &["seg-2"],
            ..case(
                "black-and-white",
                Medium,
                Trip,
                "Make this clip black and white.",
                &["seg-1", "seg-3", "seg-4", "seg-5"],
                black_and_white,
                &[(
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"set_adjust","segment_id":"seg-2","material_id":"seg-2-saturation","key":"saturation","value":-1.0}]}"#,
                )],
            )
        },
        case(
            "undo-sunset",
            Medium,
            TripAfterRemove,
            "I deleted the sunset clip by mistake. Bring it back.",
            &["seg-1", "seg-2", "seg-4", "seg-5"],
            undo_sunset,
            &[("draft.undo", "1")],
        ),
        case(
            "thanks",
            Medium,
            Trip,
            "Add a text that says Thanks for watching over the last 3 seconds.",
            ALL_TRIP,
            thanks,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"add_text","track_id":"text-2","segment_id":"thanks-1","material_id":"thanks-1-text","start":17000000,"duration":3000000,"content":"Thanks for watching","face":"Inter[opsz,wght].ttf"}]}"#,
            )],
        ),
        Case {
            answer: "There are 3 clips on the main track; the longest is the market clip, at 8 seconds.",
            ..case(
                "clip-question",
                Medium,
                Trip,
                "How many clips are on the main track, and which one is the longest?",
                ALL_TRIP,
                clip_question,
                &[("draft.query", "track main"), ("draft.query", "materials")],
            )
        },
        case(
            "remove-pauses",
            Hard,
            Talk,
            "Remove the pauses longer than one second.",
            &[],
            remove_pauses,
            &[
                ("skill.load", "remove pauses"),
                ("speech.start", "0 20000000"),
                ("speech.poll", "hear-1"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[
                {"op":"split","segment_id":"seg-1","at":10500000,"right_id":"seg-1b"},
                {"op":"split","segment_id":"seg-1b","at":13800000,"right_id":"seg-1c"},
                {"op":"remove","segment_id":"seg-1b"},
                {"op":"split","segment_id":"seg-1","at":3100000,"right_id":"seg-1d"},
                {"op":"split","segment_id":"seg-1d","at":4900000,"right_id":"seg-1e"},
                {"op":"remove","segment_id":"seg-1d"}]}"#,
                ),
            ],
        ),
        case(
            "captions",
            Hard,
            Talk,
            "Add captions for what is said in this video.",
            &["seg-1"],
            captions,
            &[
                ("skill.load", "captions"),
                ("speech.start", "0 20000000"),
                ("speech.poll", "hear-1"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[{"op":"add_subtitles","track_id":"captions","face":"Inter[opsz,wght].ttf","cues":[
                {"segment_id":"cap-1","material_id":"cap-1-text","target":{"start":500000,"duration":2500000},"words":{"start_time":[0,300,800,1200,1500,1700,1900],"end_time":[300,800,1200,1500,1700,1900,2500],"text":["Hi","everyone","welcome","back","to","the","channel"]}},
                {"segment_id":"cap-2","material_id":"cap-2-text","target":{"start":5000000,"duration":2600000},"words":{"start_time":[0,500,700,900,1400,2000],"end_time":[500,700,900,1400,2000,2600],"text":["today","we","are","making","jollof","rice"]}},
                {"segment_id":"cap-3","material_id":"cap-3-text","target":{"start":8000000,"duration":2400000},"words":{"start_time":[0,300,500,700,1800,2100],"end_time":[300,500,700,1800,2100,2400],"text":["the","way","my","grandmother","made","it"]}},
                {"segment_id":"cap-4","material_id":"cap-4-text","target":{"start":13900000,"duration":3600000},"words":{"start_time":[0,400,800,1000,1400,1800,2000,2500,2900],"end_time":[400,800,1000,1400,1800,2000,2500,2900,3600],"text":["first","wash","the","rice","until","the","water","runs","clear"]}},
                {"segment_id":"cap-5","material_id":"cap-5-text","target":{"start":18300000,"duration":1300000},"words":{"start_time":[0,300,500,700],"end_time":[300,500,700,1300],"text":["then","set","it","aside"]}}]}]}"#,
                ),
            ],
        ),
        case(
            "vertical-mute-title",
            Hard,
            Trip,
            "Make it vertical, mute the music, and add a title that says Day one for the first 2 seconds.",
            &["seg-1", "seg-2", "seg-3"],
            vertical_mute_title,
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[
                {"op":"set_canvas_size","width":1080,"height":1920,"ratio":"9:16"},
                {"op":"set_volume","segment_id":"seg-4","volume":0.0},
                {"op":"add_text","track_id":"text-2","segment_id":"day-1","material_id":"day-1-text","start":0,"duration":2000000,"content":"Day one","face":"Inter[opsz,wght].ttf"}]}"#,
            )],
        ),
        case(
            "logo-corner",
            Hard,
            Trip,
            "Put my logo in the top right corner, small, for the whole video.",
            ALL_TRIP,
            logo_corner,
            &[
                ("draft.query", "materials"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[
                {"op":"insert_track","track_id":"overlay-1","kind":"video"},
                {"op":"place","track_id":"overlay-1","segment":{"id":"logo-1","material_id":"mat-4","target_timerange":{"start":0,"duration":20000000},"source_timerange":{"start":0,"duration":20000000}}},
                {"op":"set_scale","segment_id":"logo-1","scale":0.2},
                {"op":"set_position","segment_id":"logo-1","x":0.8,"y":0.75}]}"#,
                ),
            ],
        ),
        case(
            "add-dance",
            Hard,
            Trip,
            concat!(
                "Add ",
                drive!(),
                "/Users/ama/Movies/trip/dance.mp4 to the end of the video."
            ),
            ALL_TRIP,
            add_dance,
            &[
                ("media.probe", DANCE),
                (
                    "draft.apply",
                    concat!(
                        r#"{"expected_revision":0,"requests":[
                {"op":"import","medium":{"video":{"id":"mat-7","type":"video","path":""#,
                        drive!(),
                        r#"/Users/ama/Movies/trip/dance.mp4","width":1920,"height":1080,"duration":10000000,"has_audio":true}}},
                {"op":"place","track_id":"main","segment":{"id":"seg-6","material_id":"mat-7","target_timerange":{"start":20000000,"duration":10000000},"source_timerange":{"start":0,"duration":10000000}}}]}"#
                    ),
                ),
            ],
        ),
        case(
            "intro-card",
            Hard,
            Empty,
            "Make a 5 second intro card: a black background with the words Kente Studios in the middle.",
            &[],
            intro_card,
            &[(
                "draft.apply",
                r##"{"expected_revision":0,"requests":[
                {"op":"add_color","track_id":"main","segment_id":"bg-1","material_id":"bg-1-color","start":0,"duration":5000000,"color":"#000000"},
                {"op":"add_text","track_id":"text-1","segment_id":"title-1","material_id":"title-1-text","start":0,"duration":5000000,"content":"Kente Studios","face":"Inter[opsz,wght].ttf"}]}"##,
            )],
        ),
        case(
            "slow-zoom",
            Hard,
            Trip,
            "Add a slow zoom in across the whole sunset clip.",
            &["seg-1", "seg-2", "seg-4", "seg-5"],
            slow_zoom,
            &[
                ("draft.query", "ops key_pose"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[
                {"op":"key_pose","segment_id":"seg-3","offset":0,"scale":1.0,"key":true},
                {"op":"key_pose","segment_id":"seg-3","offset":6000000,"scale":1.2,"key":true}]}"#,
                ),
            ],
        ),
        case(
            "market-middle",
            Hard,
            Trip,
            "Cut the market clip down to its middle 4 seconds.",
            &["seg-1", "seg-4", "seg-5"],
            market_middle,
            &[
                ("draft.query", "segment seg-2"),
                (
                    "draft.apply",
                    r#"{"expected_revision":0,"requests":[
                {"op":"trim","segment_id":"seg-2","edge":"start","time":8000000},
                {"op":"trim","segment_id":"seg-2","edge":"end","time":10000000}]}"#,
                ),
            ],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use cutlass_agent::LocalModel;

    use super::{Case, cases, scripted};
    use crate::run::{Ran, run_case};

    fn case(id: &str) -> Case {
        cases().into_iter().find(|case| case.id == id).unwrap()
    }

    /// `case` asked of a model that makes `calls` and answers `answer`.
    fn turn(case: &Case, calls: &[(&str, &str)], answer: &str) -> Ran {
        let helper = || Ok::<_, String>(LocalModel::scripted(Vec::new()));
        run_case(case, scripted(calls, answer), helper, 32).unwrap()
    }

    #[test]
    fn there_are_enough_cases_and_their_ids_differ() {
        let all = cases();
        assert!(all.len() >= 25, "{} cases", all.len());
        let ids: HashSet<&str> = all.iter().map(|case| case.id).collect();
        assert_eq!(ids.len(), all.len());
        for case in &all {
            assert!(
                !case.reference.is_empty(),
                "{} has no reference turn",
                case.id
            );
        }
    }

    #[test]
    fn every_reference_turn_passes_with_no_tool_error() {
        let mut failed = Vec::new();
        for case in cases() {
            let helper = || Ok::<_, String>(LocalModel::scripted(Vec::new()));
            let ran = run_case(&case, case.reference_model(), helper, 32).unwrap();
            if !ran.passed() || ran.stats.errors > 0 {
                let results: Vec<String> = ran
                    .messages
                    .iter()
                    .map(|message| format!("{message:?}"))
                    .collect();
                failed.push(format!(
                    "{}: {} ({} errors)\n{}",
                    case.id,
                    ran.reason(),
                    ran.stats.errors,
                    results.join("\n")
                ));
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n\n"));
    }

    #[test]
    fn saying_done_without_doing_anything_fails_every_case() {
        let passed: Vec<&str> = cases()
            .iter()
            .filter(|case| turn(case, &[], "Done.").passed())
            .map(|case| case.id)
            .collect();
        assert!(passed.is_empty(), "{passed:?} pass on no edit");
    }

    #[test]
    fn black_and_white_over_the_whole_video_is_not_this_clip() {
        let ran = turn(
            &case("black-and-white"),
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"add_filter","track_id":"filters","segment_id":"look-1","material_id":"look-1-filter","start":0,"duration":20000000,"filter_id":"look/mono"}]}"#,
            )],
            "Done.",
        );
        assert!(!ran.passed(), "{}", ran.reason());
    }

    #[test]
    fn cutting_a_short_pause_too_fails() {
        // The two long pauses, and the 0.8 s one after "clear" as well.
        let ran = turn(
            &case("remove-pauses"),
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[
                {"op":"split","segment_id":"seg-1","at":17600000,"right_id":"seg-1f"},
                {"op":"split","segment_id":"seg-1f","at":18200000,"right_id":"seg-1g"},
                {"op":"remove","segment_id":"seg-1f"},
                {"op":"split","segment_id":"seg-1","at":10500000,"right_id":"seg-1b"},
                {"op":"split","segment_id":"seg-1b","at":13800000,"right_id":"seg-1c"},
                {"op":"remove","segment_id":"seg-1b"},
                {"op":"split","segment_id":"seg-1","at":3100000,"right_id":"seg-1d"},
                {"op":"split","segment_id":"seg-1d","at":4900000,"right_id":"seg-1e"},
                {"op":"remove","segment_id":"seg-1d"}]}"#,
            )],
            "Done.",
        );
        assert_eq!(ran.stats.errors, 0, "{:?}", ran.messages);
        assert!(!ran.passed());
        assert!(ran.reason().contains("long pauses"), "{}", ran.reason());
    }

    #[test]
    fn cutting_into_a_word_fails() {
        let ran = turn(
            &case("remove-pauses"),
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[
                {"op":"split","segment_id":"seg-1","at":10000000,"right_id":"seg-1b"},
                {"op":"split","segment_id":"seg-1b","at":13800000,"right_id":"seg-1c"},
                {"op":"remove","segment_id":"seg-1b"}]}"#,
            )],
            "Done.",
        );
        assert!(ran.reason().contains("was cut"), "{}", ran.reason());
    }

    #[test]
    fn turning_down_a_clip_instead_of_the_music_fails() {
        let ran = turn(
            &case("music-down"),
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_volume","segment_id":"seg-2","volume":0.3}]}"#,
            )],
            "Done.",
        );
        assert!(!ran.passed());
        assert!(ran.reason().contains("seg-2"), "{}", ran.reason());
    }

    #[test]
    fn one_caption_for_the_whole_talk_fails() {
        let ran = turn(
            &case("captions"),
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"add_text","track_id":"captions","segment_id":"cap-1","material_id":"cap-1-text","start":0,"duration":20000000,"content":"Hi everyone welcome back to the channel today we are making jollof rice the way my grandmother made it first wash the rice until the water runs clear then set it aside","face":"Inter[opsz,wght].ttf"}]}"#,
            )],
            "Done.",
        );
        assert_eq!(ran.stats.errors, 0, "{:?}", ran.messages);
        assert!(!ran.passed(), "{}", ran.reason());
    }

    #[test]
    fn a_question_answered_with_an_edit_fails() {
        let ran = turn(
            &case("how-long"),
            &[(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"set_project_name","name":"Twenty"}]}"#,
            )],
            "The video is 20 seconds long.",
        );
        assert!(ran.reason().contains("only a question"), "{}", ran.reason());
    }

    #[test]
    fn a_turn_the_model_never_finishes_fails_even_with_the_right_edit() {
        let rename = case("rename");
        let helper = || Ok::<_, String>(LocalModel::scripted(Vec::new()));
        // The edit, then no answer: the runner runs out of steps.
        let model = LocalModel::scripted(super::rounds(rename.reference));
        let ran = run_case(&rename, model, helper, 32).unwrap();
        assert!(ran.verdict.is_ok());
        assert!(!ran.passed());
        assert!(ran.reason().contains("stopped"), "{}", ran.reason());
    }
}
