//! Hostile and broken files fail closed: an error, never a panic, and no
//! frame past the limits.

use cutlass_lottie::limits::{MAX_BYTES, MAX_COPIES, MAX_DEPTH, MAX_LAYERS, MAX_PATH_POINTS};
use cutlass_lottie::{Animation, LottieError, rasterize};

const STICKER: &str = include_str!("fixtures/sticker.json");

fn header(layers: &str) -> String {
    format!(r#"{{"w":64,"h":64,"fr":30,"ip":0,"op":30,"layers":{layers}}}"#)
}

#[test]
fn bytes_that_are_not_an_animation_are_refused() {
    for bad in [
        &b""[..],
        b"not json",
        b"[1, 2, 3]",
        b"{\"w\": 10}",
        b"{\"w\": 10, \"h\": 10, \"fr\": 30, \"ip\": 0}",
        b"{\"w\": 0, \"h\": 10, \"fr\": 30, \"ip\": 0, \"op\": 10}",
        b"{\"w\": 1e9, \"h\": 10, \"fr\": 30, \"ip\": 0, \"op\": 10}",
        b"{\"w\": 10, \"h\": 10, \"fr\": 0, \"ip\": 0, \"op\": 10}",
        b"{\"w\": 10, \"h\": 10, \"fr\": 30, \"ip\": 10, \"op\": 10}",
        b"{\"w\": \"10\", \"h\": 10, \"fr\": 30, \"ip\": 0, \"op\": 10}",
        b"\xff\xfe\x00",
    ] {
        assert!(
            Animation::parse(bad).is_err(),
            "{:?}",
            String::from_utf8_lossy(bad)
        );
    }
}

#[test]
fn every_cut_of_a_good_file_fails_or_draws_without_a_panic() {
    let bytes = STICKER.as_bytes();
    for end in 0..bytes.len() {
        if let Ok(animation) = Animation::parse(&bytes[..end]) {
            let _ = animation.scene(10.0, 32, 32).map(|scene| rasterize(&scene));
        }
    }
}

#[test]
fn wrong_types_everywhere_are_skipped_not_trusted() {
    let text = header(
        r##"[
        "a string",
        {"ty": 4, "ks": "nope", "shapes": {"not": "a list"}},
        {"ty": 4, "ip": 0, "op": 30, "ks": {"p": {"k": "x"}, "s": {"a": 1, "k": [{"t": "0"}]}},
         "shapes": [
            {"ty": "gr", "it": "nope"},
            {"ty": "sh", "ks": {"k": {"v": "nope"}}},
            {"ty": "sh", "ks": {"k": {"c": true, "v": [[1], [2, 3, 4], "x"], "i": [], "o": null}}},
            {"ty": "rc", "p": {"k": [1e308, -1e308]}, "s": {"k": [1e308, 1e308]}},
            {"ty": "el", "s": {"k": []}},
            {"ty": "sr", "pt": {"k": -5}, "or": {"k": 1e300}},
            {"ty": "fl", "c": {"k": "red"}},
            {"ty": "st", "w": {"k": -3}, "d": [{"n": "d", "v": {"k": 0}}, {"n": "x"}]},
            {"ty": "gf", "g": {"p": 1e9, "k": {"k": [0, 1]}}},
            {"ty": "tm", "s": {"k": "a"}, "e": {"k": 1e308}, "o": {"k": -1e308}},
            {"ty": "rp", "c": {"k": 1e12}, "tr": 7},
            {"ty": "fl", "c": {"k": [300, 2, 0.5]}, "o": {"k": 1e9}}
         ]},
        {"ty": 0, "refId": "missing"},
        {"ty": 1, "sc": "#zzzzzz", "sw": -10, "sh": 1e308, "ip": 0, "op": 30},
        {"ty": 2, "refId": "image"},
        {"ty": 5, "t": {}}
    ]"##,
    );
    let animation = Animation::parse(text.as_bytes()).expect("odd values are skipped");
    for at in [-1e308, -1.0, 0.0, 15.0, 1e308, f64::NAN] {
        match animation.scene(at, 64, 64) {
            Ok(scene) => {
                let _ = rasterize(&scene);
            }
            Err(error) => assert!(matches!(error, LottieError::Limit(_)), "{error}"),
        }
    }
}

#[test]
fn a_file_past_the_byte_limit_is_refused_unread() {
    let big = vec![b' '; MAX_BYTES + 1];
    assert_eq!(Animation::parse(&big), Err(LottieError::Limit("file size")));
}

#[test]
fn too_many_layers_are_refused() {
    let layer = r#"{"ty":3,"ip":0,"op":30,"ks":{}}"#;
    let layers = vec![layer; MAX_LAYERS + 1].join(",");
    let text = header(&format!("[{layers}]"));
    assert_eq!(
        Animation::parse(text.as_bytes()),
        Err(LottieError::Limit("layers"))
    );
}

#[test]
fn groups_nested_too_deep_are_refused() {
    let mut shapes = r#"{"ty":"rc","p":{"k":[0,0]},"s":{"k":[4,4]}}"#.to_owned();
    for _ in 0..=MAX_DEPTH + 1 {
        shapes = format!(r#"{{"ty":"gr","it":[{shapes}]}}"#);
    }
    let text = header(&format!(
        r#"[{{"ty":4,"ip":0,"op":30,"ks":{{}},"shapes":[{shapes}]}}]"#
    ));
    assert_eq!(
        Animation::parse(text.as_bytes()),
        Err(LottieError::Limit("nesting depth"))
    );
}

#[test]
fn json_nested_past_the_parser_limit_is_refused() {
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    let text = header(&deep);
    assert!(matches!(
        Animation::parse(text.as_bytes()),
        Err(LottieError::Json(_))
    ));
}

#[test]
fn a_path_with_too_many_points_is_refused() {
    let points = vec!["[0,0]"; MAX_PATH_POINTS + 1].join(",");
    let text = header(&format!(
        r#"[{{"ty":4,"ip":0,"op":30,"ks":{{}},"shapes":[{{"ty":"sh","ks":{{"k":{{"c":true,"v":[{points}]}}}}}}]}}]"#
    ));
    assert_eq!(
        Animation::parse(text.as_bytes()),
        Err(LottieError::Limit("points in a path"))
    );
}

#[test]
fn a_precomposition_that_holds_itself_stops_at_the_depth_limit() {
    let text = r#"{"w":64,"h":64,"fr":30,"ip":0,"op":30,
        "assets":[{"id":"loop","layers":[
            {"ty":0,"refId":"loop","ip":0,"op":30,"ks":{}},
            {"ty":4,"ip":0,"op":30,"ks":{},"shapes":[
                {"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}},{"ty":"fl","c":{"k":[1,0,0,1]}}]}]}],
        "layers":[{"ty":0,"refId":"loop","ip":0,"op":30,"ks":{}}]}"#;
    let animation = Animation::parse(text.as_bytes()).unwrap();
    assert_eq!(
        animation.scene(0.0, 64, 64),
        Err(LottieError::Limit("nesting depth"))
    );
}

#[test]
fn precompositions_that_fan_out_stop_at_the_frame_layer_limit() {
    // Ten layers of the next comp in each of eight comps: 10^8 instances.
    let mut assets = Vec::new();
    for level in 0..8 {
        let layer = if level == 7 {
            r#"{"ty":4,"ip":0,"op":30,"ks":{},"shapes":[{"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}},{"ty":"fl","c":{"k":[1,0,0,1]}}]}"#.to_owned()
        } else {
            format!(
                r#"{{"ty":0,"refId":"c{}","ip":0,"op":30,"ks":{{}}}}"#,
                level + 1
            )
        };
        let layers = vec![layer; 10].join(",");
        assets.push(format!(r#"{{"id":"c{level}","layers":[{layers}]}}"#));
    }
    let text = format!(
        r#"{{"w":64,"h":64,"fr":30,"ip":0,"op":30,"assets":[{}],
            "layers":[{{"ty":0,"refId":"c0","ip":0,"op":30,"ks":{{}}}}]}}"#,
        assets.join(",")
    );
    let animation = Animation::parse(text.as_bytes()).unwrap();
    assert_eq!(
        animation.scene(0.0, 64, 64),
        Err(LottieError::Limit("layers in a frame"))
    );
}

/// One shape layer: an empty group, then a repeater of each count in
/// `copies`, each repeating everything before it.
fn repeaters_over_nothing(copies: &[u32]) -> String {
    let mut shapes = r#"{"ty":"gr","it":[]}"#.to_owned();
    for count in copies {
        shapes.push_str(&format!(r#",{{"ty":"rp","c":{{"k":{count}}}}}"#));
    }
    header(&format!(
        r#"[{{"ty":4,"ip":0,"op":30,"ks":{{}},"shapes":[{shapes}]}}]"#
    ))
}

#[test]
fn repeaters_that_draw_nothing_stop_at_the_frame_item_limit() {
    // Nothing is drawn, so the draw and edge limits never count: the walk
    // itself is what multiplies. A million copies is already refused, and
    // a thousand million (under 700 bytes of file) costs no more to refuse.
    for copies in [&[1000, 1000][..], &[1000, 1000, 1000], &[1000; 8]] {
        let text = repeaters_over_nothing(copies);
        assert!(text.len() < 1024);
        let animation = Animation::parse(text.as_bytes()).unwrap();
        assert_eq!(
            animation.scene(0.0, 64, 64),
            Err(LottieError::Limit("shape items in a frame")),
            "{copies:?}"
        );
    }
}

#[test]
fn a_full_repeater_of_a_drawn_group_is_within_the_frame_item_limit() {
    // The most copies one repeater makes, of a group of twenty rectangles
    // and a fill: a heavy sticker that is still a sticker.
    let rectangles = vec![r#"{"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}}"#; 20].join(",");
    let text = header(&format!(
        r#"[{{"ty":4,"ip":0,"op":30,"ks":{{}},"shapes":[
            {{"ty":"gr","it":[{rectangles},{{"ty":"fl","c":{{"k":[1,0,0,1]}}}}]}},
            {{"ty":"rp","c":{{"k":{MAX_COPIES}}},"tr":{{"p":{{"k":[0.01,0]}}}}}}]}}]"#
    ));
    let animation = Animation::parse(text.as_bytes()).unwrap();
    let scene = animation.scene(0.0, 64, 64).unwrap();
    assert!(rasterize(&scene).iter().any(|value| *value != 0));
    // Two repeaters over nothing that stay small are fine too.
    let text = repeaters_over_nothing(&[100, 100]);
    assert!(
        Animation::parse(text.as_bytes())
            .unwrap()
            .scene(0.0, 64, 64)
            .is_ok()
    );
}

/// One shape layer holding `shapes`.
fn shape_layer(shapes: &str) -> String {
    header(&format!(
        r#"[{{"ty":4,"ip":0,"op":30,"ks":{{}},"shapes":[{shapes}]}}]"#
    ))
}

const SEGMENTS: LottieError = LottieError::Limit("path segments in a frame");

#[test]
fn repeated_stars_that_no_paint_draws_stop_at_the_frame_segment_limit() {
    // A star is one item and up to two thousand curve segments, and with
    // no paint the draw and edge limits never count. 124,000 of them stay
    // under the item limit and would hold about 16 GB of paths.
    for (star, copies) in [
        (r#"{"ty":"sr","pt":{"k":1000}}"#, [1000, 124]),
        (
            r#"{"ty":"sr","sy":1,"pt":{"k":1000},"or":{"k":9},"ir":{"k":4}}"#,
            [1000, 120],
        ),
        (
            r#"{"ty":"sr","sy":1,"pt":{"k":1000},"or":{"k":50},"ir":{"k":20}}"#,
            [1000, 30],
        ),
        (
            r#"{"ty":"sr","sy":2,"pt":{"k":1000},"or":{"k":50}}"#,
            [1000, 1000],
        ),
    ] {
        let text = shape_layer(&format!(
            r#"{star},{{"ty":"rp","c":{{"k":{}}}}},{{"ty":"rp","c":{{"k":{}}}}}"#,
            copies[0], copies[1]
        ));
        assert!(text.len() < 400, "{}", text.len());
        let animation = Animation::parse(text.as_bytes()).unwrap();
        assert_eq!(animation.scene(0.0, 64, 64), Err(SEGMENTS), "{star}");
    }
    // A long drawn path in place of the star is no different.
    let points = vec!["[0,0]"; MAX_PATH_POINTS].join(",");
    let text = shape_layer(&format!(
        r#"{{"ty":"sh","ks":{{"k":{{"c":true,"v":[{points}],"i":[{points}],"o":[{points}]}}}}}},
           {{"ty":"rp","c":{{"k":1000}}}}"#
    ));
    let animation = Animation::parse(text.as_bytes()).unwrap();
    assert_eq!(animation.scene(0.0, 64, 64), Err(SEGMENTS));
}

#[test]
fn trims_over_many_repeated_paths_stop_at_the_frame_segment_limit() {
    // Each trim is one item and measures every path above it.
    let rectangle = r#"{"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}}"#;
    let repeaters = r#"{"ty":"rp","c":{"k":1000}},{"ty":"rp","c":{"k":100}}"#;
    for mode in [1, 2] {
        let trim = format!(r#"{{"ty":"tm","s":{{"k":0}},"e":{{"k":99}},"m":{mode}}}"#);
        let trims = vec![trim; 10].join(",");
        let text = shape_layer(&format!("{rectangle},{repeaters},{trims}"));
        assert!(text.len() < 1024, "{}", text.len());
        let animation = Animation::parse(text.as_bytes()).unwrap();
        assert_eq!(animation.scene(0.0, 64, 64), Err(SEGMENTS), "mode {mode}");
    }
}

#[test]
fn many_paints_over_many_repeated_paths_stop_at_the_frame_segment_limit() {
    // Each paint keeps its own list of the paths above it. The rectangles
    // have no height, so they make no edge for the edge limit to count.
    let rectangle = r#"{"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,0]}}"#;
    let repeaters = r#"{"ty":"rp","c":{"k":1000}},{"ty":"rp","c":{"k":100}}"#;
    let fills = vec![r#"{"ty":"fl","c":{"k":[1,0,0,1]}}"#; 20_000].join(",");
    let text = shape_layer(&format!("{rectangle},{repeaters},{fills}"));
    let animation = Animation::parse(text.as_bytes()).unwrap();
    assert_eq!(animation.scene(0.0, 64, 64), Err(SEGMENTS));
}

#[test]
fn a_trimmed_and_twice_painted_heavy_shape_is_within_the_frame_segment_limit() {
    // A thousand stars of fifty corners, trimmed and filled twice:
    // far more than a sticker holds, and still drawn.
    let text = shape_layer(
        r#"{"ty":"gr","it":[
            {"ty":"sr","sy":1,"p":{"k":[32,32]},"pt":{"k":25},"or":{"k":20},"ir":{"k":8}},
            {"ty":"rp","c":{"k":1000},"tr":{"r":{"k":0.1}}}]},
           {"ty":"tm","s":{"k":0},"e":{"k":80}},
           {"ty":"fl","c":{"k":[0,0,1,1]},"o":{"k":50}},
           {"ty":"fl","c":{"k":[1,0,0,1]}}"#,
    );
    let animation = Animation::parse(text.as_bytes()).unwrap();
    let scene = animation.scene(0.0, 64, 64).unwrap();
    assert!(rasterize(&scene).iter().any(|value| *value != 0));
}

#[test]
fn repeaters_inside_repeaters_stop_at_the_draw_limit() {
    let mut shapes =
        r#"{"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}},{"ty":"fl","c":{"k":[1,0,0,1]}}"#.to_owned();
    for _ in 0..3 {
        shapes = format!(
            r#"{{"ty":"gr","it":[{shapes},{{"ty":"rp","c":{{"k":1000}},"tr":{{"p":{{"k":[1,0]}}}}}}]}}"#
        );
    }
    let text = header(&format!(
        r#"[{{"ty":4,"ip":0,"op":30,"ks":{{}},"shapes":[{shapes}]}}]"#
    ));
    let animation = Animation::parse(text.as_bytes()).unwrap();
    assert_eq!(
        animation.scene(0.0, 64, 64),
        Err(LottieError::Limit("draws in a frame"))
    );
}

#[test]
fn a_parent_loop_draws_without_hanging() {
    let text = header(
        r#"[{"ty":4,"ind":1,"parent":2,"ip":0,"op":30,"ks":{"p":{"k":[1,0]}},
             "shapes":[{"ty":"rc","p":{"k":[8,8]},"s":{"k":[4,4]}},{"ty":"fl","c":{"k":[1,0,0,1]}}]},
            {"ty":3,"ind":2,"parent":1,"ip":0,"op":30,"ks":{"p":{"k":[1,0]}}}]"#,
    );
    let animation = Animation::parse(text.as_bytes()).unwrap();
    let scene = animation.scene(0.0, 64, 64).unwrap();
    // Each layer's chain stops where it comes round: the square moves 2.
    let bytes = rasterize(&scene);
    let at = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
    assert_eq!(at(9, 8), 255);
    assert_eq!(at(6, 8), 0);
}

/// A level line dashed: a rectangle with no height under two repeaters,
/// stroked with a pen and a dash pattern far finer than a pixel. Every
/// edge is level, so nothing reaches the edge limit.
fn dashed_level_lines(copies: u32) -> String {
    shape_layer(&format!(
        r#"{{"ty":"rc","p":{{"k":[8,8]}},"s":{{"k":[60,0]}}}},
           {{"ty":"rp","c":{{"k":1000}}}},
           {{"ty":"rp","c":{{"k":{copies}}}}},
           {{"ty":"st","w":{{"k":1e-30}},"c":{{"k":[1,0,0,1]}},
             "d":[{{"n":"d","v":{{"k":0.002}}}},{{"n":"g","v":{{"k":0.002}}}}]}}"#
    ))
}

const GEOMETRY: LottieError = LottieError::Limit("geometry in a frame");

/// Why the first frame of the file `text` is refused, if it is read and
/// then refused.
fn refusal(text: &str) -> Option<LottieError> {
    let animation = Animation::parse(text.as_bytes()).ok()?;
    animation.scene(0.0, 64, 64).err()
}

#[test]
fn dashes_cut_from_level_lines_stop_at_the_frame_work_limit() {
    for copies in [2, 50, 100] {
        let text = dashed_level_lines(copies);
        assert!(text.len() < 700, "{} bytes", text.len());
        assert_eq!(refusal(&text), Some(GEOMETRY));
    }
}

#[test]
fn a_round_dotted_stroke_squashed_flat_stops_at_the_frame_work_limit() {
    // A layer with no height: every dot's edges are level. The pen is
    // wide, so each dot's round cap is cut into the most points.
    let text = header(
        r#"[{"ty":4,"ip":0,"op":30,"ks":{"s":{"k":[100,0]}},"shapes":[
            {"ty":"el","p":{"k":[32,32]},"s":{"k":[60,60]}},
            {"ty":"st","w":{"k":100000},"lc":2,"c":{"k":[1,0,0,1]},
             "d":[{"n":"d","v":{"k":0}},{"n":"g","v":{"k":0.004}}]}]}]"#,
    );
    assert_eq!(refusal(&text), Some(GEOMETRY));
}

#[test]
fn level_masks_under_many_precompositions_stop_at_the_frame_work_limit() {
    // Each cubic of the mask bends far enough to be cut into the most
    // lines, and every point has the same height.
    let points = 2_000;
    let list = |item: &str| vec![item; points].join(",");
    let mask = format!(
        r#"{{"mode":"a","pt":{{"a":0,"k":{{"c":true,"v":[{}],"i":[{}],"o":[{}]}}}}}}"#,
        list("[0,0]"),
        list("[0,0]"),
        list("[99999,0]"),
    );
    let many =
        |id: &str| vec![format!(r#"{{"ty":0,"ip":0,"op":30,"refId":"{id}"}}"#); 99].join(",");
    let text = format!(
        r#"{{"w":512,"h":512,"fr":30,"ip":0,"op":30,
            "assets":[
              {{"id":"A","layers":[{{"ty":4,"ip":0,"op":30,"shapes":[],"masksProperties":[{mask}]}}]}},
              {{"id":"B","layers":[{}]}}],
            "layers":[{}]}}"#,
        many("A"),
        many("B"),
    );
    assert_eq!(refusal(&text), Some(GEOMETRY));
}

#[test]
fn many_instances_of_a_precomposition_of_unseen_layers_stop_at_the_frame_work_limit() {
    // Four thousand layers, none in range, each following the one before.
    let inside: Vec<String> = (0..4_000)
        .map(|at| {
            format!(
                r#"{{"ty":3,"ind":{},"parent":{at},"ip":100,"op":200}}"#,
                at + 1
            )
        })
        .collect();
    let instances = vec![r#"{"ty":0,"ip":0,"op":30,"refId":"A"}"#; 90].join(",");
    let text = format!(
        r#"{{"w":64,"h":64,"fr":30,"ip":0,"op":30,
            "assets":[{{"id":"A","layers":[{}]}}],"layers":[{instances}]}}"#,
        inside.join(","),
    );
    assert_eq!(refusal(&text), Some(GEOMETRY));
}

#[test]
fn a_dashed_round_stroke_that_is_seen_is_within_the_frame_work_limit() {
    // A hundred dashed rings with round caps and joins, as a busy sticker
    // may hold: drawn, not refused.
    let text = shape_layer(
        r#"{"ty":"el","p":{"k":[32,32]},"s":{"k":[56,56]}},
           {"ty":"rp","c":{"k":100},"tr":{"s":{"k":[98,98]},"a":{"k":[32,32]}}},
           {"ty":"st","w":{"k":2},"lc":2,"lj":2,"c":{"k":[1,0,0,1]},
            "d":[{"n":"d","v":{"k":2}},{"n":"g","v":{"k":2}}]}"#,
    );
    let animation = Animation::parse(text.as_bytes()).unwrap();
    let scene = animation.scene(0.0, 512, 512).unwrap();
    assert!(!scene.items.is_empty());
}

#[test]
fn trims_over_paths_a_trim_left_empty_stop_at_the_frame_segment_limit() {
    // The first trim leaves a hundred thousand paths with nothing in
    // them; each trim after it still visits every one.
    let trims = vec![r#"{"ty":"tm","s":{"k":10},"e":{"k":20}}"#; 2_000].join(",");
    let text = shape_layer(&format!(
        r#"{{"ty":"rc","p":{{"k":[8,8]}},"s":{{"k":[6,6]}}}},
           {{"ty":"rp","c":{{"k":1000}}}},
           {{"ty":"rp","c":{{"k":100}}}},
           {{"ty":"tm","s":{{"k":0}},"e":{{"k":0}}}},{trims}"#
    ));
    assert_eq!(refusal(&text), Some(SEGMENTS));
}
