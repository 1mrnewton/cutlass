use super::*;

use cutlass_i18n::{Language, within};
use egui::epaint::text::{FontInsert, FontPriority, InsertFontFamily, Row};
use egui::text::{ByteIndex, LayoutSection, TextFormat, TextWrapping};
use egui::{Event, FontData, FontFamily, Key, Modifiers, PointerButton, RawInput};

/// Every Arabic and Hebrew letter, each a box of its own width.
const LETTERS: &[u8] = include_bytes!("../../../../crates/font/fixtures/right-to-left.ttf");
const DEVANAGARI: &[u8] = include_bytes!("../../../../crates/font/fixtures/devanagari-two.ttf");
const HAN: &[u8] = include_bytes!("../../../../crates/font/fixtures/han.ttf");

const SIZE: f32 = 20.0;

fn language(tag: &str) -> Language {
    Language::from_tag(tag).unwrap()
}

fn context() -> Context {
    let ctx = Context::default();
    for (name, bytes) in [("letters", LETTERS), ("hindi", DEVANAGARI), ("han", HAN)] {
        ctx.add_font(FontInsert::new(
            name,
            FontData::from_static(bytes),
            vec![InsertFontFamily {
                family: FontFamily::Proportional,
                priority: FontPriority::Lowest,
            }],
        ));
    }
    ctx
}

fn input(events: Vec<Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 700.0))),
        events,
        ..Default::default()
    }
}

/// The galleys one frame hands over.
fn frame(ctx: &Context, draw: impl FnMut(&mut Ui)) -> Vec<Arc<Galley>> {
    fn add(shape: &Shape, found: &mut Vec<Arc<Galley>>) {
        match shape {
            Shape::Text(text) => found.push(text.galley.clone()),
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| add(shape, found)),
            _ => {}
        }
    }
    let mut output = ctx.run_ui(input(vec![]), draw);
    output.textures_delta.clear();
    let mut found = Vec::new();
    for clipped in &output.shapes {
        add(&clipped.shape, &mut found);
    }
    found
}

/// What a frame draws for `job`, and what egui alone laid out.
fn drawn(ctx: &Context, job: &LayoutJob) -> (Arc<Galley>, Arc<Galley>) {
    install(ctx);
    let mut own = None;
    let found = frame(ctx, |ui| {
        let galley = ui.fonts_mut(|fonts| fonts.layout_job(job.clone()));
        own = Some(galley.clone());
        ui.painter()
            .galley(pos2(10.0, 10.0), galley, Color32::WHITE);
    });
    (found[0].clone(), own.unwrap())
}

fn simple(text: &str, width: f32) -> LayoutJob {
    LayoutJob::simple(
        text.to_owned(),
        FontId::proportional(SIZE),
        Color32::WHITE,
        width,
    )
}

/// The characters a row draws, from left to right, the spaces between them
/// included.
fn seen(row: &Row) -> String {
    let mut from = f32::NEG_INFINITY;
    row.glyphs
        .iter()
        .filter(|glyph| !glyph.uv_rect.is_nothing() || glyph.chr.is_whitespace())
        .map(|glyph| {
            assert!(glyph.pos.x >= from, "{:?} goes back", glyph.chr);
            from = glyph.pos.x;
            glyph.chr
        })
        .collect()
}

fn rows(galley: &Galley) -> Vec<String> {
    galley.rows.iter().map(|row| seen(&row.row)).collect()
}

/// What an English window shows for a text on one line.
fn line(text: &str) -> String {
    rows(&drawn(&context(), &simple(text, f32::INFINITY)).0).join("\n")
}

fn turned(text: &str) -> String {
    text.chars().rev().collect()
}

#[test]
fn an_arabic_sentence_is_read_from_the_right() {
    let text = "احفظ الملف قبل الخروج";
    assert_eq!(line(text), turned(text));
    // Its end stands on the left, with the sign that ends it.
    assert_eq!(line("هل تريد الحفظ؟"), "؟ظفحلا ديرت له");
    assert_eq!(line("تم الحفظ."), ".ظفحلا مت");
    // What the words are kept apart by belongs to no word.
    assert_eq!(line("صورة، صوت"), "توص ،ةروص");
}

#[test]
fn numbers_names_and_files_keep_their_own_way() {
    assert_eq!(line("بقي 12 ملف"), "فلم 12 يقب");
    assert_eq!(line("اكتمل 45%"), "%45 لمتكا");
    // After a Hebrew word the sign stays behind its number.
    assert_eq!(line("הושלם 45%"), "45% םלשוה");
    assert_eq!(line("بصيغة MP4 فقط"), "طقف MP4 ةغيصب");
    assert_eq!(line("فتح my clip-2.mov الآن"), "نآلا my clip-2.mov حتف");
    // Two numbers with a sign between them are two words to the reader's eye,
    // unless a message keeps them together, as it does what it is filled with.
    assert_eq!(line("الدقة 1920×1080"), "1080×1920 ةقدلا");
    assert_eq!(line("الدقة \u{2068}1920×1080\u{2069}"), "1920×1080 ةقدلا");
    // Arabic's own digits, which its face would turn round with the word.
    assert_eq!(line("بقي ١٢٣ ملف"), "فلم ١٢٣ يقب");
    assert_eq!(line("ملف١٢"), "١٢فلم");
}

#[test]
fn brackets_are_turned_with_the_words_around_them() {
    assert_eq!(line("صوت (جديد)"), "(ديدج) توص");
    assert_eq!(line("صوت [جديد]"), "[ديدج] توص");
    assert_eq!(line("«صوت»"), "«توص»");
    // Around Latin words they still face what they hold.
    assert_eq!(line("ملف (MP4) جديد"), "ديدج (MP4) فلم");
    assert_eq!(line("صوت ("), ") توص");
}

#[test]
fn hebrew_is_read_from_the_right_too() {
    assert_eq!(line("שמירת הקובץ"), "ץבוקה תרימש");
    assert_eq!(
        line("ייצוא (MP4) 30%"),
        "30% (MP4) אוצייי".replace("ייי", "יי")
    );
}

#[test]
fn an_english_line_keeps_its_order_around_an_arabic_name() {
    assert_eq!(line("Delete “مقطع أول” now?"), "Delete “لوأ عطقم” now?");
    assert_eq!(line("مقطع.mp4"), "mp4.عطقم");
    assert_eq!(line("clip مقطع 2.mp4"), "clip 2 عطقم.mp4");
    // In a window that runs right to left the line does too.
    within(language("ar"), || {
        assert_eq!(line("clip مقطع"), "عطقم clip");
        assert_eq!(line("clip (2)"), "clip (2)");
    });
}

#[test]
fn vowel_marks_stay_on_their_letters() {
    let ctx = context();
    let (plain, _) = drawn(&ctx, &simple("كتب ملف", f32::INFINITY));
    let (marked, _) = drawn(&ctx, &simple("كَتَبَ مَلَف", f32::INFINITY));
    let letters = |galley: &Galley| -> Vec<(char, f32)> {
        let glyphs = &galley.rows[0].glyphs;
        glyphs
            .iter()
            .filter(|glyph| glyph.advance_width > 0.0)
            .map(|glyph| (glyph.chr, glyph.pos.x))
            .collect()
    };
    // The letters stand where they do without marks.
    assert_eq!(letters(&plain), letters(&marked));
    let row = &marked.rows[0];
    let marks: Vec<f32> = row
        .glyphs
        .iter()
        .filter(|glyph| glyph.advance_width == 0.0 && !glyph.uv_rect.is_nothing())
        .map(|glyph| glyph.pos.x)
        .collect();
    assert_eq!(marks.len(), 5);
    let cell = |mark: f32| {
        let mut wide = row.glyphs.iter().filter(|glyph| glyph.advance_width > 0.0);
        wide.any(|glyph| {
            let own = glyph.pos.x - 1.0..=glyph.pos.x + glyph.advance_width + 1.0;
            glyph.chr != ' ' && own.contains(&mark)
        })
    };
    for mark in marks {
        assert!(cell(mark), "{mark}");
    }
}

const PARAGRAPH: &str = "سيتم حفظ المشروع (الجديد) في المجلد project files على هذا الجهاز، \
                         ثم يبدأ التصدير بدقة 1080p وبصيغة MP4 حتى يكتمل 100% منه.";

#[test]
fn every_row_of_a_wrapped_paragraph_is_ordered() {
    let ctx = context();
    for width in [160.0, 220.0, 330.0, 500.0] {
        let (galley, own) = drawn(&ctx, &simple(PARAGRAPH, width));
        assert!(galley.rows.len() > 2);
        assert_eq!(galley.rows.len(), own.rows.len());
        // egui says where the rows end: at spaces, so a row holds as many
        // words as it has spaces.
        let characters: Vec<char> = PARAGRAPH.chars().collect();
        let mut start = 0;
        let ranges: Vec<_> = own
            .rows
            .iter()
            .map(|row| {
                let spaces = row.glyphs.iter().filter(|glyph| glyph.chr == ' ').count();
                let mut left = spaces;
                let from = start;
                while start < characters.len() && left > 0 {
                    left -= usize::from(characters[start] == ' ');
                    start += 1;
                }
                if row.glyphs.last().is_some_and(|glyph| glyph.chr != ' ') {
                    start = characters.len();
                }
                from..start
            })
            .collect();
        let orders = cutlass_text::line_orders(PARAGRAPH, None, &ranges);
        for (row, order) in galley.rows.iter().zip(orders) {
            let expected: String = order
                .iter()
                .map(|&(index, level)| match characters[index] {
                    character if level % 2 == 1 => cutlass_text::mirrored(character),
                    character => character,
                })
                .collect();
            // The two letters are one glyph.
            assert_eq!(seen(&row.row), expected.replace("fi", "f"));
            // It starts at the right edge, where the reader does.
            let right = row.pos.x + row.size.x;
            assert!((right - galley.rect.right()).abs() <= 1.0, "{right}");
            assert!(row.pos.x + row.size.x <= width + 1.0);
        }
        for (row, own) in galley.rows.iter().zip(&own.rows) {
            assert_eq!((row.pos.y, row.size.y), (own.pos.y, own.size.y));
        }
    }
}

#[test]
fn a_word_that_fills_more_than_a_row_loses_no_letter() {
    let ctx = context();
    let word = "بتثجحخدذرزسشصضطظعغفقكلمنهوي";
    let (galley, own) = drawn(&ctx, &simple(word, 100.0));
    assert!(galley.rows.len() > 2);
    assert_eq!(galley.rows.len(), own.rows.len());
    let read: String = rows(&galley).iter().map(|row| turned(row)).collect();
    assert_eq!(read, word);
    // Latin letters and marks around it are matched one by one.
    let mixed = "abcdefghijklmnop‏بتثجحخدذرزسشصabcdefghijklmnop";
    let (galley, _) = drawn(&ctx, &simple(mixed, 100.0));
    let count: usize = rows(&galley).iter().map(|row| row.chars().count()).sum();
    assert_eq!(count, mixed.chars().count() - 1);
}

#[test]
fn a_gap_between_words_is_eguis_own_space() {
    for pixels in [1.0, 1.25, 2.0] {
        let ctx = context();
        ctx.set_pixels_per_point(pixels);
        let _ = frame(&ctx, |_| {});
        let (latin, _) = drawn(&ctx, &simple("a b", f32::INFINITY));
        let space = latin.rows[0].glyphs[1].advance_width;
        assert!(space > 2.0);
        for text in [
            "احفظ الملف قبل الخروج",
            "ملف (MP4) جديد 45%",
            "שמירת הקובץ now",
        ] {
            let (galley, _) = drawn(&ctx, &simple(text, f32::INFINITY));
            // egui draws a letter to the nearest quarter of a pixel: `pos` has
            // the whole pixel and the picture of the letter has the rest. So
            // a letter after a gap is where the widths before it end, the
            // gap's own among them, to an eighth of a pixel.
            let (mut end, mut gaps, mut after_space) = (0.0, 0, false);
            for glyph in &galley.rows[0].glyphs {
                if after_space {
                    let whole = |place: f32| (place * 4.0).round().div_euclid(4.0);
                    let (seen, place) = (glyph.pos.x * pixels, end * pixels);
                    assert!(
                        [-0.02, 0.02]
                            .iter()
                            .any(|slack| { (seen - whole(place + slack)).abs() < 1e-2 }),
                        "{text} at {pixels}: {seen} for {place}"
                    );
                }
                after_space = glyph.chr == ' ';
                if after_space {
                    assert!((glyph.advance_width - space).abs() < 1e-3);
                    gaps += 1;
                }
                end += glyph.advance_width;
            }
            assert_eq!(gaps, text.matches(' ').count());
        }
    }
}

#[test]
fn any_other_text_is_the_very_galley_that_went_in() {
    let ctx = context();
    for text in [
        "Export (MP4) 45%",
        "क्षि कि",
        "水 (2)",
        "Ünïcode Ωμέγα Экспорт",
        "١٢٣",
        "🎬",
        "",
    ] {
        // A text of several lines has them at its other side in a window that
        // is turned over, so there it is a line.
        for (shown, width) in [("en", 200.0), ("ar", f32::INFINITY)] {
            within(language(shown), || {
                let (galley, own) = drawn(&ctx, &simple(text, width));
                assert!(Arc::ptr_eq(&galley, &own), "{text}");
            });
        }
    }
    ctx.with_plugin(|direction: &mut Direction| assert!(direction.kept.is_empty()));
}

#[test]
fn other_scripts_in_an_ordered_line_keep_their_shapes() {
    let ctx = context();
    for text in ["Affine", "क्षिक्ष", "水水"] {
        let (alone, _) = drawn(&ctx, &simple(text, f32::INFINITY));
        let (among, _) = drawn(&ctx, &simple(&format!("{text} ملف"), f32::INFINITY));
        let shape = |galley: &Galley| -> Vec<_> {
            let glyphs = galley.rows[0]
                .glyphs
                .iter()
                .take(alone.rows[0].glyphs.len());
            glyphs
                .map(|glyph| (glyph.chr, glyph.pos, glyph.advance_width, glyph.uv_rect))
                .collect()
        };
        assert_eq!(shape(&alone), shape(&among), "{text}");
    }
}

#[test]
fn a_galley_that_was_shared_is_left_as_it_was() {
    let ctx = context();
    let job = simple(PARAGRAPH, 220.0);
    let (_, own) = drawn(&ctx, &job);
    let plain = context();
    let mut before = None;
    let _ = frame(&plain, |ui| {
        before = Some(ui.fonts_mut(|fonts| fonts.layout_job(job.clone())));
    });
    let before = before.unwrap();
    assert_eq!(rows_of(&own), rows_of(&before));
    assert_eq!(own.job, before.job);
    assert_eq!(
        (own.rect, own.num_vertices),
        (before.rect, before.num_vertices)
    );
}

fn rows_of(galley: &Galley) -> Vec<(Pos2, Vec<(char, Pos2)>)> {
    let glyphs = |row: &Row| {
        row.glyphs
            .iter()
            .map(|glyph| (glyph.chr, glyph.pos))
            .collect()
    };
    galley
        .rows
        .iter()
        .map(|row| (row.pos, glyphs(&row.row)))
        .collect()
}

#[test]
fn an_ordered_text_is_kept_while_it_is_drawn_and_then_let_go() {
    let ctx = context();
    let job = simple("ملف جديد", f32::INFINITY);
    let (first, _) = drawn(&ctx, &job);
    let (second, _) = drawn(&ctx, &job);
    assert!(Arc::ptr_eq(&first, &second));
    let kept = |ctx: &Context| {
        ctx.with_plugin(|direction: &mut Direction| (direction.kept.len(), direction.done.len()))
            .unwrap()
    };
    assert_eq!(kept(&ctx), (1, 1));
    // The window's language decides anew.
    within(language("ar"), || {
        let (other, _) = drawn(&ctx, &job);
        assert!(!Arc::ptr_eq(&first, &other));
    });
    assert_eq!(kept(&ctx), (2, 2));
    for _ in 0..=KEPT {
        let _ = frame(&ctx, |_| {});
    }
    assert_eq!(kept(&ctx), (0, 0));
}

/// The letters a text needs are in the texture the frame hands over with it,
/// and it takes one pass to get there.
#[test]
fn a_text_is_right_the_first_time_it_is_seen() {
    let ctx = context();
    install(&ctx);
    let _ = frame(&ctx, |_| {});
    let mut output = ctx.run_ui(input(vec![]), |ui| {
        ui.label("ملف (جديد)");
    });
    assert_eq!(output.platform_output.num_completed_passes, 1);
    let Some(Shape::Text(text)) = output
        .shapes
        .iter()
        .map(|clipped| &clipped.shape)
        .find(|shape| matches!(shape, Shape::Text(_)))
    else {
        panic!("no text");
    };
    assert_eq!(seen(&text.galley.rows[0].row), "(ديدج) فلم");
    output.textures_delta.clear();
    // A text in a layer egui does not list takes a second pass, before
    // anyone sees the first.
    let odd = LayerId::new(egui::Order::Foreground, egui::Id::unique("unlisted"));
    let found = frame(&ctx, |ui| {
        let painter = ui.ctx().layer_painter(odd);
        let font = FontId::proportional(SIZE);
        painter.text(
            pos2(9.0, 9.0),
            Align2::LEFT_TOP,
            "صوت أول",
            font,
            Color32::RED,
        );
    });
    assert_eq!(rows(&found[0]), ["لوأ توص"]);
}

#[test]
fn a_text_that_is_cut_keeps_its_beginning() {
    let ctx = context();
    let text = "مقطعطويلجداجدا الأول والثاني";
    for width in [60.0, 90.0, 140.0, 200.0] {
        let mut job = simple(text, width);
        job.wrap = TextWrapping::truncate_at_width(width);
        let (galley, own) = drawn(&ctx, &job);
        assert!(galley.elided && own.elided);
        let row = seen(&galley.rows[0].row);
        let read = turned(row.strip_prefix('…').expect("the sign is on the left"));
        assert!(text.starts_with(&read) && !read.is_empty(), "{read}");
        assert!(galley.rows[0].size.x <= width + 0.5);
        // No room was left that the next letter would have fitted in.
        let next = text.chars().nth(read.chars().count()).unwrap();
        let (more, _) = drawn(&ctx, &simple(&format!("{read}{next}…"), f32::INFINITY));
        assert!(more.rows[0].size.x > width - 1.0 || next == ' ');
        // It ends at the edge the reader starts from.
        assert!((galley.rows[0].pos.x + galley.rows[0].size.x - own.rect.right()).abs() <= 1.0);
    }
    let mut job = simple("clip ملفجديدجداجداجدا", 90.0);
    job.wrap = TextWrapping::truncate_at_width(90.0);
    let row = seen(&drawn(&ctx, &job).0.rows[0].row);
    assert!(row.starts_with("clip ") && row.ends_with("لم…"), "{row}");
    // Too narrow for a single letter.
    let mut job = simple(text, 3.0);
    job.wrap = TextWrapping::truncate_at_width(3.0);
    assert_eq!(rows(&drawn(&ctx, &job).0), ["…"]);
}

#[test]
fn a_text_keeps_the_side_it_was_set_to() {
    let ctx = context();
    for (align, at) in [(Align::Center, 0.5), (Align::RIGHT, 1.0)] {
        let mut job = simple(PARAGRAPH, 260.0);
        job.halign = align;
        let (galley, _) = drawn(&ctx, &job);
        for row in &galley.rows {
            let shown = || row.glyphs.iter().filter(|glyph| glyph.chr != ' ');
            let left = shown().map(|glyph| glyph.pos.x).reduce(f32::min).unwrap();
            let right = shown()
                .map(|glyph| glyph.pos.x + glyph.advance_width)
                .reduce(f32::max)
                .unwrap();
            let middle = row.pos.x + left + (right - left) * at;
            assert!(middle.abs() <= 1.0, "{align:?} {middle}");
        }
    }
}

#[test]
fn each_part_keeps_its_color_line_and_size() {
    let ctx = context();
    let mut job = LayoutJob::default();
    let red = TextFormat {
        font_id: FontId::proportional(SIZE),
        color: Color32::RED,
        underline: Stroke::new(1.0, Color32::RED),
        ..Default::default()
    };
    let blue = TextFormat {
        font_id: FontId::proportional(30.0),
        color: Color32::BLUE,
        background: Color32::GREEN,
        ..Default::default()
    };
    job.append("ملف ", 0.0, red);
    job.append("جديد", 0.0, blue);
    let (galley, own) = drawn(&ctx, &job);
    assert_eq!(seen(&galley.rows[0].row), "ديدج فلم");
    let vertices = |galley: &Galley, color| -> Vec<f32> {
        let mesh = &galley.rows[0].visuals.mesh;
        let own = mesh.vertices.iter().filter(|vertex| vertex.color == color);
        own.map(|vertex| vertex.pos.x).collect()
    };
    for color in [Color32::RED, Color32::BLUE, Color32::GREEN] {
        assert!(!vertices(&galley, color).is_empty());
    }
    // The second word is to the left of the first, its background with it.
    let most = |values: Vec<f32>| values.into_iter().fold(f32::MIN, f32::max);
    let least = |values: Vec<f32>| values.into_iter().fold(f32::MAX, f32::min);
    assert!(most(vertices(&galley, Color32::BLUE)) < least(vertices(&galley, Color32::RED)));
    assert!(most(vertices(&galley, Color32::GREEN)) < least(vertices(&galley, Color32::RED)) + 8.0);
    assert_eq!(galley.rows[0].size.y, own.rows[0].size.y);
    let count = |galley: &Galley| {
        let meshes = galley.rows.iter().map(|row| &row.visuals.mesh);
        meshes.fold((0, 0), |sum, mesh| {
            (sum.0 + mesh.vertices.len(), sum.1 + mesh.indices.len())
        })
    };
    assert_eq!(count(&galley), (galley.num_vertices, galley.num_indices));
}

#[test]
fn a_selection_drawn_on_a_text_is_kept_behind_its_letters() {
    let ctx = context();
    install(&ctx);
    let mut own = 0;
    let found = frame(&ctx, |ui| {
        let job = simple("ملف جديد", f32::INFINITY);
        let mut galley = ui.fonts_mut(|fonts| fonts.layout_job(job));
        ui.painter()
            .galley(pos2(0.0, 0.0), galley.clone(), Color32::WHITE);
        own = galley.num_vertices;
        let mut visuals = ui.visuals().clone();
        visuals.selection.bg_fill = Color32::GOLD;
        let range = CCursorRange::two(CCursor::new(0), CCursor::new(3));
        egui::text_selection::visuals::paint_text_selection(&mut galley, &visuals, &range, None);
        ui.painter().galley(pos2(0.0, 0.0), galley, Color32::WHITE);
    });
    let [plain, marked] = found.as_slice() else {
        panic!("two texts");
    };
    assert_eq!(seen(&plain.rows[0].row), seen(&marked.rows[0].row));
    assert_eq!(marked.num_vertices, plain.num_vertices + 4);
    let mesh = &marked.rows[0].visuals.mesh;
    let first = mesh.indices[marked.rows[0].visuals.glyph_index_start] as usize;
    assert_eq!(mesh.vertices[first].color, Color32::GOLD);
    assert!(mesh.is_valid());
    assert!(own > 0);
}

#[test]
fn text_nobody_would_type_is_drawn_without_harm() {
    let ctx = context();
    let long = "ملف (a) ١٢ \u{202E}".repeat(400);
    let pool: Vec<char> =
        "aب ١1()\u{64E}\u{200D}\u{200F}\u{2067}\u{2069}\u{202E}\u{202C}\n\t\u{301}水क्षि🎬\u{E01}،ل"
            .chars()
            .collect();
    let mut state = 11_u32;
    let mut random = move |below: usize| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (state >> 16) as usize % below
    };
    let mut texts = vec![
        long,
        "\u{200F}".to_owned(),
        "\u{64E}ب".to_owned(),
        "\n\nب\n".to_owned(),
        "ب".repeat(3_000),
    ];
    for _ in 0..600 {
        let length = random(24);
        texts.push((0..length).map(|_| pool[random(pool.len())]).collect());
    }
    for text in &texts {
        for width in [f32::INFINITY, 70.0, 0.0] {
            for cut in [false, true] {
                let mut job = simple(text, width);
                if cut {
                    job.wrap = TextWrapping::truncate_at_width(width);
                }
                let (galley, own) = drawn(&ctx, &job);
                assert_eq!(galley.rows.len(), own.rows.len(), "{text:?}");
                assert_eq!(galley.text(), own.text());
                for row in &galley.rows {
                    assert!(row.visuals.mesh.is_valid());
                }
            }
        }
        // Typed in, each character has its caret.
        for width in [f32::INFINITY, 70.0] {
            let _ = frame(&ctx, |ui| {
                let galley = ui.fonts_mut(|fonts| fonts.layout_job(simple(text, width)));
                let ctx = ui.ctx().clone();
                let galley = ctx
                    .with_plugin(|direction: &mut Direction| {
                        direction.order(&ctx, &galley, Use::Edited, None)
                    })
                    .unwrap();
                if has_right_to_left(text) && text.chars().all(|character| character != '\t') {
                    let end = galley.end();
                    for x in [-9.0, 0.0, 33.0, 9_999.0] {
                        let at = cursor_at(&galley, vec2(x, 12.0));
                        assert!(at.index <= end.index);
                    }
                    let _ = selection(&galley, &CCursorRange::select_all(&galley));
                }
            });
        }
    }
}

struct Typing {
    ctx: Context,
    text: String,
    lines: bool,
    events: Vec<Event>,
}

struct Shown {
    galley: Arc<Galley>,
    at: Pos2,
    caret: Option<f32>,
    marked: Vec<Rect>,
    range: Option<(usize, usize)>,
}

impl Typing {
    fn new(text: &str, lines: bool) -> Self {
        let ctx = context();
        ctx.style_mut_of(ctx.theme(), |style| {
            style.visuals.selection.bg_fill = Color32::GOLD;
            style.visuals.text_cursor.stroke = Stroke::new(1.5, Color32::RED);
        });
        Self {
            ctx,
            text: text.to_owned(),
            lines,
            events: vec![],
        }
    }

    fn frame(&mut self, events: Vec<Event>) -> Shown {
        self.events = events;
        let ctx = self.ctx.clone();
        let mut id = None;
        let mut output = ctx.run_ui(input(std::mem::take(&mut self.events)), |ui| {
            let field = if self.lines {
                crate::ui::Field::multiline(&mut self.text, 2)
            } else {
                crate::ui::Field::new(&mut self.text)
            };
            let shown = field.text_size(SIZE).width(240.0).show(ui);
            id = Some(shown.response.id);
        });
        output.textures_delta.clear();
        let mut shown = Shown {
            galley: Arc::new(Galley::clone(
                &ctx.fonts_mut(|fonts| fonts.layout_job(LayoutJob::default())),
            )),
            at: Pos2::ZERO,
            caret: None,
            marked: vec![],
            range: None,
        };
        for clipped in &output.shapes {
            match &clipped.shape {
                Shape::Text(text) => {
                    shown.galley = text.galley.clone();
                    shown.at = text.pos;
                }
                Shape::LineSegment { points, stroke } if stroke.color == Color32::RED => {
                    shown.caret = Some(points[0].x);
                }
                Shape::Vec(shapes) => {
                    shown.marked = shapes.iter().map(Shape::visual_bounding_rect).collect();
                }
                _ => {}
            }
        }
        shown.range = TextEdit::load_state(&ctx, id.unwrap())
            .and_then(|state| state.cursor.char_range())
            .map(|range| (range.secondary.index.0, range.primary.index.0));
        shown
    }

    fn press(&mut self, at: Pos2, pressed: bool) -> Shown {
        self.frame(vec![
            Event::PointerMoved(at),
            Event::PointerButton {
                pos: at,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            },
        ])
    }

    /// Click, long enough after the last time not to be a double click.
    fn click(&mut self, at: Pos2) -> Shown {
        for _ in 0..40 {
            self.frame(vec![]);
        }
        self.press(at, true);
        self.press(at, false);
        self.frame(vec![])
    }

    fn to_the_end(&mut self) -> Shown {
        let all = self.text.chars().count();
        let modifiers = Modifiers {
            ctrl: !cfg!(target_os = "macos"),
            mac_cmd: cfg!(target_os = "macos"),
            command: true,
            ..Modifiers::NONE
        };
        let mac = cfg!(target_os = "macos");
        let shown = self.key(if mac { Key::ArrowDown } else { Key::End }, modifiers);
        assert_eq!(shown.range, Some((all, all)));
        shown
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) -> Shown {
        self.frame(vec![Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }]);
        self.frame(vec![])
    }
}

/// The middle of each character of a field's galley on the screen, and the
/// side the reader comes to it from.
fn letters(shown: &Shown) -> Vec<(Pos2, f32)> {
    let mut letters = Vec::new();
    for row in &shown.galley.rows {
        for glyph in &row.glyphs {
            let y = shown.at.y + (row.min_y() + row.max_y()) / 2.0;
            let start = shown.at.x + row.pos.x + glyph.pos.x;
            letters.push((pos2(start + glyph.advance_width / 2.0, y), start));
        }
    }
    letters
}

#[test]
fn a_click_puts_the_caret_beside_the_letter_that_is_seen() {
    for text in ["ملف جديد", "clip ملف 12.mp4", "שלום (abc)"] {
        let mut typing = Typing::new(text, false);
        let shown = typing.frame(vec![]);
        let letters = letters(&shown);
        assert_eq!(letters.len(), text.chars().count());
        for (index, (middle, start)) in letters.iter().enumerate() {
            let near = middle.lerp(pos2(*start, middle.y), 0.6);
            let shown = typing.click(near);
            assert_eq!(shown.range, Some((index, index)), "{text}, {index}");
            let caret = shown.caret.expect("a caret");
            assert!(
                (caret - start).abs() <= 2.0,
                "{text}, {index}: {caret} {start}"
            );
            // The far side is after the letter.
            let far = middle.lerp(pos2(*start, middle.y), -0.6);
            let shown = typing.click(far);
            assert_eq!(shown.range, Some((index + 1, index + 1)), "{text}, {index}");
        }
    }
}

#[test]
fn what_is_typed_goes_in_where_the_caret_stands() {
    let mut typing = Typing::new("ملف جديد", false);
    let shown = typing.frame(vec![]);
    let (middle, start) = letters(&shown)[4];
    typing.click(middle.lerp(pos2(start, middle.y), 0.6));
    typing.frame(vec![Event::Text("ب".to_owned())]);
    assert_eq!(typing.text, "ملف بجديد");
    let shown = typing.frame(vec![]);
    assert_eq!(shown.range, Some((5, 5)));
    typing.key(Key::Backspace, Modifiers::NONE);
    assert_eq!(typing.text, "ملف جديد");
    // The first Arabic letter of a field that had none.
    let mut typing = Typing::new("ab", false);
    let shown = typing.frame(vec![]);
    typing.click(shown.at + vec2(200.0, 8.0));
    typing.frame(vec![Event::Text("ب".to_owned())]);
    let shown = typing.frame(vec![]);
    assert_eq!(typing.text, "abب");
    let caret = shown.caret.expect("a caret");
    let (_, start) = letters(&shown)[2];
    assert!(caret < start, "after the letter, which is to its left");
}

#[test]
fn a_drag_selects_the_letters_it_passes() {
    let mut typing = Typing::new("clip ملف new", false);
    let shown = typing.frame(vec![]);
    let letters = letters(&shown);
    let from = letters[5].0.lerp(pos2(letters[5].1, letters[5].0.y), 0.6);
    let to = letters[7].0.lerp(pos2(letters[7].1, letters[7].0.y), -0.6);
    typing.press(from, true);
    let middle = from.lerp(to, 0.5);
    typing.frame(vec![Event::PointerMoved(middle)]);
    typing.frame(vec![Event::PointerMoved(to)]);
    let shown = typing.frame(vec![]);
    assert_eq!(shown.range, Some((5, 8)));
    let [marked] = shown.marked.as_slice() else {
        panic!("one box: {:?}", shown.marked);
    };
    assert!((marked.right() - letters[5].1).abs() <= 1.5);
    assert!(marked.left() < letters[7].0.x && marked.left() > letters[4].0.x);
    // Across the end of the name the letters stand apart.
    typing.press(to, false);
    let range = CCursorRange::two(CCursor::new(6), CCursor::new(10));
    assert_eq!(selection(&shown.galley, &range).len(), 2);
}

#[test]
fn several_lines_start_at_the_right_and_arrows_go_straight_up_and_down() {
    let mut typing = Typing::new("ملف جديد\nصوت\nabc", true);
    typing.frame(vec![]);
    let shown = typing.frame(vec![]);
    let rows = &shown.galley.rows;
    assert_eq!(rows.len(), 3);
    let start = |row: usize| rows[row].pos.x + rows[row].glyphs[0].pos.x;
    assert!((start(0) - start(1)).abs() <= 1.0);
    assert!((start(0) - shown.galley.rect.right()).abs() <= 1.0);
    assert_eq!(start(2), 0.0);
    let letters = letters(&shown);
    // Before the second letter of the second line.
    let (middle, side) = letters[9];
    let shown = typing.click(middle.lerp(pos2(side, middle.y), 0.6));
    assert_eq!(shown.range, Some((10, 10)));
    let caret = shown.caret.unwrap();
    let shown = typing.key(Key::ArrowUp, Modifiers::NONE);
    let (_, up) = shown.range.unwrap();
    assert!(up <= 8, "on the first line: {up}");
    assert!((shown.caret.unwrap() - caret).abs() < 12.0);
    let shown = typing.key(Key::ArrowDown, Modifiers::SHIFT);
    assert_eq!(shown.range.unwrap().0, up);
    assert!((9..=12).contains(&shown.range.unwrap().1));
    // The end of the text is still a key press away.
    let shown = typing.key(Key::ArrowDown, Modifiers::NONE);
    assert!(shown.range.unwrap().1 >= 13);
}

#[test]
fn a_hidden_key_is_dots_whatever_it_is() {
    let ctx = context();
    install(&ctx);
    let mut text = "ملف".to_owned();
    let found = frame(&ctx, |ui| {
        let _ = crate::ui::Field::new(&mut text)
            .secret()
            .width(200.0)
            .show(ui);
    });
    assert!(!has_right_to_left(found[0].text()));
    assert_eq!(found[0].rows[0].glyphs.len(), 3);
}

/// A job cut up as a caller may hand it over, one part inside a word.
#[test]
fn a_word_of_two_colors_is_still_read_from_the_right() {
    let text = "ملفجديد (a)".to_owned();
    let part = |from: usize, to: usize, color| LayoutSection {
        leading_space: 0.0,
        byte_range: ByteIndex(from)..ByteIndex(to),
        format: TextFormat::simple(FontId::proportional(SIZE), color),
    };
    let job = LayoutJob {
        sections: vec![part(0, 6, Color32::RED), part(6, text.len(), Color32::BLUE)],
        text,
        ..Default::default()
    };
    let (galley, _) = drawn(&context(), &job);
    assert_eq!(rows(&galley), ["(a) ديدجفلم"]);
}

/// How many texts are kept, and the rows known for them.
fn held(ctx: &Context) -> (usize, usize) {
    ctx.with_plugin(|direction: &mut Direction| {
        let rows = direction.lately.values().map(|lately| lately.rows.len());
        (direction.kept.len(), rows.sum())
    })
    .unwrap()
}

/// How many of `after`'s rows are the very ones of `before`.
fn shared(before: &Galley, after: &Galley) -> usize {
    let rows = before.rows.iter().zip(&after.rows);
    rows.filter(|(one, other)| Arc::ptr_eq(&one.row, &other.row))
        .count()
}

const SENTENCE: &str = "ملف جديد (2) my clip.mov وصوت أول؟ ";

/// A letter typed or streamed lays out the row it is in, not all of the text,
/// and the texts before it are let go of.
#[test]
fn a_letter_more_costs_a_row_and_not_the_whole_text() {
    let mut typing = Typing::new(&SENTENCE.repeat(12), true);
    let first = typing.frame(vec![]);
    typing.click(first.at + vec2(30.0, 5.0));
    let mut before = typing.to_the_end();
    let rows = before.galley.rows.len();
    assert!(rows > 12, "{rows}");
    for _ in 0..20 {
        let after = typing.frame(vec![Event::Text("م".to_owned())]);
        assert_ne!(after.galley.text(), before.galley.text());
        let changed = after.galley.rows.len() - shared(&before.galley, &after.galley);
        assert!(changed <= 2, "{changed} of {rows} rows");
        let (texts, known) = held(&typing.ctx);
        assert!(texts <= 2, "{texts} texts are kept");
        assert!(known <= rows + 6, "{known} rows are known");
        before = after;
    }

    // An answer that is streamed is a text that is shown.
    let ctx = context();
    install(&ctx);
    let mut text = SENTENCE.repeat(12);
    let mut before: Option<Arc<Galley>> = None;
    for _ in 0..20 {
        text.push('م');
        let (after, _) = drawn(&ctx, &simple(&text, 240.0));
        if let Some(before) = before {
            let changed = after.rows.len() - shared(&before, &after);
            assert!(changed <= 2, "{changed} of {} rows", after.rows.len());
        }
        assert!(held(&ctx).0 <= 2);
        before = Some(after);
    }
    for _ in 0..=KEPT {
        let _ = frame(&ctx, |_| {});
    }
    assert_eq!(held(&ctx), (0, 0));
}

/// The letters of a row that is known are at their places in a texture that
/// egui makes anew when the fonts change or it is full.
#[test]
fn a_known_row_is_not_used_with_other_fonts() {
    let ctx = context();
    install(&ctx);
    let text = SENTENCE.repeat(4);
    let (before, _) = drawn(&ctx, &simple(&text, 240.0));
    let (same, _) = drawn(&ctx, &simple(&(text.clone() + "م"), 240.0));
    assert!(shared(&before, &same) > 1);
    ctx.add_font(FontInsert::new(
        "another",
        FontData::from_static(HAN),
        vec![InsertFontFamily {
            family: FontFamily::Proportional,
            priority: FontPriority::Lowest,
        }],
    ));
    let (after, _) = drawn(&ctx, &simple(&(text.clone() + "مم"), 240.0));
    assert_eq!(shared(&same, &after), 0);
    // And with the pixels of another screen.
    ctx.set_pixels_per_point(2.0);
    let _ = frame(&ctx, |_| {});
    let (finer, _) = drawn(&ctx, &simple(&(text + "ممم"), 240.0));
    assert_eq!(finer.pixels_per_point, 2.0);
    assert_eq!(shared(&after, &finer), 0);
}

/// Whatever is typed where, a text made of rows that were known is the text
/// laid out afresh.
#[test]
fn a_text_made_of_known_rows_is_as_one_laid_out_afresh() {
    /// All of a galley but where its letters are in the texture.
    fn looks(galley: &Galley) -> Vec<String> {
        let rows = galley.rows.iter();
        rows.map(|row| {
            let glyphs = row.glyphs.iter().map(|glyph| {
                let width = glyph.advance_width;
                (glyph.chr, glyph.pos, width, glyph.first_vertex)
            });
            let mesh = &row.visuals.mesh;
            let corners: Vec<Pos2> = mesh.vertices.iter().map(|vertex| vertex.pos).collect();
            format!(
                "{:?} {:?} {} {:?} {corners:?} {:?}",
                row.pos,
                row.size,
                row.ends_with_newline,
                glyphs.collect::<Vec<_>>(),
                mesh.indices,
            )
        })
        .collect()
    }
    let pieces = [
        "م", "ملف", " ", " ", "\n", "a", "clip", "(", ")", "12", "َ", "؟", "שלום", "水", "٣",
    ];
    let mut seed = 7_u32;
    let mut random = |below: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % below
    };
    let known = context();
    let mut text: Vec<char> = SENTENCE.repeat(3).chars().collect();
    let mut reused = 0;
    let mut last: Option<Arc<Galley>> = None;
    for step in 0..150 {
        let at = random(text.len() + 1);
        if random(3) == 0 {
            let to = (at + random(9)).min(text.len());
            text.drain(at..to);
        } else {
            let piece = pieces[random(pieces.len())];
            text.splice(at..at, piece.chars());
        }
        let mut job = simple(&text.iter().collect::<String>(), 200.0);
        job.halign = [Align::LEFT, Align::Center, Align::RIGHT][step / 50];
        job.keep_trailing_whitespace = true;
        for purpose in [Use::Shown, Use::Edited] {
            for base in [None, Some(1)] {
                let order = |ctx: &Context| {
                    install(ctx);
                    let mut made = None;
                    let _ = frame(ctx, |ui| {
                        let ctx = ui.ctx().clone();
                        let source = ctx.fonts_mut(|fonts| fonts.layout_job(job.clone()));
                        made = ctx.with_plugin(|direction: &mut Direction| {
                            direction.order(&ctx, &source, purpose, base)
                        });
                    });
                    made.unwrap()
                };
                let made = order(&known);
                assert_eq!(looks(&made), looks(&order(&context())), "{job:?}");
                if purpose == Use::Shown && base.is_none() {
                    reused += last.map_or(0, |last| shared(&last, &made));
                    last = Some(made);
                }
            }
        }
    }
    assert!(reused > 100, "{reused} rows were known");
}

/// To count the instructions of `CUTLASS_FRAMES` letters typed at the end of
/// `CUTLASS_WORDS` words, in Latin with `CUTLASS_LATIN`.
#[test]
#[ignore = "a measurement"]
fn letters_typed_in_a_long_text() {
    let number = |name: &str, or: usize| {
        std::env::var(name).map_or(or, |number| number.parse().expect("a number"))
    };
    let latin = std::env::var_os("CUTLASS_LATIN").is_some();
    let words = if latin {
        ["clip", "sound", "a", "video", "new"]
    } else {
        ["ملف", "صوت", "أ", "فيديو", "جديد"]
    };
    let text: String = (0..number("CUTLASS_WORDS", 1_000))
        .flat_map(|index| [words[index % 5], " "])
        .collect();
    let mut typing = Typing::new(&text, true);
    let first = typing.frame(vec![]);
    typing.click(first.at + vec2(30.0, 5.0));
    typing.to_the_end();
    let letter = if latin { "a" } else { "م" };
    let mut most = std::time::Duration::ZERO;
    for _ in 0..number("CUTLASS_FRAMES", 50) {
        let from = std::time::Instant::now();
        let shown = typing.frame(vec![Event::Text(letter.to_owned())]);
        most = most.max(from.elapsed());
        assert!(shown.galley.text().contains(letter));
    }
    eprintln!("the longest frame took {most:?}");
}

/// What looking through a frame of 1,000 texts costs, for
/// `/usr/bin/time -l`: run it with and without `CUTLASS_UNORDERED` set.
#[test]
#[ignore = "a measurement"]
fn frames_of_a_thousand_texts() {
    let ctx = context();
    if std::env::var_os("CUTLASS_UNORDERED").is_none() {
        install(&ctx);
    }
    let font = FontId::proportional(SIZE);
    let texts: Vec<String> = (0..1_000)
        .map(|index| format!("Clip {index}.mp4"))
        .collect();
    for _ in 0..2_000 {
        let _ = frame(&ctx, |ui| {
            for text in &texts {
                let galley = ui.fonts_mut(|fonts| {
                    fonts.layout_no_wrap(text.clone(), font.clone(), Color32::WHITE)
                });
                ui.painter().galley(Pos2::ZERO, galley, Color32::WHITE);
            }
        });
    }
}

#[test]
fn a_shape_is_turned_over_but_a_text_and_a_picture_only_move() {
    let map = Map::Flip(100.0);
    let turn = |shape: Shape| {
        let mut clipped = ClippedShape {
            clip_rect: Rect::from_x_y_ranges(0.0..=40.0, 0.0..=50.0),
            shape,
            transform_after_tessellation: egui::emath::TSTransform::IDENTITY,
        };
        map.clipped(&mut clipped, None);
        assert_eq!(
            clipped.clip_rect,
            Rect::from_x_y_ranges(60.0..=100.0, 0.0..=50.0)
        );
        clipped.shape
    };
    let corners = egui::epaint::CornerRadius {
        nw: 1,
        ne: 2,
        sw: 3,
        se: 4,
    };
    let place = Rect::from_x_y_ranges(10.0..=30.0, 5.0..=15.0);
    let Shape::Rect(shape) = turn(Shape::rect_filled(place, corners, Color32::WHITE)) else {
        panic!("not a box");
    };
    assert_eq!(shape.rect, Rect::from_x_y_ranges(70.0..=90.0, 5.0..=15.0));
    let turned = shape.corner_radius;
    assert_eq!((turned.nw, turned.ne, turned.sw, turned.se), (2, 1, 4, 3));

    let ink = Stroke::new(1.0, Color32::WHITE);
    let line = [pos2(10.0, 0.0), pos2(20.0, 8.0)];
    let Shape::LineSegment { points, .. } = turn(Shape::line_segment(line, ink)) else {
        panic!("not a line");
    };
    assert_eq!(points, [pos2(90.0, 0.0), pos2(80.0, 8.0)]);

    // A plain mesh is a drawing; one with a picture keeps its corners' order.
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(pos2(10.0, 0.0), Color32::RED);
    mesh.colored_vertex(pos2(30.0, 0.0), Color32::BLUE);
    let Shape::Mesh(mesh) = turn(Shape::mesh(mesh)) else {
        panic!("not a mesh");
    };
    assert_eq!(mesh.vertices[0].pos, pos2(90.0, 0.0));
    let mut film = egui::Mesh::with_texture(egui::TextureId::User(7));
    film.add_rect_with_uv(
        place,
        Rect::from_x_y_ranges(0.0..=1.0, 0.0..=1.0),
        ink.color,
    );
    let before = film.clone();
    let Shape::Mesh(film) = turn(Shape::mesh(film)) else {
        panic!("not a mesh");
    };
    for (vertex, was) in film.vertices.iter().zip(&before.vertices) {
        assert_eq!(vertex.uv, was.uv);
        assert_eq!(vertex.pos, was.pos + vec2(60.0, 0.0));
    }
}

#[test]
fn a_part_that_keeps_its_way_moves_as_one() {
    let part = Rect::from_x_y_ranges(10.0..=40.0, 0.0..=10.0);
    let window = Map::Flip(100.0);
    let kept = window.keeping(part);
    assert_eq!(kept, Map::Shift(50.0));
    assert_eq!(kept.rect(part), window.rect(part));
    for map in [window, kept] {
        let at = pos2(17.0, 3.0);
        assert_eq!(map.back(map.pos(at)), at);
    }
    // In a part that keeps its way another one is where it was.
    assert_eq!(kept.keeping(part), kept);
}

#[test]
fn a_menus_own_window_is_where_the_menu_is_seen() {
    // Asked for at 300 in a window 1000 wide that starts at 200.
    let opens = Opens(Map::Flip(700.0 + 300.0)).on_monitor(pos2(200.0, 50.0));
    // Laid out from 300 on, so at 500 of the monitor; it is seen left of the
    // place clicked, 700 of the window and 900 of the monitor.
    let laid = Rect::from_min_size(pos2(500.0, 90.0), vec2(240.0, 400.0));
    let seen = opens.turn(laid);
    assert_eq!(seen.right(), 900.0);
    assert_eq!(seen.size(), laid.size());
    assert_eq!(opens.turn(seen), laid);
}

/// A window with one of each kind of part, and what it hands over.
fn parts(ctx: &Context, marked: bool, events: Vec<Event>) -> FullOutput {
    let place = Rect::from_min_size(pos2(20.0, 100.0), vec2(300.0, 100.0));
    let mut output = ctx.run_ui(input(events), |ui| {
        let _ = ui.button("Before");
        let ink = Stroke::new(2.0, Color32::WHITE);
        let tick = vec![pos2(30.0, 60.0), pos2(35.0, 66.0), pos2(45.0, 50.0)];
        let lanes = |ui: &mut Ui| {
            ui.painter().rect_filled(place, 3.0, Color32::BLUE);
            let _ = ui.put(place.shrink(20.0), egui::Button::new("Lane"));
        };
        if marked {
            island(ui, place, lanes);
            upright(ui.painter(), place, |painter| painter.line(tick, ink));
            let screen = ui.max_rect();
            cover(ui, screen);
        } else {
            lanes(ui);
            ui.painter().line(tick, ink);
        }
        let _ = ui.button("After");
    });
    output.textures_delta.clear();
    output
}

#[test]
fn a_window_that_runs_left_to_right_is_as_if_nothing_was_marked() {
    within(language("en"), || {
        let (plain, marked) = (context(), context());
        install(&marked);
        for at in [None, Some(pos2(60.0, 150.0)), Some(pos2(20.0, 20.0))] {
            let events: Vec<Event> = at.map(Event::PointerMoved).into_iter().collect();
            let expected = parts(&plain, false, events.clone());
            let found = parts(&marked, true, events);
            assert!(expected.shapes == found.shapes);
            let hover = |ctx: &Context| ctx.input(|input| input.pointer.hover_pos());
            assert_eq!(hover(&plain), hover(&marked));
            assert_eq!(hover(&marked), at.or(hover(&plain)));
        }
    });
}

#[test]
fn an_island_and_a_tick_keep_their_way_in_a_window_that_is_turned_over() {
    within(language("ar"), || {
        let ctx = context();
        install(&ctx);
        let output = parts(&ctx, true, Vec::new());
        let lines: Vec<_> = (output.shapes.iter())
            .filter_map(|clipped| match &clipped.shape {
                Shape::Path(path) => Some(path.points.clone()),
                _ => None,
            })
            .collect();
        // It stands in the island's place at the other side: 580 to 880.
        assert_eq!(
            lines,
            [[pos2(590.0, 60.0), pos2(595.0, 66.0), pos2(605.0, 50.0)]]
        );
        // No mark is left for the painter to stumble on.
        let calls = |shape: &Shape| matches!(shape, Shape::Callback(_));
        assert!(!output.shapes.iter().any(|clipped| calls(&clipped.shape)));
        // What is told of the pointer is where that was laid out.
        let _ = parts(&ctx, true, vec![Event::PointerMoved(pos2(600.0, 300.0))]);
        let at = ctx.input(|input| input.pointer.hover_pos());
        assert_eq!(at, Some(pos2(300.0, 300.0)));
    });
}
