//! An export that plays a clip whose file is gone, or went or changed while
//! it was read, says so: the file is still written, and never unsaid.

use cutlass_model::TimeRange;

use super::*;
use crate::shell::matting::tests::open_grouped_with;
use crate::shell::tests::land_job;
use crate::shell::{ExportRequest, ExportSpan, GifExport};

fn whole() -> TimeRange {
    TimeRange::new(0, 300_000)
}

/// A GIF of the whole project, written by the Rust encoder on any machine.
fn gif(root: &Path, name: &str) -> ExportRequest {
    ExportRequest {
        path: root.join(name),
        short_side: 480,
        picture: false,
        sound: false,
        gif: Some(GifExport::default()),
        span: ExportSpan::Whole,
        ..ExportRequest::default()
    }
}

#[test]
fn an_export_with_every_file_there_names_nothing() {
    let (mut shell, temp) = open_grouped_with("media-there", |_| {});
    let request = gif(&temp, "out.gif");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    assert_eq!(shell.notice(), "Exported out.gif");
    assert!(shell.export_unmade().is_empty());
    assert_eq!(
        shell.export_wrote(&request.path),
        format!("wrote {}", request.path.display())
    );
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn an_export_of_a_clip_whose_file_is_gone_is_written_and_names_the_clip_and_the_file() {
    let (mut shell, temp) = open_grouped_with("media-gone", |_| {});
    // Moved away while the project is open, as a renamed file or an
    // unplugged drive is.
    std::fs::rename(temp.join("pattern.png"), temp.join("moved.png")).unwrap();
    let request = gif(&temp, "out.gif");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    assert!(request.path.is_file(), "the file is still written");
    let notice = shell.notice().to_owned();
    assert!(
        notice.starts_with("Exported out.gif, but nothing plays in p (its file is missing: "),
        "{notice}"
    );
    assert!(notice.contains("pattern.png"), "{notice}");
    // The assistant's answer says it too, and so does a look at a frame.
    let wrote = shell.export_wrote(&request.path);
    assert!(
        wrote.contains("In it nothing plays in p (its file is missing: "),
        "{wrote}"
    );
    let looked = shell.look(None, None).unwrap().missing;
    assert!(looked.contains("nothing plays in p"), "{looked}");
    // Put back, the next export names nothing.
    std::fs::rename(temp.join("moved.png"), temp.join("pattern.png")).unwrap();
    shell.export(gif(&temp, "again.gif")).unwrap();
    land_job(&mut shell);
    assert_eq!(shell.notice(), "Exported again.gif");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_still_of_a_clip_whose_file_is_gone_names_it() {
    let (shell, temp) = open_grouped_with("media-still", |_| {});
    std::fs::remove_file(temp.join("pattern.png")).unwrap();
    let (_, unmade) = shell.wanted(shell.draft().unwrap(), &[&TimeRange::new(0, 1)], &[]);
    assert!(
        unmade.to_string().starts_with("nothing plays in p ("),
        "{unmade}"
    );
    // Outside what is written, it is not named.
    let after = TimeRange::new(5_000_000, 1);
    let (_, unmade) = shell.wanted(shell.draft().unwrap(), &[&after], &[]);
    assert!(unmade.is_empty(), "{unmade}");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_file_that_goes_or_changes_while_the_export_reads_it_is_named() {
    let (mut shell, temp) = open_grouped_with("media-during", |_| {});
    let file = temp.join("pattern.png");
    let draft = shell.draft().unwrap().clone();
    // Untouched: nothing to say.
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    assert!(makes.land(&mut shell).is_empty());
    // Cut short while the export runs.
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    let bytes = std::fs::read(&file).unwrap();
    std::fs::write(&file, &bytes[..bytes.len() / 2]).unwrap();
    let unmade = makes.land(&mut shell).to_string();
    assert!(
        unmade.starts_with(
            "the picture or the sound may be broken in p (its file changed during the export: "
        ),
        "{unmade}"
    );
    assert!(unmade.ends_with("pattern.png)"), "{unmade}");
    // Gone while the export runs.
    std::fs::write(&file, &bytes).unwrap();
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    std::fs::remove_file(&file).unwrap();
    let unmade = makes.land(&mut shell).to_string();
    assert!(
        unmade.contains("may be broken in p (its file was moved or deleted during the export: "),
        "{unmade}"
    );
    // Gone before it starts, it is named once, as missing.
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    let unmade = makes.land(&mut shell).to_string();
    assert!(unmade.starts_with("nothing plays in p ("), "{unmade}");
    assert!(!unmade.contains("may be broken"), "{unmade}");
    let _ = std::fs::remove_dir_all(&temp);
}
