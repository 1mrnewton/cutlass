//! A conversation kept on disk between sessions: the model's messages as
//! JSON, written whole each turn.

use std::io::Write;
use std::path::Path;

use crate::model::Message;

/// Why a kept conversation was not handed back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatMiss {
    /// The file does not read as a saved conversation.
    Unread(String),
    /// The file is the conversation of another project: one that was at
    /// the same place before the project asking now.
    Another,
}

impl std::fmt::Display for ChatMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unread(why) => formatter.write_str(why),
            Self::Another => formatter.write_str("the conversation is another project's"),
        }
    }
}

/// A conversation [`save_chat`] wrote; empty when there is none. A file
/// that does not read is an error, for the host to log.
pub fn load_chat(file: &Path) -> Result<Vec<Message>, String> {
    load_chat_of(file, "").map_err(|miss| miss.to_string())
}

/// [`load_chat`], for the project that calls itself `project`. A host
/// names a conversation's file by where the project is, and a new project
/// made where a deleted one was is at the same place: a conversation
/// [`save_chat_of`] kept under another name is not this project's, and is
/// not handed to it, or to its model. One kept with no name is taken, as
/// every conversation was before they were named. An empty `project` asks
/// for whatever is there.
pub fn load_chat_of(file: &Path, project: &str) -> Result<Vec<Message>, ChatMiss> {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(ChatMiss::Unread(format!(
                "{} does not read: {error}",
                file.display()
            )));
        }
    };
    let unread = || ChatMiss::Unread(format!("{} is not a saved conversation", file.display()));
    let saved: serde_json::Value = serde_json::from_str(&text).map_err(|_| unread())?;
    let kept_for = saved
        .get("project")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if !project.is_empty() && !kept_for.is_empty() && kept_for != project {
        return Err(ChatMiss::Another);
    }
    saved
        .get("messages")
        .and_then(|messages| serde_json::from_value(messages.clone()).ok())
        .ok_or_else(unread)
}

/// Write `messages` to `file`, or remove it when there are none.
pub fn save_chat(file: &Path, messages: &[Message]) -> std::io::Result<()> {
    save_chat_of(file, "", messages)
}

/// [`save_chat`], kept as the conversation of the project that calls
/// itself `project`, for [`load_chat_of`] to tell from another's. On Unix
/// the file is its owner's alone to read.
pub fn save_chat_of(file: &Path, project: &str, messages: &[Message]) -> std::io::Result<()> {
    if messages.is_empty() {
        return match std::fs::remove_file(file) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        };
    }
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut saved = serde_json::json!({ "version": 1, "messages": messages });
    if !project.is_empty() {
        saved["project"] = serde_json::json!(project);
    }
    let temporary = file.with_extension("json.part");
    write_private(&temporary, &saved.to_string())?;
    std::fs::rename(&temporary, file)
}

/// Write `text` to `file`, which on Unix only its owner can then read: the
/// assistant's conversations and notes say what the user is working on.
pub fn write_private(file: &Path, text: &str) -> std::io::Result<()> {
    written_private(file, text).map(|_| ())
}

/// [`write_private`], handing back the file still open for writing.
fn written_private(file: &Path, text: &str) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut out = options.open(file)?;
    // A file made before keeps its mode; narrow it too. A drive that keeps
    // no modes, as exFAT, cannot, and the text is still written.
    #[cfg(unix)]
    let _ = out.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600));
    out.write_all(text.as_bytes())?;
    Ok(out)
}

/// Put `text` in place of `file`, the only copy of what it holds, in one
/// step: it is written beside, flushed and renamed over, so a full disk or
/// a crash part way leaves the text that was there. Private as
/// [`write_private`] makes it. A link is followed, and stays a link.
pub fn replace_private(file: &Path, text: &str) -> std::io::Result<()> {
    let target = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    let mut beside = target.clone().into_os_string();
    beside.push(".part");
    let beside = std::path::PathBuf::from(beside);
    // Flushed through the handle that wrote it: Windows refuses to flush a
    // file opened only to read, and the notes would never be saved there.
    let written = written_private(&beside, text)
        .and_then(|out| out.sync_all())
        .and_then(|()| std::fs::rename(&beside, &target));
    if written.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::{load_chat, save_chat};

    #[test]
    fn text_is_replaced_whole_and_a_failed_write_leaves_the_old() {
        let dir = std::env::temp_dir().join(format!("cutlass-replace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("notes.md");
        super::replace_private(&file, "one").unwrap();
        // The old file is never written into, so nothing can cut it short:
        // a second name for it still holds all it held.
        let old = dir.join("old");
        std::fs::hard_link(&file, &old).unwrap();
        super::replace_private(&file, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "one");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "two");
        std::fs::remove_file(&old).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&file).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // The write beside cannot be made: the text that was there stays.
        std::fs::create_dir_all(dir.join("notes.md.part")).unwrap();
        assert!(super::replace_private(&file, "three").is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "two");
        std::fs::remove_dir_all(&dir).unwrap();
    }
    use crate::model::{Message, ToolCall};

    #[test]
    fn a_conversation_comes_back_as_it_was_and_an_empty_one_is_removed() {
        let dir = std::env::temp_dir().join(format!("cutlass-chat-{}", std::process::id()));
        let file = dir.join("chats").join("a.json");
        assert_eq!(load_chat(&file).unwrap(), Vec::new());
        let messages = vec![
            Message::User {
                text: "hi".to_owned(),
            },
            Message::Assistant {
                text: String::new(),
                calls: vec![ToolCall {
                    id: "1".to_owned(),
                    name: "draft.query".to_owned(),
                    arguments: "project".to_owned(),
                }],
            },
            Message::Tool {
                call_id: "1".to_owned(),
                name: "draft.query".to_owned(),
                content: "revision=0".to_owned(),
                is_error: false,
                picture: None,
            },
        ];
        save_chat(&file, &messages).unwrap();
        assert_eq!(load_chat(&file).unwrap(), messages);
        std::fs::write(&file, "not json").unwrap();
        assert!(load_chat(&file).is_err());
        save_chat(&file, &[]).unwrap();
        assert!(!file.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn only_the_owner_reads_a_kept_conversation() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("cutlass-chat-mode-{}", std::process::id()));
        let file = dir.join("a.json");
        let messages = [Message::User {
            text: "hi".to_owned(),
        }];
        let mode =
            |file: &std::path::Path| std::fs::metadata(file).unwrap().permissions().mode() & 0o777;
        save_chat(&file, &messages).unwrap();
        assert_eq!(mode(&file), 0o600);
        // One an earlier build left wider, and a part left by a crash.
        let wide = std::fs::Permissions::from_mode(0o644);
        std::fs::set_permissions(&file, wide.clone()).unwrap();
        let part = dir.join("a.json.part");
        std::fs::write(&part, "half").unwrap();
        std::fs::set_permissions(&part, wide).unwrap();
        save_chat(&file, &messages).unwrap();
        assert_eq!(mode(&file), 0o600);
        assert_eq!(load_chat(&file).unwrap(), messages);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_conversation_is_handed_only_to_the_project_it_was_kept_for() {
        use super::{ChatMiss, load_chat_of, save_chat_of};
        let dir = std::env::temp_dir().join(format!("cutlass-chat-of-{}", std::process::id()));
        let file = dir.join("chats").join("a.json");
        let messages = vec![Message::User {
            text: "about the first project".to_owned(),
        }];
        save_chat_of(&file, "project-2@1700", &messages).unwrap();
        // Its own project reads it, and so does a caller that names none.
        assert_eq!(load_chat_of(&file, "project-2@1700").unwrap(), messages);
        assert_eq!(load_chat(&file).unwrap(), messages);
        // A project made later at the same place does not.
        assert_eq!(
            load_chat_of(&file, "project-2@1900"),
            Err(ChatMiss::Another)
        );
        // One kept before conversations were named is taken by whoever is
        // there, and is the taker's once it is kept again.
        save_chat(&file, &messages).unwrap();
        assert_eq!(load_chat_of(&file, "project-2@1900").unwrap(), messages);
        save_chat_of(&file, "project-2@1900", &messages).unwrap();
        assert_eq!(
            load_chat_of(&file, "project-2@1700"),
            Err(ChatMiss::Another)
        );
        // A file that does not read is told apart from another's.
        std::fs::write(&file, "not json").unwrap();
        assert!(matches!(
            load_chat_of(&file, "project-2@1900"),
            Err(ChatMiss::Unread(_))
        ));
        // None there is an empty conversation for anyone.
        std::fs::remove_file(&file).unwrap();
        assert_eq!(load_chat_of(&file, "project-2@1900").unwrap(), Vec::new());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
