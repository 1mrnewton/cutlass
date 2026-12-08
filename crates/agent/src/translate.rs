//! Caption translation with the assistant's own model.
//!
//! Lines go to the model in batches, each line under a short id, and the
//! model answers strict JSON with the same ids. An answer is checked before
//! it is used: the same ids, once each, no blank line, and no line far
//! longer than the one it translates. A bad answer is asked for once more
//! with what was wrong; a second bad answer, a model that does not answer,
//! or a stop ends the whole translation with nothing kept, so the caller
//! writes nothing to the draft.

use std::fmt;

use serde_json::{Value, json};

use crate::model::{CompletionRequest, Message, Model};

/// What the model is told before a batch: it translates, and answers JSON
/// only.
pub const TRANSLATE_PROMPT: &str = "You translate video captions. \
You are sent JSON: a target language and lines, each with an id and its text. \
Translate every line into the target language, keeping its meaning, tone and register, \
and keep each line about as long as the original so it fits on screen. \
Do not merge, split, drop or add lines. A \"\\n\" in a line is a line break: keep it where it fits. \
Names, numbers and words with no translation stay as they are. \
Answer with JSON only, no other words and no code fence: \
{\"lines\":[{\"id\":\"<the same id>\",\"text\":\"<the translation>\"}]}, one entry per line, in the same order.";

/// How many lines one request carries.
pub const TRANSLATE_BATCH: usize = 20;

/// The longest translated line, in characters, whatever the original.
pub const MAX_LINE: usize = 2_000;

/// One caption to translate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// What the caption says.
    pub text: String,
}

/// Why a translation stopped. The draft is to stay as it was.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslateError {
    /// The model could not be reached, or refused the request.
    Model(String),
    /// The model answered twice with something that is not a translation
    /// of the lines it was sent.
    BadAnswer(String),
    /// The user stopped it.
    Stopped,
    /// There was nothing to translate, or no language to translate into.
    Nothing,
}

impl fmt::Display for TranslateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(message) => write!(formatter, "the model did not translate: {message}"),
            Self::BadAnswer(why) => write!(
                formatter,
                "the model's answer was not a usable translation twice ({why}); try again, or choose a stronger model in Settings › Assistant"
            ),
            Self::Stopped => write!(formatter, "the translation was stopped"),
            Self::Nothing => write!(formatter, "there is nothing to translate"),
        }
    }
}

impl std::error::Error for TranslateError {}

/// `lines` translated into `language` (a name such as "French"), in the
/// same order. `stopped` is asked before each request and after each
/// answer; `progress` hears how many lines are done of how many.
pub fn translate<M: Model + ?Sized>(
    model: &mut M,
    lines: &[Line],
    language: &str,
    stopped: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<String>, TranslateError> {
    let language = language.trim();
    if lines.is_empty() || language.is_empty() {
        return Err(TranslateError::Nothing);
    }
    let mut out = Vec::with_capacity(lines.len());
    progress(0, lines.len());
    for batch in lines.chunks(TRANSLATE_BATCH) {
        out.extend(translate_batch(model, batch, language, stopped)?);
        progress(out.len(), lines.len());
    }
    Ok(out)
}

/// One batch, asked again once if the first answer is bad.
fn translate_batch<M: Model + ?Sized>(
    model: &mut M,
    batch: &[Line],
    language: &str,
    stopped: &dyn Fn() -> bool,
) -> Result<Vec<String>, TranslateError> {
    let ask = batch_ask(batch, language);
    let mut messages = vec![Message::User { text: ask }];
    let mut why = String::new();
    for _ in 0..2 {
        if stopped() {
            return Err(TranslateError::Stopped);
        }
        let completion = model
            .complete(&CompletionRequest {
                messages: messages.clone(),
                tools: Vec::new(),
            })
            .map_err(|error| TranslateError::Model(error.to_string()))?;
        if stopped() {
            return Err(TranslateError::Stopped);
        }
        match read_answer(&completion.text, batch) {
            Ok(lines) => return Ok(lines),
            Err(wrong) => {
                messages.push(Message::Assistant {
                    text: completion.text,
                    calls: Vec::new(),
                });
                messages.push(Message::User {
                    text: format!(
                        "That answer cannot be used: {wrong}. Answer again with JSON only, {{\"lines\":[{{\"id\":...,\"text\":...}}]}}, one entry for each of the {} ids you were sent.",
                        batch.len()
                    ),
                });
                why = wrong;
            }
        }
    }
    Err(TranslateError::BadAnswer(why))
}

/// The JSON a batch is sent as. Ids count from 1 within the batch.
fn batch_ask(batch: &[Line], language: &str) -> String {
    let lines: Vec<Value> = batch
        .iter()
        .enumerate()
        .map(|(index, line)| json!({ "id": (index + 1).to_string(), "text": line.text }))
        .collect();
    json!({ "target_language": language, "lines": lines }).to_string()
}

/// The translations in `answer`, in the order of `batch`, or what is wrong
/// with it.
fn read_answer(answer: &str, batch: &[Line]) -> Result<Vec<String>, String> {
    let value = answer_json(answer).ok_or_else(|| "it is not JSON".to_owned())?;
    let entries = match &value {
        Value::Array(entries) => entries,
        Value::Object(map) => map
            .get("lines")
            .and_then(Value::as_array)
            .ok_or_else(|| "it has no \"lines\" list".to_owned())?,
        _ => return Err("it is not a JSON object".to_owned()),
    };
    if entries.len() != batch.len() {
        return Err(format!(
            "it has {} lines for the {} sent",
            entries.len(),
            batch.len()
        ));
    }
    let mut found: Vec<Option<String>> = vec![None; batch.len()];
    for entry in entries {
        let id = match entry.get("id") {
            Some(Value::String(id)) => id.trim().to_owned(),
            Some(Value::Number(id)) => id.to_string(),
            _ => return Err("a line has no id".to_owned()),
        };
        let slot = id
            .parse::<usize>()
            .ok()
            .and_then(|number| number.checked_sub(1))
            .filter(|index| *index < batch.len())
            .ok_or_else(|| format!("id {id} was not sent"))?;
        if found[slot].is_some() {
            return Err(format!("id {id} is there twice"));
        }
        let text = entry
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if text.is_empty() {
            return Err(format!("line {id} is empty"));
        }
        let original = batch[slot].text.chars().count();
        let longest = original.saturating_mul(5).saturating_add(40).min(MAX_LINE);
        if text.chars().count() > longest {
            return Err(format!("line {id} is far longer than the original"));
        }
        found[slot] = Some(text.to_owned());
    }
    // As many entries as ids, none twice: every id is there.
    Ok(found.into_iter().flatten().collect())
}

/// The JSON in a model's answer: the whole answer, or what lies between
/// its first `{` or `[` and the last matching close, once a reasoning
/// model's thinking and a code fence are set aside.
fn answer_json(answer: &str) -> Option<Value> {
    let mut text = answer.trim();
    if let Some(end) = text.find("</think>") {
        text = text[end + "</think>".len()..].trim();
    }
    if let Ok(value) = serde_json::from_str(text) {
        return Some(value);
    }
    let start = text.find(['{', '['])?;
    let close = if text[start..].starts_with('{') {
        '}'
    } else {
        ']'
    };
    let end = text.rfind(close)?;
    (end > start)
        .then(|| serde_json::from_str(&text[start..=end]).ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::VecDeque;

    use serde_json::{Value, json};

    use super::{Line, TRANSLATE_BATCH, TRANSLATE_PROMPT, TranslateError, translate};
    use crate::chat::{ChatModel, ChatTransport};
    use crate::model::ModelError;

    /// A runner that answers from a list and keeps what it was sent; no
    /// network.
    struct Fake {
        replies: VecDeque<Result<String, ModelError>>,
        sent: Vec<Value>,
    }

    impl ChatTransport for Fake {
        fn post(&mut self, body: &str) -> Result<String, ModelError> {
            self.sent.push(serde_json::from_str(body).unwrap());
            self.replies
                .pop_front()
                .unwrap_or_else(|| Err(ModelError::Inner("no reply left".to_owned())))
        }
    }

    fn says(content: &str) -> Result<String, ModelError> {
        Ok(
            json!({ "choices": [{ "message": { "role": "assistant", "content": content } }] })
                .to_string(),
        )
    }

    fn fake_model(replies: Vec<Result<String, ModelError>>) -> ChatModel<Fake> {
        ChatModel::new(
            Fake {
                replies: replies.into(),
                sent: Vec::new(),
            },
            "test-model",
        )
        .with_system(TRANSLATE_PROMPT)
    }

    fn lines(texts: &[&str]) -> Vec<Line> {
        texts
            .iter()
            .map(|text| Line {
                text: (*text).to_owned(),
            })
            .collect()
    }

    /// What a run returned, and each progress report it made.
    type Ran = (Result<Vec<String>, TranslateError>, Vec<(usize, usize)>);

    fn run(model: &mut ChatModel<Fake>, input: &[Line]) -> Ran {
        let mut seen = Vec::new();
        let result = translate(model, input, "French", &|| false, &mut |done, total| {
            seen.push((done, total));
        });
        (result, seen)
    }

    /// The lines a request carried, as the model reads them.
    fn asked(body: &Value) -> Value {
        let messages = body["messages"].as_array().unwrap();
        let first_user = messages.iter().find(|m| m["role"] == "user").unwrap();
        serde_json::from_str(first_user["content"].as_str().unwrap()).unwrap()
    }

    #[test]
    fn lines_come_back_translated_in_order_in_batches() {
        let input: Vec<Line> = (0..TRANSLATE_BATCH + 2)
            .map(|n| Line {
                text: format!("line {n}"),
            })
            .collect();
        let answer = |range: std::ops::Range<usize>| {
            // Out of order on purpose: the ids put them back.
            let mut entries: Vec<Value> = range
                .clone()
                .enumerate()
                .map(|(index, n)| json!({ "id": (index + 1).to_string(), "text": format!("ligne {n}") }))
                .collect();
            entries.reverse();
            says(&json!({ "lines": entries }).to_string())
        };
        let mut model = fake_model(vec![
            answer(0..TRANSLATE_BATCH),
            answer(TRANSLATE_BATCH..TRANSLATE_BATCH + 2),
        ]);
        let (result, seen) = run(&mut model, &input);
        let out = result.unwrap();
        assert_eq!(out.len(), input.len());
        assert_eq!(out[0], "ligne 0");
        assert_eq!(
            out[TRANSLATE_BATCH + 1],
            format!("ligne {}", TRANSLATE_BATCH + 1)
        );
        assert_eq!(
            seen,
            [
                (0, input.len()),
                (TRANSLATE_BATCH, input.len()),
                (input.len(), input.len())
            ]
        );
        let sent = &model.transport().sent;
        assert_eq!(sent.len(), 2);
        // The model is told to translate, not to edit, and is given no tools.
        assert_eq!(sent[0]["messages"][0]["content"], TRANSLATE_PROMPT);
        assert!(sent[0].get("tools").is_none());
        let first = asked(&sent[0]);
        assert_eq!(first["target_language"], "French");
        assert_eq!(first["lines"].as_array().unwrap().len(), TRANSLATE_BATCH);
        assert_eq!(first["lines"][0], json!({ "id": "1", "text": "line 0" }));
        assert_eq!(
            asked(&sent[1])["lines"][1]["text"],
            format!("line {}", TRANSLATE_BATCH + 1)
        );
    }

    #[test]
    fn a_fenced_or_thinking_answer_is_read() {
        let mut model = fake_model(vec![says(
            "<think>{not this}</think>Here you go:\n```json\n{\"lines\":[{\"id\":1,\"text\":\" Bonjour \"}]}\n```",
        )]);
        let (result, _) = run(&mut model, &lines(&["Hello"]));
        assert_eq!(result.unwrap(), ["Bonjour"]);
    }

    #[test]
    fn a_malformed_answer_is_asked_for_again_once_with_what_was_wrong() {
        let mut model = fake_model(vec![
            says("Sure! Bonjour."),
            says(r#"{"lines":[{"id":"1","text":"Bonjour"}]}"#),
        ]);
        let (result, _) = run(&mut model, &lines(&["Hello"]));
        assert_eq!(result.unwrap(), ["Bonjour"]);
        let sent = &model.transport().sent;
        assert_eq!(sent.len(), 2);
        let retry = sent[1]["messages"].as_array().unwrap();
        // The bad answer and what was wrong with it follow the ask.
        assert_eq!(retry[2]["role"], "assistant");
        assert_eq!(retry[2]["content"], "Sure! Bonjour.");
        let told = retry[3]["content"].as_str().unwrap();
        assert!(told.contains("not JSON"), "{told}");
    }

    #[test]
    fn bad_answers_twice_fail_closed_and_name_the_fault() {
        for (bad, fault) in [
            ("not json at all", "not JSON"),
            (r#"{"lines":[]}"#, "0 lines for the 2 sent"),
            (
                r#"{"lines":[{"id":"1","text":"a"},{"id":"1","text":"b"}]}"#,
                "twice",
            ),
            (
                r#"{"lines":[{"id":"1","text":"a"},{"id":"3","text":"b"}]}"#,
                "id 3 was not sent",
            ),
            (
                r#"{"lines":[{"id":"1","text":"a"},{"id":"2","text":"  "}]}"#,
                "line 2 is empty",
            ),
            (r#"{"lines":[{"id":"1","text":"a"},{"text":"b"}]}"#, "no id"),
            (r#"{"result":"a"}"#, "no \"lines\""),
            ("42", "not a JSON object"),
        ] {
            let mut model = fake_model(vec![says(bad), says(bad), says(r#"{"never":"read"}"#)]);
            let (result, seen) = run(&mut model, &lines(&["Hello", "Bye"]));
            let error = result.unwrap_err();
            assert!(
                matches!(&error, TranslateError::BadAnswer(why) if why.contains(fault)),
                "{bad}: {error}"
            );
            assert!(error.to_string().contains("Settings"), "{error}");
            // Asked twice, and no lines reported done.
            assert_eq!(model.transport().sent.len(), 2, "{bad}");
            assert_eq!(seen, [(0, 2)]);
        }
    }

    #[test]
    fn a_line_far_longer_than_its_original_is_refused() {
        let long = "x".repeat(200);
        let reply = says(&json!({ "lines": [{ "id": "1", "text": long }] }).to_string());
        let mut model = fake_model(vec![reply.clone(), reply]);
        let (result, _) = run(&mut model, &lines(&["Hi"]));
        assert!(
            matches!(result, Err(TranslateError::BadAnswer(why)) if why.contains("far longer"))
        );
        // A long line may be long in translation too, up to a ceiling.
        let ok = "y".repeat(150);
        let mut model = fake_model(vec![says(
            &json!({ "lines": [{ "id": "1", "text": ok }] }).to_string(),
        )]);
        let (result, _) = run(&mut model, &lines(&[&"z".repeat(40)]));
        assert_eq!(result.unwrap(), [ok]);
    }

    #[test]
    fn a_model_that_does_not_answer_fails_without_a_retry() {
        let mut model = fake_model(vec![Err(ModelError::Inner(
            "no local model answered at 127.0.0.1:11434 (timed out)".to_owned(),
        ))]);
        let (result, _) = run(&mut model, &lines(&["Hello"]));
        let error = result.unwrap_err();
        assert!(matches!(&error, TranslateError::Model(m) if m.contains("timed out")));
        assert!(error.to_string().contains("127.0.0.1:11434"), "{error}");
        assert_eq!(model.transport().sent.len(), 1);
        // A refusal from the service reads as the model's own words.
        let mut model = model_refusing();
        let (result, _) = run(&mut model, &lines(&["Hello"]));
        assert!(matches!(result, Err(TranslateError::Model(m)) if m.contains("bad key")));
    }

    fn model_refusing() -> ChatModel<Fake> {
        fake_model(vec![Ok(
            json!({ "error": { "message": "bad key" } }).to_string()
        )])
    }

    #[test]
    fn a_stop_ends_it_between_batches_and_after_an_answer_with_nothing_kept() {
        let input: Vec<Line> = (0..TRANSLATE_BATCH + 1)
            .map(|n| Line {
                text: format!("l{n}"),
            })
            .collect();
        let full: Vec<Value> = (1..=TRANSLATE_BATCH)
            .map(|id| json!({ "id": id.to_string(), "text": "t" }))
            .collect();
        let mut model = fake_model(vec![
            says(&json!({ "lines": full }).to_string()),
            says(r#"{"lines":[{"id":"1","text":"t"}]}"#),
        ]);
        // Stopped once the first answer is in: the second batch is not sent.
        let asks = Cell::new(0);
        let stopped = || {
            asks.set(asks.get() + 1);
            asks.get() > 2
        };
        let result = translate(&mut model, &input, "French", &stopped, &mut |_, _| {});
        assert_eq!(result, Err(TranslateError::Stopped));
        assert_eq!(model.transport().sent.len(), 1);
        // Stopped before it starts: nothing is sent.
        let mut model = fake_model(vec![says("{}")]);
        let result = translate(&mut model, &input, "French", &|| true, &mut |_, _| {});
        assert_eq!(result, Err(TranslateError::Stopped));
        assert!(model.transport().sent.is_empty());
    }

    #[test]
    fn nothing_to_translate_asks_nothing() {
        let mut model = fake_model(Vec::new());
        assert_eq!(run(&mut model, &[]).0, Err(TranslateError::Nothing));
        let result = translate(&mut model, &lines(&["a"]), " ", &|| false, &mut |_, _| {});
        assert_eq!(result, Err(TranslateError::Nothing));
        assert!(model.transport().sent.is_empty());
    }

    #[test]
    fn claude_is_asked_with_the_translation_prompt_and_no_tools() {
        let reply = json!({
            "type": "message",
            "stop_reason": "end_turn",
            "content": [{ "type": "text", "text": "{\"lines\":[{\"id\":\"1\",\"text\":\"Hola\"}]}" }],
        })
        .to_string();
        let mut model = crate::anthropic::ClaudeModel::new(
            Fake {
                replies: vec![Ok(reply)].into(),
                sent: Vec::new(),
            },
            "claude-test",
        )
        .with_system(TRANSLATE_PROMPT);
        let result = translate(
            &mut model,
            &lines(&["Hello"]),
            "Spanish",
            &|| false,
            &mut |_, _| {},
        );
        assert_eq!(result.unwrap(), ["Hola"]);
        let sent = &model.transport().sent[0];
        assert_eq!(sent["system"][0]["text"], TRANSLATE_PROMPT);
        assert!(sent.get("tools").is_none());
    }
}
