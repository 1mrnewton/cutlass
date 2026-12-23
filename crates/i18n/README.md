# cutlass-i18n

The app's words in every language, bundled with the app. The desktop calls it
directly and the phones through `ffi`. English is the source and the fallback:
a message a language lacks shows in English.

The files are [Fluent](https://projectfluent.org/fluent/guide/):

```
locales/<tag>/language.ftl    the language's own name, its direction and its decimal sign
locales/<tag>/<area>.ftl      one file per area of the app: menu, settings, ...
locales/<tag>/glossary.txt    the word to use for each editing term
```

The build script embeds every folder and every `.ftl` it finds. There is no
list to keep.

This file is the guide: follow it whenever a feature brings words, or the app
gets a language. The commands are explained [below](#the-commands).

## Add a feature's words

1. **Write the English** in `locales/en/<area>.ftl`. The id starts with the
   area. The comment is required: it tells a translator where the words show,
   what each variable is, and how long they may be. A new area is a new file.

   ```
   # Menu item. Saves the open project. Keep it one or two words.
   menu-save = Save
   # Under a bin's name. $count is how many clips are in it.
   menu-clips =
       { $count ->
           [one] { $count } clip
          *[other] { $count } clips
       }
   ```

2. **Ask for it** in the code.

   ```rust
   t!("menu-save")                      // &'static str
   t!("menu-save.tooltip")              // an attribute of it
   t!("menu-clips", count = clips)      // String
   Label::Id("menu-save")               // in a const table of the desktop
   text(&format!("action-{id}"))        // an id made at run time: declare it,
   keys!("action-");                    // so the tool counts it as used
   matches("effect-glow", query)        // a search, in English and the language
   t!("menu-size", size = decimal(gigabytes, 1))   // 2.5, and 2,5 in German
   ```

3. **Make a sheet for each language**, all at once.

   ```
   cargo run -p i18n -- todo
   ```

4. **Fill in the sheets**, `target/i18n/todo/<tag>.ftl`: put the translation
   where each `____` is, with the words the sheet's glossary lines give. An entry
   such as `glossary-blend-mode` asks for the word itself, for `glossary.txt`.
   Every language in the same change; an agent does them all in one go.

5. **File them and check.** `apply` refuses a sheet that lost a variable, a
   plural form or markup, and names each line.

   ```
   cargo run -p i18n -- apply target/i18n/todo/*.ftl
   cargo run -p i18n -- check
   ```

6. If you moved words out of the code, take them off the lists:
   `cargo run -p i18n -- literals --shrink`.

A message that is not translated yet shows in English and is only a warning, so
it never holds up a feature. The release's summary lists what is still missing.

To change English words, edit them and do steps 3 to 5: the translations made
from the old words come up again. To correct a translation, change its words in place
and leave the line above them. To take a message away, delete it from the
code and the English, then run `cargo run -p i18n -- tidy`, which takes it out of
every other language.

### How to write a message

- Leave key glyphs, file formats, the user's own names, project data, the
  assistant's tool names and log lines as they are.
- Where another message does something else but could get the same words, say so in
  the note with `Unlike` and its id: `# Cuts the picture. Unlike action-cut, ...`.
  `apply` and `check` then refuse one word for both, as Indonesian has for Cut and
  Crop.
- Never build a sentence out of pieces: word order differs. Give the message a
  variable. A plural always goes through `{ $count -> ... }`.
- Give a message its number as a number, never as text from `format!`, which keeps the
  English point in every language. `decimal(number, places)` rounds one and shows all
  its places. Digits are 0 to 9 in every language, and thousands are not grouped.
- Do not use terms (`-brand`), other messages (`{ menu-save }`) or functions in a
  message: a language that lacks the other one could not fall back to English.

### On the phones

Swift and Kotlin get the same words through `ffi`: `languages()` for the list in
the settings, `setLanguage(setting, systemTags)` at start and when the setting
changes, `text(id, args)` for one message and `texts(ids)` for a screen's words
in one call. A count goes in as `TextValue.whole`, so that it picks the plural. A
fraction goes in as `TextValue.decimal`, rounded first; it gets the language's own
decimal sign.

The tool does not read Swift or Kotlin. Declare the ids only they ask for, or the
start those share, with `keys!` in `crates/ffi/src/language.rs`; without that the
message counts as unused and `cargo test -p i18n` fails. A misspelled id in
their code is not found by any test: it shows its own words and is logged.

### Leave room for longer words

Other languages often need a third more room than English, so no width is made
to fit an English word. In a dialog of the desktop, `choice_row` and
`choices_row` widen the column of names to the longest one and put choices that
do not fit in a second line; `ui::Check::wrap` does that for a check box, and
`ui::Button::width_of` tells how wide a column of buttons has to be. Look at the
result in [`en-XA`](#see-what-is-not-translated).

## What the tests hold you to

The tests of `tools/i18n` read the code of the desktop and of every crate that
depends on this one, tests left out. `cargo test -p i18n` fails when

- `t!`, `text`, `both`, `matches`, `Label::Id` or `keys!` names a message or an
  attribute that English lacks;
- `t!` gives other variables than the message uses, or one that needs a variable
  is asked for without;
- an English message is used by no code. An id made at run time, or kept in a
  constant, is declared with `keys!`: the whole id, or its start ending in `-`;
- new words are written into the desktop's code, or listed ones are gone.

`text`, `both` and `matches` are found when they come from a `use cutlass_i18n::...`
in the same file or are called by path.

### Words in the code

`tools/i18n/literals` lists the words still written into `apps/desktop/src`, a
file for each source file. The lists only get shorter. A literal counts as words
when it has three letters in a row and either starts with a capital or has a
space. Left out are logs, panics, asserts, attributes, comments, tests, patterns
and comparisons, paths and file names, widget ids, and the `Display` of a type
whose name ends in `Error`.

A new one that a user reads becomes a message, as above. One that no user reads
says so, with the reason, on its line or in the comment just above it:

```rust
// i18n: not shown: the thread's name.
.name("cover strip".to_owned())
```

`literals --shrink` takes what is gone off the lists. Code that moves to another
file takes its words along as messages, for the lists do not move with it.

## Add a language

1. `cargo run -p i18n -- new-language sw` makes `locales/sw/` and a sheet,
   `target/i18n/todo/sw.ftl`, with every term of the glossary and every English
   message.
2. Fill in the sheet from the top. The name is in the language itself, and the
   terms come before the messages that use them.
3. `cargo run -p i18n -- apply target/i18n/todo/sw.ftl` checks the sheet and
   writes the files. Then run `check`.

By hand it is the same: a folder named by the language's tag (`sw`, `pt-PT`)
with a `language.ftl` in it. Any other file and any message may be missing.

```
language-name = Kiswahili
language-direction = ltr
language-decimal = .
```

That is all: no line of code changes, and the language is in `languages()` at
the next build. `a_language_is_added_by_adding_its_folder` holds this. No test
may count the languages or list all of them, or the next one breaks it: ask
`languages()`, and name only those the test is about.

A language with more than one written form in use, such as Chinese, may also
need a rule in `Catalog::closest`, which picks one for the system's tag.

A new script needs nothing here either: the desktop window draws what its own
faces lack with the fonts on the computer (`apps/desktop/src/ui_fonts.rs`). Where
none has the letters, the list of languages shows the tag and says a font is
needed. A language that draws Han characters its own way needs a line in
`Han::of_language` in `cutlass-playback`.

Plurals come from `intl_pluralrules`, whose data misreads a few languages.
`src/plural.rs` says which and puts them right. For a new language you may add
its rule to `expected_plural` in the tests, to have it checked too.

## The glossary

`glossary.txt` keeps one word for one thing, so that a clip is called the same
in every menu. It has one `term = words` to a line; `#` starts a comment line and
empty lines are skipped.

```
# locales/en/glossary.txt: what the term means in a video editor
playhead = The line on the timeline that marks the moment being shown
# locales/de/glossary.txt: the word German uses for it
playhead = Abspielkopf
```

The term is the English one, in the singular and in lower case (but `LUT`), and
is written the same in every file. English says what it means; a language gives its own
word, as video editors in that language already say it. `____` marks a word still
to be chosen. A sheet shows the terms that occur in each message, also in the
plural. `check` fails on a line it cannot read or a term written twice, and warns
about terms a language has no word for or English does not know.

A feature that brings a new editing term adds it to the English glossary. The
sheets then ask for it before the messages, as `glossary-blend-mode = ____` for
"blend mode", and `apply` files the word in the language's `glossary.txt`.

To take a term away, delete its line from the English glossary and run `tidy`,
which takes it out of every language. To rename one, change its line and run
`tidy`: the sheets then ask for a word for the new term.

## What a translation carries

```
# en: 87ba3e77
menu-save = Sichern
```

The line above it is the fingerprint of the English it was made from: its value
and attributes, not its note. When the English changes the two no longer match,
and the translation is stale. It still shows, but the next sheet asks for it
again, with the old words beside the new. `apply` writes this line; a
translation written by hand has none and counts as stale. `language.ftl` holds
facts and needs none.

## The commands

All are `cargo run -p i18n -- ...`.

| Command | Does |
|---|---|
| `check` | Lists what is broken, in the languages and in the code, and fails if anything is. Missing and stale translations are warnings, and so are those of messages English no longer has |
| `todo [--lang TAG] [--out PATH]` | Writes a sheet per language to `target/i18n/todo`. `--out` names a file with `--lang`, a folder without it; `-` prints it. It does not write over a sheet that has words in it which are not applied |
| `apply FILE...` | Checks each sheet, then files it in the English order, or refuses it whole and says each line to put right |
| `tidy` | Takes the messages and glossary terms English no longer has out of the other languages, and the message files that are left empty |
| `new-language TAG` | Makes the folder, a glossary to fill in, and the first sheet |
| `status [--release]` | How far each language is. `--release` adds the ids, for the release notes |
| `literals [--shrink]` | Checks the [words in the code](#words-in-the-code) alone. `--shrink` takes off the lists what is gone |
| `literals --after-merge` | Also adds what is new to the lists. Only for the job that combines branches begun before the lists were there; never to get a feature through |
| `pseudo` | Writes the stretched English to `target/i18n/pseudo`, to look at |

A sheet is a `.ftl` file with `____` in place of each translation. An entry left
at `____` is skipped and comes back in the next sheet; one half filled is
refused. The comments may be dropped from a sheet, as long as its first line
(`### Language: ar`) or its name says the language. An entry whose English
changed after the sheet was made is not written, and `apply` says so.

`apply` refuses an unknown id; a variable that is lost or invented; a missing
plural form or case; changed markup, addresses, key glyphs, shortcuts or file
formats; a lost `…`; empty text; control characters; and the same words for two
messages of which the English note says that they are unlike. A plural form that one
number alone takes ("one clip") may leave the number out.

`check` holds the filed translations to the same rules. It also fails on an
English message with no note, an id that does not start with its file's area,
an id written twice, and a file it cannot read. It does not judge a stale
translation: English moved on, and the app shows English where the old words no
longer resolve. When `apply` rewrites a file, it drops messages that English no
longer has. The tool's own tests run all of it, so CI does too.

## What a lookup does

- `t!` without variables returns `&'static str` from a table made once per
  language, and remembers the message's place at the call site. It does not
  allocate, so it can be called on every frame.
- With variables it formats at each call, which takes microseconds.
- A translation that does not resolve falls back to English and is logged once.
  An id English lacks shows its own words (`menu-save-as` gives "Save as") and
  is logged once.
- Variables in a right-to-left language are wrapped in invisible isolates, so a
  Latin file name does not reorder the line. Other languages have none.
- `within(language, ...)` changes the language for one thread. Tests use it;
  `set_current` is the whole process's.

## See what is not translated

A debug build started with `CUTLASS_LANGUAGE=en-XA` shows English accented, a
third longer and in brackets. Words without brackets were never moved to a
message, and a missing bracket is clipped. Any other tag works there too.

`locales/en/sample.ftl` is only for this crate's tests. The tool leaves it out.
