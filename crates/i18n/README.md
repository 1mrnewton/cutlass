# cutlass-i18n

The app's words in every language, bundled with the app. The desktop calls it
directly and the phones through `ffi`. English is the source and the fallback:
a message a language lacks shows in English.

The files are [Fluent](https://projectfluent.org/fluent/guide/):

```
locales/<tag>/language.ftl    the language's own name, and its direction
locales/<tag>/<area>.ftl      one file per area of the app: menu, settings, ...
locales/<tag>/glossary.txt    the word to use for each editing term
```

The build script embeds every folder and every `.ftl` it finds. There is no
list to keep.

## Add a language

1. `cargo run -p i18n -- new-language sw` makes `locales/sw/` and a sheet with
   every English message.
2. Fill in `locales/sw/glossary.txt` if it is there, then the sheet. The name
   is in the language itself.
3. `cargo run -p i18n -- apply target/i18n/todo/sw.ftl` checks the sheet and
   writes the files.

By hand it is the same: a folder named by the language's tag (`sw`, `pt-PT`)
with a `language.ftl` in it. Any other file and any message may be missing.

```
language-name = Kiswahili
language-direction = ltr
```

That is all: no line of code changes, and the language is in `languages()` at
the next build. `a_language_is_added_by_adding_its_folder` holds this. The
crate's tests name the languages the app ships, so add the tag to `TAGS` in
`src/tests.rs` once it is meant to stay.

A language with more than one written form in use, such as Chinese, may also
need a rule in `Catalog::closest`, which picks one for the system's tag.

Plurals come from `intl_pluralrules`, whose data misreads a few languages.
`src/plural.rs` says which and puts them right; for a new language, add its rule
to `expected_plural` in the tests to have it checked.

## Add a message

Write it in `locales/en/<area>.ftl`. Its id starts with the area, and the
comment tells a translator where it shows and what the variables are.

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

```rust
t!("menu-save")                      // &'static str
t!("menu-clips", count = clips)      // String
text(&format!("action-{id}"))        // an id made at run time: declare it,
keys!("action-");                    // so the tools count it as used
matches("effect-glow", query)        // a search, in English and the language
```

Then fill in the other languages in one go:

```
cargo run -p i18n -- todo                          # a sheet per language
                                                   # fill in target/i18n/todo/*.ftl
cargo run -p i18n -- apply target/i18n/todo/*.ftl
cargo run -p i18n -- check
```

A message that is not translated yet shows in English and is only a warning, so
it never holds up a feature.

Leave key glyphs, file formats, the user's own names, project data, the
assistant's tool names and log lines as they are.

Never build a sentence out of pieces: word order differs. Give the message a
variable. A plural always goes through `{ $count -> ... }`.

Do not use terms (`-brand`), other messages (`{ menu-save }`) or functions in a
message: a language that lacks the other one could not fall back to English.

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

`glossary.txt` has one `term = words` to a line. The English one says what each
term means in a video editor, the others which word they use, so that a clip is
called the same everywhere. A sheet shows the terms that occur in a message.

## The commands

All are `cargo run -p i18n -- ...`.

| Command | Does |
|---|---|
| `check` | Lists what is broken, and fails if anything is. Missing, stale and unused messages are warnings |
| `todo [--lang TAG] [--out PATH]` | Writes a sheet per language to `target/i18n/todo`. `--out` names a file with `--lang`, a folder without it; `-` prints it. It does not write over a sheet that has words in it which are not applied |
| `apply FILE...` | Checks each sheet, then files it in the English order, or refuses it whole and says each line to put right |
| `new-language TAG` | Makes the folder, a glossary to fill in, and the first sheet |
| `status [--release]` | How far each language is. `--release` adds the ids, for the release notes |
| `pseudo` | Writes the stretched English to `target/i18n/pseudo`, to look at |

A sheet is a `.ftl` file with `____` in place of each translation. An entry left
at `____` is skipped and comes back in the next sheet; one half filled is
refused. The comments may be dropped from a sheet, as long as its first line
(`### Language: ar`) or its name says the language. An entry whose English
changed after the sheet was made is not written, and `apply` says so.

`apply` refuses an unknown id; a variable that is lost or invented; a missing
plural form or case; changed markup, addresses, key glyphs, shortcuts or file
formats; a lost `…`; empty text; and control characters. A plural form that one
number alone takes ("one clip") may leave the number out.

`check` holds the filed translations to the same rules. It also fails on an
English message with no note, an id that does not start with its file's area,
an id written twice, and a file it cannot read. It does not judge a stale
translation: English moved on, and the app shows English where the old words no
longer resolve. When `apply` rewrites a file, it drops messages that English no
longer has. The tool's own tests run `check` on these files, so CI does too.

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
