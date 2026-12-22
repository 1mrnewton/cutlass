# cutlass-i18n

The app's words in every language, bundled with the app. The desktop calls it
directly and the phones through `ffi`. English is the source and the fallback:
a message a language lacks shows in English.

The files are [Fluent](https://projectfluent.org/fluent/guide/):

```
locales/<tag>/language.ftl    the language's own name, and its direction
locales/<tag>/<area>.ftl      one file per area of the app: menu, settings, ...
```

The build script embeds every folder and every `.ftl` it finds. There is no
list to keep.

## Add a language

1. Make `locales/<tag>/`, named by the language's tag: `sw`, `nl`, `pt-PT`.
2. Write `language.ftl` in it. The name is in the language itself.

   ```
   language-name = Kiswahili
   language-direction = ltr
   ```

3. Copy area files from `locales/en` and translate the values. Any file and
   any message may be missing.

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

Leave key glyphs, file formats, the user's own names, project data, the
assistant's tool names and log lines as they are.

Never build a sentence out of pieces: word order differs. Give the message a
variable. A plural always goes through `{ $count -> ... }`.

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

`locales/en/sample.ftl` is only for this crate's tests.
