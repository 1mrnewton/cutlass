//! The app's Rust: which messages it asks for, and which words are still
//! written into it.
//!
//! `syn` says which parts of a file are tests, patterns and error types. The
//! rest is read token by token, since much of it is inside macros, whose
//! contents `syn` leaves alone.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use proc_macro2::{Delimiter, LineColumn, Span, TokenStream, TokenTree};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};

use crate::tree::{listed, optional};

/// Where the desktop's words are written.
const DESKTOP: &str = "apps/desktop/src";

/// The crate that owns the messages. Its own tests ask for ids that no one
/// has.
const OWNER: &str = "crates/i18n";

/// Marks a literal that no user reads. The reason follows it.
pub(crate) const EXEMPT: &str = "i18n: not shown";

/// Macros whose words go to a log, a terminal, a programmer or the compiler.
const QUIET_MACROS: [&str; 28] = [
    "assert",
    "assert_eq",
    "assert_ne",
    "cfg",
    "compile_error",
    "debug",
    "debug_assert",
    "debug_assert_eq",
    "debug_assert_ne",
    "env",
    "eprint",
    "eprintln",
    "error",
    "include",
    "include_bytes",
    "include_str",
    "info",
    "log",
    "matches",
    "option_env",
    "panic",
    "print",
    "println",
    "todo",
    "trace",
    "unimplemented",
    "unreachable",
    "warn",
];

/// Methods that take a reason for a panic, text to look for, or what tells
/// one widget from another.
const QUIET_METHODS: [&str; 20] = [
    "contains",
    "ends_with",
    "eq_ignore_ascii_case",
    "expect",
    "expect_err",
    "find",
    "id_salt",
    "push_id",
    "request_discard",
    "rfind",
    "rsplit",
    "rsplit_once",
    "split",
    "split_once",
    "starts_with",
    "strip_prefix",
    "strip_suffix",
    "trim_end_matches",
    "trim_start_matches",
    "with",
];

/// Functions that take a path, a program, or a widget's own id.
const QUIET_CALLS: [(&str, &str); 8] = [
    ("ComboBox", "from_id_salt"),
    ("Command", "new"),
    ("Id", "new"),
    ("Id", "unique"),
    ("Path", "new"),
    ("PathBuf", "from"),
    ("env", "var"),
    ("env", "var_os"),
];

/// How code asks for a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum How {
    /// `t!`, with the variables it gives.
    Macro(BTreeSet<String>),
    /// `text`, `both`, `matches` or `Label::Id`, which give none.
    Plain,
    /// `keys!`: an id, or the start of ids when it ends in `-`.
    Declared,
}

/// A place in the code that names a message.
#[derive(Clone, Debug)]
pub(crate) struct Use {
    pub(crate) line: usize,
    pub(crate) id: String,
    pub(crate) how: How,
}

/// Words written into the code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Literal {
    pub(crate) line: usize,
    pub(crate) text: String,
}

/// One file of the app, without its tests.
#[derive(Debug, Default)]
pub(crate) struct Source {
    /// From the top of the repository, with `/`.
    pub(crate) path: String,
    pub(crate) uses: Vec<Use>,
    pub(crate) literals: Vec<Literal>,
    /// Lines with an [`EXEMPT`] that gives no reason.
    pub(crate) unexplained: Vec<usize>,
}

/// The app's code.
#[derive(Debug, Default)]
pub(crate) struct Code {
    /// The desktop's files, by their path under `apps/desktop/src`.
    pub(crate) desktop: Vec<(String, Source)>,
    /// The files of the other crates that use the messages.
    pub(crate) shared: Vec<Source>,
}

impl Code {
    pub(crate) fn open(repo: &Path) -> Result<Self, String> {
        let desktop = sources(repo, Path::new(DESKTOP))?
            .into_iter()
            .map(|source| {
                let name = source.path.strip_prefix(DESKTOP).unwrap_or(&source.path);
                (name.trim_start_matches('/').to_owned(), source)
            })
            .collect();
        let mut shared = Vec::new();
        for package in packages(repo)? {
            shared.extend(sources(repo, &package.join("src"))?);
        }
        Ok(Self { desktop, shared })
    }

    /// Every place that names a message, with its file.
    pub(crate) fn uses(&self) -> impl Iterator<Item = (&Source, &Use)> {
        self.desktop
            .iter()
            .map(|(_, source)| source)
            .chain(&self.shared)
            .flat_map(|source| source.uses.iter().map(move |one| (source, one)))
    }
}

/// The crates that depend on the messages, other than the one that owns them.
fn packages(repo: &Path) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    let mut folders = vec![PathBuf::from("crates")];
    while let Some(folder) = folders.pop() {
        if !repo.join(&folder).is_dir() {
            continue;
        }
        for (name, path) in listed(&repo.join(&folder))? {
            let package = folder.join(name);
            if !path.is_dir() || package == Path::new(OWNER) {
                continue;
            }
            match optional(&path.join("Cargo.toml"))? {
                Some(manifest) if manifest.contains("cutlass-i18n") => found.push(package),
                Some(_) => {}
                // A folder of crates, such as crates/codecs.
                None => folders.push(package),
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Reads every `.rs` file under a source folder but the ones that hold only
/// tests.
fn sources(repo: &Path, folder: &Path) -> Result<Vec<Source>, String> {
    let mut files = Vec::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(folder) = folders.pop() {
        for (name, path) in listed(&repo.join(&folder))? {
            if path.is_dir() {
                folders.push(folder.join(name));
            } else if name.ends_with(".rs") {
                files.push(folder.join(name));
            }
        }
    }
    files.sort();
    let mut tests = Vec::new();
    let mut read = Vec::new();
    for file in files {
        let path = repo.join(&file);
        let text =
            fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let shown = file.to_string_lossy().replace('\\', "/");
        let (source, modules) = Source::read(&shown, &text)?;
        tests.extend(modules.into_iter().map(|module| place(&file, &module)));
        read.push((file, source));
    }
    read.retain(|(file, _)| {
        !tests
            .iter()
            .any(|test| *file == test.with_extension("rs") || file.starts_with(test))
    });
    Ok(read.into_iter().map(|(_, source)| source).collect())
}

/// Where a module declared in `file` lives: its folder, or its file without
/// `.rs`.
fn place(file: &Path, module: &TestModule) -> PathBuf {
    let folder = file.parent().unwrap_or(Path::new(""));
    let stem = file.file_stem().unwrap_or_default();
    match module {
        TestModule::At(path) => folder.join(path).with_extension(""),
        TestModule::Named(names) => {
            let base = if stem == "lib" || stem == "main" || stem == "mod" {
                folder.to_owned()
            } else {
                folder.join(stem)
            };
            names.iter().fold(base, |path, name| path.join(name))
        }
    }
}

/// A module of tests in a file of its own.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TestModule {
    /// By the names of the modules it is in.
    Named(Vec<String>),
    /// With a `#[path]`.
    At(String),
}

impl Source {
    /// Reads one file, and names the modules of tests it declares.
    pub(crate) fn read(path: &str, text: &str) -> Result<(Self, Vec<TestModule>), String> {
        let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
        let text = text.as_str();
        let fail = |at: LineColumn, error: &dyn std::fmt::Display| {
            format!("{path}:{}: cannot be read as Rust: {error}", at.line)
        };
        let stream: TokenStream = text
            .parse()
            .map_err(|error: proc_macro2::LexError| fail(error.span().start(), &error))?;
        let file: syn::File =
            syn::parse2(stream.clone()).map_err(|error| fail(error.span().start(), &error))?;
        let mut source = Self {
            path: path.to_owned(),
            ..Self::default()
        };
        if only_tests(&file.attrs) {
            return Ok((source, Vec::new()));
        }
        let mut parts = Parts::default();
        parts.visit_file(&file);
        let remarks = Remarks::of(text);
        source.unexplained.clone_from(&remarks.unexplained);
        let mut walk = Walk {
            tests: Ranges::of(parts.tests),
            silent: Ranges::of(parts.silent),
            names: parts.names,
            remarks,
            source: &mut source,
        };
        walk.stream(stream, Quiet::No);
        Ok((source, parts.modules))
    }
}

/// What `syn` knows of a file and its tokens do not show.
#[derive(Default)]
struct Parts {
    /// Code that is only built for tests.
    tests: Vec<Span>,
    /// Patterns and the words of error types.
    silent: Vec<Span>,
    /// What the file calls the functions of `cutlass_i18n`.
    names: HashMap<String, String>,
    modules: Vec<TestModule>,
    inside: Vec<String>,
}

impl<'ast> Visit<'ast> for Parts {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        if !only_tests(attributes(item)) {
            return visit::visit_item(self, item);
        }
        self.tests.push(item.span());
        if let syn::Item::Mod(module) = item
            && module.content.is_none()
        {
            self.modules.push(path_of(&module.attrs).map_or_else(
                || {
                    let mut names = self.inside.clone();
                    names.push(module.ident.to_string());
                    TestModule::Named(names)
                },
                TestModule::At,
            ));
        }
    }

    fn visit_item_mod(&mut self, module: &'ast syn::ItemMod) {
        self.inside.push(module.ident.to_string());
        visit::visit_item_mod(self, module);
        self.inside.pop();
    }

    fn visit_item_impl(&mut self, block: &'ast syn::ItemImpl) {
        let of_error = match &*block.self_ty {
            syn::Type::Path(path) => path.path.segments.last(),
            _ => None,
        }
        .is_some_and(|name| name.ident.to_string().ends_with("Error"));
        let said = block.trait_.as_ref().is_some_and(|(path, _)| {
            path.segments.last().is_some_and(|name| {
                ["Display", "Debug", "Error"]
                    .iter()
                    .any(|one| name.ident == one)
            })
        });
        if of_error && said {
            self.silent.push(block.span());
        }
        visit::visit_item_impl(self, block);
    }

    fn visit_item_use(&mut self, item: &'ast syn::ItemUse) {
        match &item.tree {
            syn::UseTree::Path(path) if path.ident == "cutlass_i18n" => {
                named(&path.tree, &mut self.names);
            }
            syn::UseTree::Rename(one) if one.ident == "cutlass_i18n" => {
                self.names.insert(one.rename.to_string(), "self".to_owned());
            }
            _ => {}
        }
    }

    fn visit_impl_item(&mut self, item: &'ast syn::ImplItem) {
        let attributes = match item {
            syn::ImplItem::Const(one) => &one.attrs,
            syn::ImplItem::Fn(one) => &one.attrs,
            syn::ImplItem::Type(one) => &one.attrs,
            syn::ImplItem::Macro(one) => &one.attrs,
            _ => return visit::visit_impl_item(self, item),
        };
        if only_tests(attributes) {
            self.tests.push(item.span());
        } else {
            visit::visit_impl_item(self, item);
        }
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        if only_tests(&local.attrs) {
            self.tests.push(local.span());
        } else {
            visit::visit_local(self, local);
        }
    }

    fn visit_expr_block(&mut self, block: &'ast syn::ExprBlock) {
        if only_tests(&block.attrs) {
            self.tests.push(block.span());
        } else {
            visit::visit_expr_block(self, block);
        }
    }

    fn visit_field_value(&mut self, field: &'ast syn::FieldValue) {
        if only_tests(&field.attrs) {
            self.tests.push(field.span());
        } else {
            visit::visit_field_value(self, field);
        }
    }

    fn visit_arm(&mut self, arm: &'ast syn::Arm) {
        if only_tests(&arm.attrs) {
            self.tests.push(arm.span());
        } else {
            visit::visit_arm(self, arm);
        }
    }

    fn visit_pat(&mut self, pattern: &'ast syn::Pat) {
        if let syn::Pat::Lit(literal) = pattern {
            self.silent.push(literal.span());
        }
        visit::visit_pat(self, pattern);
    }
}

fn attributes(item: &syn::Item) -> &[syn::Attribute] {
    use syn::Item;
    match item {
        Item::Const(one) => &one.attrs,
        Item::Enum(one) => &one.attrs,
        Item::ExternCrate(one) => &one.attrs,
        Item::Fn(one) => &one.attrs,
        Item::ForeignMod(one) => &one.attrs,
        Item::Impl(one) => &one.attrs,
        Item::Macro(one) => &one.attrs,
        Item::Mod(one) => &one.attrs,
        Item::Static(one) => &one.attrs,
        Item::Struct(one) => &one.attrs,
        Item::Trait(one) => &one.attrs,
        Item::Type(one) => &one.attrs,
        Item::Union(one) => &one.attrs,
        Item::Use(one) => &one.attrs,
        _ => &[],
    }
}

/// Whether what carries these attributes is built for tests alone.
fn only_tests(attributes: &[syn::Attribute]) -> bool {
    attributes.iter().any(|attribute| {
        let path = attribute.path();
        if path.is_ident("cfg") {
            return attribute
                .parse_args::<syn::Meta>()
                .is_ok_and(|condition| needs_test(&condition));
        }
        // `#[test]`, and those of other harnesses that end in it.
        path.segments
            .last()
            .is_some_and(|name| name.ident == "test")
    })
}

fn needs_test(condition: &syn::Meta) -> bool {
    let syn::Meta::List(list) = condition else {
        return condition.path().is_ident("test");
    };
    let parts = list.parse_args_with(
        syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
    );
    let Ok(parts) = parts else {
        return false;
    };
    if list.path.is_ident("all") {
        parts.iter().any(needs_test)
    } else {
        list.path.is_ident("any") && !parts.is_empty() && parts.iter().all(needs_test)
    }
}

/// The file a `#[path = "..."]` names.
fn path_of(attributes: &[syn::Attribute]) -> Option<String> {
    attributes.iter().find_map(|attribute| {
        let syn::Meta::NameValue(pair) = &attribute.meta else {
            return None;
        };
        let syn::Expr::Lit(value) = &pair.value else {
            return None;
        };
        match &value.lit {
            syn::Lit::Str(path) if pair.path.is_ident("path") => Some(path.value()),
            _ => None,
        }
    })
}

/// What a `use cutlass_i18n::...` brings in, by the name it has here.
fn named(tree: &syn::UseTree, names: &mut HashMap<String, String>) {
    match tree {
        syn::UseTree::Name(one) => {
            names.insert(one.ident.to_string(), one.ident.to_string());
        }
        syn::UseTree::Rename(one) => {
            names.insert(one.rename.to_string(), one.ident.to_string());
        }
        syn::UseTree::Group(group) => {
            for one in &group.items {
                named(one, names);
            }
        }
        syn::UseTree::Glob(_) => {
            for name in ["text", "both", "matches"] {
                names.insert(name.to_owned(), name.to_owned());
            }
        }
        _ => {}
    }
}

/// Stretches of a file, to ask whether a place is in one.
struct Ranges(Vec<(LineColumn, LineColumn)>);

impl Ranges {
    fn of(spans: Vec<Span>) -> Self {
        let mut all: Vec<_> = spans
            .iter()
            .map(|span| (span.start(), span.end()))
            .collect();
        all.sort();
        let mut apart: Vec<(LineColumn, LineColumn)> = Vec::new();
        for (start, end) in all {
            match apart.last_mut() {
                Some(last) if start < last.1 => last.1 = last.1.max(end),
                _ => apart.push((start, end)),
            }
        }
        Self(apart)
    }

    fn hold(&self, at: LineColumn) -> bool {
        let after = self.0.partition_point(|(start, _)| *start <= at);
        after
            .checked_sub(1)
            .and_then(|last| self.0.get(last))
            .is_some_and(|(_, end)| at < *end)
    }
}

/// The comments that exempt a line.
struct Remarks {
    /// By line, from 0: whether a comment on it, or just above, says so.
    exempt: Vec<bool>,
    unexplained: Vec<usize>,
}

impl Remarks {
    fn of(text: &str) -> Self {
        let mut remarks = Self {
            exempt: Vec::new(),
            unexplained: Vec::new(),
        };
        // An exemption in the comment lines just above.
        let mut above = false;
        for (line, words) in (1..).zip(text.lines()) {
            let comment = words.find("//").map(|at| &words[at..]);
            let said = comment.and_then(|comment| {
                comment
                    .trim_start_matches('/')
                    .trim_start()
                    .strip_prefix(EXEMPT)
            });
            let explained = said.is_some_and(|why| {
                why.chars().filter(|letter| letter.is_alphabetic()).count() >= 3
            });
            if said.is_some() && !explained {
                remarks.unexplained.push(line);
            }
            remarks.exempt.push(above || explained);
            above = words.trim_start().starts_with("//") && (above || explained);
        }
        remarks
    }

    fn exempt(&self, line: usize) -> bool {
        line.checked_sub(1)
            .and_then(|line| self.exempt.get(line))
            .copied()
            .unwrap_or(false)
    }
}

/// Whether the words in a place are read by a user.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Quiet {
    No,
    /// The arguments themselves are not, but a closure among them may draw.
    Arguments,
    /// An argument of `join`: a folder's name, or what goes between words.
    Joined,
    /// Nothing in here is.
    All,
}

struct Walk<'s> {
    tests: Ranges,
    silent: Ranges,
    names: HashMap<String, String>,
    remarks: Remarks,
    source: &'s mut Source,
}

impl Walk<'_> {
    fn stream(&mut self, stream: TokenStream, quiet: Quiet) {
        let tokens: Vec<TokenTree> = stream.into_iter().collect();
        for at in 0..tokens.len() {
            let start = tokens[at].span().start();
            if self.tests.hold(start) {
                continue;
            }
            match &tokens[at] {
                TokenTree::Literal(literal) => {
                    if let syn::Lit::Str(text) = syn::Lit::new(literal.clone())
                        && !self.silent.hold(start)
                        && !compared(&tokens, at)
                    {
                        self.words(text.value(), text.span(), quiet);
                    }
                }
                TokenTree::Group(group) if !is_attribute(&tokens, at) => {
                    let inside = self.group(&tokens, at, quiet);
                    self.stream(group.stream(), inside);
                }
                _ => {}
            }
        }
    }

    /// Notes the messages asked for by what a group belongs to, and says how
    /// its words are to be read.
    fn group(&mut self, tokens: &[TokenTree], at: usize, quiet: Quiet) -> Quiet {
        let TokenTree::Group(group) = &tokens[at] else {
            return quiet;
        };
        let nested = match (quiet, group.delimiter()) {
            (Quiet::All, _) => Quiet::All,
            (_, Delimiter::Brace) => Quiet::No,
            _ => quiet,
        };
        let line = tokens[at].span().start().line;
        let before = |back: usize| at.checked_sub(back).and_then(|at| tokens.get(at));
        if is_mark(before(1), '!')
            && let Some(TokenTree::Ident(name)) = before(2)
        {
            let name = name.to_string();
            let name = name.as_str();
            if name == "t" {
                self.asked(line, group.stream(), true);
                return Quiet::No;
            }
            if name == "keys" {
                for token in group.stream() {
                    if let Some(id) = string(&token) {
                        let line = token.span().start().line;
                        let how = How::Declared;
                        self.source.uses.push(Use { line, id, how });
                    }
                }
                return Quiet::All;
            }
            if name == "concat" {
                // One text in pieces: it is read, and judged, as a whole.
                let span = group.span();
                if !self.silent.hold(span.start()) {
                    self.words(joined(group.stream()), span, nested);
                }
                return Quiet::All;
            }
            return if QUIET_MACROS.contains(&name) {
                Quiet::All
            } else {
                nested
            };
        }
        let called = match before(1) {
            Some(TokenTree::Ident(name)) if group.delimiter() == Delimiter::Parenthesis => {
                name.to_string()
            }
            _ => return nested,
        };
        if quiet == Quiet::All {
            // The words are not shown, but the message is still used.
            self.call(&called, tokens, at, line);
            return quiet;
        }
        if is_mark(before(2), '.') {
            return match called.as_str() {
                "join" => Quiet::Joined,
                name if QUIET_METHODS.contains(&name) => Quiet::Arguments,
                _ => Quiet::No,
            };
        }
        self.call(&called, tokens, at, line);
        let owner = owner(tokens, at);
        let is_quiet = QUIET_CALLS
            .iter()
            .any(|(of, name)| called == *name && owner.as_deref() == Some(of));
        if is_quiet {
            Quiet::Arguments
        } else {
            Quiet::No
        }
    }

    /// Notes a call of one of our functions, or a `Label::Id`.
    fn call(&mut self, called: &str, tokens: &[TokenTree], at: usize, line: usize) {
        let TokenTree::Group(group) = &tokens[at] else {
            return;
        };
        let ours = |name: &str| ["text", "both", "matches"].contains(&name);
        let asks = match owner(tokens, at) {
            Some(owner) if owner == "Label" => called == "Id",
            Some(owner) => {
                let known = self.names.get(&owner).is_some_and(|name| name == "self");
                (known || owner == "cutlass_i18n") && ours(called)
            }
            None => {
                let defined = at
                    .checked_sub(2)
                    .and_then(|at| tokens.get(at))
                    .is_some_and(|token| is_word(token, "fn") || is_mark(Some(token), '.'));
                !defined && self.names.get(called).is_some_and(|name| ours(name))
            }
        };
        if asks {
            self.asked(line, group.stream(), false);
        }
    }

    /// Notes the message that a call's arguments start with.
    fn asked(&mut self, line: usize, arguments: TokenStream, variables: bool) {
        let arguments: Vec<TokenTree> = arguments.into_iter().collect();
        let Some(id) = arguments.first().and_then(string) else {
            return;
        };
        let how = if variables {
            // `name =` right after a comma.
            let given = arguments.windows(3).filter_map(|three| match three {
                [comma, TokenTree::Ident(name), equals]
                    if is_mark(Some(comma), ',') && is_mark(Some(equals), '=') =>
                {
                    Some(name.to_string())
                }
                _ => None,
            });
            How::Macro(given.collect())
        } else {
            How::Plain
        };
        self.source.uses.push(Use { line, id, how });
    }

    /// Notes `text`, written at `span`, if a user reads it.
    fn words(&mut self, text: String, span: Span, quiet: Quiet) {
        let shown = match quiet {
            Quiet::No => true,
            // `" and "` goes between words; a folder has no space at its ends.
            Quiet::Joined => text.trim() != text,
            Quiet::Arguments | Quiet::All => false,
        };
        if !shown || !reads_as_words(&text) {
            return;
        }
        let line = span.start().line;
        if !self.remarks.exempt(line) && !self.remarks.exempt(span.end().line) {
            self.source.literals.push(Literal { line, text });
        }
    }
}

/// The text a `concat!` of `pieces` makes, less what only the compiler knows,
/// such as an `env!`.
fn joined(pieces: TokenStream) -> String {
    let tokens: Vec<TokenTree> = pieces.into_iter().collect();
    let mut text = String::new();
    for (at, token) in tokens.iter().enumerate() {
        match token {
            TokenTree::Literal(literal) => match syn::Lit::new(literal.clone()) {
                syn::Lit::Str(piece) => text.push_str(&piece.value()),
                syn::Lit::Char(piece) => text.push(piece.value()),
                _ => text.push_str(&literal.to_string()),
            },
            TokenTree::Group(group)
                if at >= 2
                    && is_mark(tokens.get(at - 1), '!')
                    && is_word(&tokens[at - 2], "concat") =>
            {
                text.push_str(&joined(group.stream()));
            }
            _ => {}
        }
    }
    text
}

fn is_mark(token: Option<&TokenTree>, mark: char) -> bool {
    matches!(token, Some(TokenTree::Punct(punct)) if punct.as_char() == mark)
}

fn is_word(token: &TokenTree, word: &str) -> bool {
    matches!(token, TokenTree::Ident(ident) if ident == word)
}

fn string(token: &TokenTree) -> Option<String> {
    let TokenTree::Literal(literal) = token else {
        return None;
    };
    match syn::Lit::new(literal.clone()) {
        syn::Lit::Str(text) => Some(text.value()),
        _ => None,
    }
}

/// Whether the group at `at` is the `[...]` of a `#[...]` or `#![...]`. A doc
/// comment is one too.
fn is_attribute(tokens: &[TokenTree], at: usize) -> bool {
    let before = |back: usize| at.checked_sub(back).and_then(|at| tokens.get(at));
    let bracket = matches!(&tokens[at], TokenTree::Group(group)
        if group.delimiter() == Delimiter::Bracket);
    bracket && (is_mark(before(1), '#') || (is_mark(before(1), '!') && is_mark(before(2), '#')))
}

/// The `Path` of a `Path::new(...)` whose arguments are at `at`.
fn owner(tokens: &[TokenTree], at: usize) -> Option<String> {
    let before = |back: usize| at.checked_sub(back).and_then(|at| tokens.get(at));
    match before(4) {
        Some(TokenTree::Ident(owner)) if is_mark(before(2), ':') && is_mark(before(3), ':') => {
            Some(owner.to_string())
        }
        _ => None,
    }
}

/// Whether the literal at `at` is compared with something: `==`, `!=`, or the
/// pattern of an arm inside a macro.
fn compared(tokens: &[TokenTree], at: usize) -> bool {
    let after = |forth: usize| tokens.get(at + forth);
    let before = |back: usize| at.checked_sub(back).and_then(|at| tokens.get(at));
    let equals = |first: Option<&TokenTree>, second: Option<&TokenTree>| {
        is_mark(second, '=') && (is_mark(first, '=') || is_mark(first, '!'))
    };
    equals(before(2), before(1))
        || equals(after(1), after(2))
        || (is_mark(after(1), '=') && is_mark(after(2), '>'))
}

/// Whether a literal looks like something to read: three letters in a row,
/// with a capital first or a space somewhere, and not the name of a file, an
/// address or an identifier.
fn reads_as_words(text: &str) -> bool {
    let text = without_holes(text);
    let mut run = 0;
    let long = text.chars().any(|letter| {
        run = if letter.is_alphabetic() { run + 1 } else { 0 };
        run >= 3
    });
    let spaced = text.contains(char::is_whitespace);
    let capital = text
        .chars()
        .find(|letter| letter.is_alphabetic())
        .is_some_and(char::is_uppercase);
    long && (spaced || capital) && (spaced || !is_name(&text))
}

/// A format string without its `{...}`.
fn without_holes(text: &str) -> String {
    let mut left = String::new();
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        left.push_str(&rest[..open]);
        rest = &rest[open + 1..];
        if let Some(after) = rest.strip_prefix('{') {
            left.push('{');
            rest = after;
            continue;
        }
        let Some(close) = rest.find('}') else {
            break;
        };
        // Only a name and how to show it: `{}`, `{name}`, `{0:.1}`.
        if rest[..close].contains(char::is_whitespace) {
            left.push('{');
        } else {
            rest = &rest[close + 1..];
        }
    }
    left.push_str(rest);
    left
}

/// Whether text with no space in it is a path, a file, an address or an
/// identifier.
fn is_name(text: &str) -> bool {
    let file = text.rsplit_once('.').is_some_and(|(_, extension)| {
        !extension.is_empty() && extension.chars().all(char::is_alphanumeric)
    });
    file || text.contains(['_', '\\'])
        || text.contains("::")
        || text.starts_with(['/', '~', '.', '#'])
        || text.ends_with('/')
        || text.matches('/').count() > 1
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use std::path::{Path, PathBuf};

    use super::{How, Source, TestModule, place, reads_as_words};

    fn read(text: &str) -> Source {
        Source::read("x.rs", text).unwrap().0
    }

    fn words(text: &str) -> Vec<(usize, String)> {
        let all = read(text).literals.into_iter();
        all.map(|one| (one.line, one.text)).collect()
    }

    fn none(text: &str) {
        assert_eq!(words(text), [], "{text}");
    }

    #[test]
    fn words_are_told_from_keys_paths_and_names() {
        for shown in [
            "Save",
            "Save as…",
            "no project is open",
            "Undo {0}",
            "{count} clips",
            " and ",
            "Play/Pause",
            "…Loading",
            "Ünal",
            "a\nlong line",
            "{{Braces}}",
            "{ not a hole",
        ] {
            assert!(reads_as_words(shown), "{shown}");
        }
        for not in [
            "",
            "ok",
            "px",
            " px",
            "{} {}",
            "{name} {count:.1}",
            "clip",
            "menu-save",
            "scissor-01",
            "MP4",
            "/Library/Fonts",
            "~/Movies",
            "Cutlass.app",
            "Contents/Resources/x",
            "Resources/{}",
            "XF86_Key",
            "https://Cutlass.sh/a",
            "#Ff00aa",
            "1 2 3",
            "—",
        ] {
            assert!(!reads_as_words(not), "{not}");
        }
    }

    #[test]
    fn words_on_screen_are_found_wherever_they_are() {
        let text = r##"
const LABEL: &str = "In a constant";
fn draw(ui: &mut Ui) {
    ui.label("Plain");
    ui.label(format!("{count} in a format"));
    let rows = vec![("Row one", 1), ("Row two", 2)];
    menu!(ui, "In a macro of ours", |ui| ui.label("Deep"));
    names.join(" and also ");
    list.iter().find(|one| { ui.label("In a closure"); true });
    ui.label(r#"Raw "words""#);
    match kind { Kind::A => "Answer", _ => "Other answer" };
    if ui.button("Cancel").clicked() {}
}
macro_rules! rows { ($x:ident) => { [Item { label: "In a rule" }] }; }
impl Display for Unmade { fn fmt(&self) { f.write_str("not an error") } }
"##;
        let found: Vec<String> = words(text).into_iter().map(|(_, words)| words).collect();
        assert_eq!(
            found,
            [
                "In a constant",
                "Plain",
                "{count} in a format",
                "Row one",
                "Row two",
                "In a macro of ours",
                "Deep",
                " and also ",
                "In a closure",
                "Raw \"words\"",
                "Answer",
                "Other answer",
                "Cancel",
                "In a rule",
                "not an error",
            ]
        );
        assert_eq!(words(text)[1].0, 4);
    }

    /// A text in pieces is one text, however little of it is in each.
    #[test]
    fn words_put_together_by_the_compiler_are_found() {
        for (code, shown) in [
            (
                r#"ui.label(concat!("Mu ", "eleven here"));"#,
                "Mu eleven here",
            ),
            (r#"ui.label(concat!("no ", "clips"));"#, "no clips"),
            (
                r#"let x = concat!("Add ", 2, ' ', concat!("more", " clips"));"#,
                "Add 2 more clips",
            ),
            (
                r#"ui.label(concat!("Version ", env!("CARGO_PKG_VERSION")));"#,
                "Version ",
            ),
            (
                r#"format!(concat!("{} of ", "{} clips"), 1, 2);"#,
                "{} of {} clips",
            ),
        ] {
            let found: Vec<String> = words(&format!("fn f() {{ {code} }}"))
                .into_iter()
                .map(|(_, words)| words)
                .collect();
            assert_eq!(found, [shown], "{code}");
        }
        // As quiet as what it is given to, and with a reason like any other.
        none(r#"fn f() { include_bytes!(concat!(env!("OUT_DIR"), "/Some words.bin")); }"#);
        none(r#"fn f() { info!(concat!("Now ", "open")); x.expect(concat!("It is ", "there")); }"#);
        none(r#"fn f() { Path::new(concat!("Application ", "Support")); concat!("a", "/b"); }"#);
        none(
            "fn f() {\n// i18n: not shown: the thread's name.\nx(concat!(\"Cover \", \"strip\"));\n}",
        );
        none(
            r#"impl Display for IconError { fn fmt(&self) { f.write_str(concat!("No such ", "icon")) } }"#,
        );
    }

    #[test]
    fn what_no_user_reads_is_left_out() {
        none(
            "fn f() { cutlass_logger::warn!(\"Could not open {path}\"); info!(\"{}\", format!(\"Now open\")); }",
        );
        none("fn f() { assert!(ok, \"Not so good\"); debug_assert_eq!(a, b, \"Not the same\"); }");
        none(
            "fn f() { x.expect(\"It is there\"); panic!(\"No way out\"); eprintln!(\"To the shell\"); }",
        );
        none("#[doc = \"Some words here\"] #[deprecated(note = \"Do not use\")] fn f() {}");
        none("//! Words of a file.\n/// Words of an item.\nfn f() { /* Words in between */ }");
        none(
            "fn f() { Path::new(\"Application Support\").join(\"My Films\"); PathBuf::from(\"Some Folder\"); }",
        );
        none("fn f() { Command::new(\"Some Program\"); std::env::var(\"Some Name\"); }");
        none(
            "fn f() { egui::Id::new(\"Side panel\"); Id::unique((\"Side panel\", 1)); id.with(\"Side panel\"); }",
        );
        none("fn f() { x == \"Some Name\" && \"Some Name\" != x && x.starts_with(\"Some \"); }");
        none(
            "fn f() { match x { \"Some Name\" | \"Other Name\" => 1, Some(\"A Name\") => 2, _ => 3 }; }",
        );
        none("fn f() { matches!(x, Some(\"Some Name\")); go!(x { \"Some Name\" => 1 }); }");
        none("impl fmt::Display for IconError { fn fmt(&self) { f.write_str(\"no such icon\") } }");
        none("fn f() { b\"Some bytes here\"; c\"Some more\"; 'S'; 12; }");
    }

    #[test]
    fn test_code_is_left_out() {
        none("#[cfg(test)] mod tests { fn f() { ui.label(\"Some words\"); } }");
        none("#[test] fn f() { ui.label(\"Some words\"); }");
        none("#[cfg(all(test, unix))] const A: &str = \"Some words\";");
        none("#[cfg(any(test))] fn f() { ui.label(\"Some words\"); }");
        none("impl A { #[cfg(test)] fn f() { ui.label(\"Some words\"); } }");
        none("fn f() { #[cfg(test)] let a = \"Some words\"; #[cfg(test)] { b(\"More words\") } }");
        none("#![cfg(test)]\nfn f() { ui.label(\"Some words\"); }");
        // Built for the app too.
        for text in [
            "#[cfg(not(test))] const A: &str = \"Some words\";",
            "#[cfg(any(test, unix))] const A: &str = \"Some words\";",
            "#[cfg(feature = \"test\")] const A: &str = \"Some words\";",
            "#[cfg(test)] mod tests {} const A: &str = \"Some words\";",
            "#[cfg(test)] mod tests; const A: &str = \"Some words\";",
        ] {
            assert_eq!(words(text).len(), 1, "{text}");
        }
    }

    #[test]
    fn a_test_module_in_a_file_of_its_own_is_found() {
        let text = "#[cfg(test)] mod tests;\nmod inner { #[cfg(test)] mod more; }\n\
                    #[cfg(test)] #[path = \"far/away.rs\"] mod far;\nmod real;";
        let (_, modules) = Source::read("x.rs", text).unwrap();
        let named = |names: &[&str]| {
            TestModule::Named(names.iter().map(|name| (*name).to_owned()).collect())
        };
        assert_eq!(
            modules,
            [
                named(&["tests"]),
                named(&["inner", "more"]),
                TestModule::At("far/away.rs".to_owned())
            ]
        );
        let at = |file: &str| place(Path::new(file), &modules[0]);
        assert_eq!(
            at("src/shell/follow.rs"),
            PathBuf::from("src/shell/follow/tests")
        );
        assert_eq!(at("src/lib.rs"), PathBuf::from("src/tests"));
        assert_eq!(at("src/ui/mod.rs"), PathBuf::from("src/ui/tests"));
        assert_eq!(
            place(Path::new("src/view.rs"), &modules[2]),
            PathBuf::from("src/far/away")
        );
    }

    #[test]
    fn a_line_is_exempt_with_a_reason() {
        none(
            "fn f() {\n    // i18n: not shown: the font's own name.\n    font(\"Ubuntu Light\");\n}",
        );
        none("fn f() {\n    font(\"Ubuntu Light\"); // i18n: not shown, a font's name\n}");
        none(
            "fn f() {\n    // i18n: not shown: a font's name,\n    // as its maker writes it.\n    font(\"Ubuntu Light\");\n}",
        );
        none(
            "fn f() {\n    font(\n        \"Ubuntu \\\n         Light\", // i18n: not shown: a font\n    );\n}",
        );
        for text in [
            // It is for one line.
            "fn f() {\n    // i18n: not shown: a font.\n    font(\"Ubuntu Light\");\n    ui.label(\"Some words\");\n}",
            "fn f() {\n    x(); // i18n: not shown: a font.\n    ui.label(\"Some words\");\n}",
            "fn f() {\n    // i18n: not shown: a font.\n\n    ui.label(\"Some words\");\n}",
        ] {
            assert_eq!(words(text).len(), 1, "{text}");
        }
        let bare = read("fn f() {\n    // i18n: not shown\n    ui.label(\"Some words\");\n}");
        assert_eq!(bare.unexplained, [2]);
        assert_eq!(bare.literals.len(), 1);
    }

    #[test]
    fn messages_are_found_however_they_are_asked_for() {
        let text = r#"
use cutlass_i18n::{t, both as pair, keys, text};
const ITEM: Item = Item { label: Label::Id("menu-const") };
macro_rules! rows { () => { [Label::Id("menu-rule")] }; }
fn f() {
    t!("menu-save");
    let words = format!("{} {}", t!("menu-clips", count = n, name = t!("menu-inner")), 1);
    cutlass_i18n::t!("menu-path.tooltip");
    text("menu-text");
    pair("menu-both");
    cutlass_i18n::matches("menu-matches", query);
    keys!("action-", "menu-one");
    warn!("{}", text("menu-in-log"));
    text(&made);
    ui.text("not-ours");
    other::text("not-ours");
    super::Label::Text("not-ours");
}
#[cfg(test)] fn g() { t!("not-ours"); }
"#;
        let uses = read(text).uses;
        let ids: Vec<&str> = uses.iter().map(|one| one.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "menu-const",
                "menu-rule",
                "menu-save",
                "menu-clips",
                "menu-inner",
                "menu-path.tooltip",
                "menu-text",
                "menu-both",
                "menu-matches",
                "action-",
                "menu-one",
                "menu-in-log",
            ]
        );
        let How::Macro(given) = &uses[3].how else {
            panic!("{:?}", uses[3]);
        };
        assert_eq!(given.iter().collect::<Vec<_>>(), ["count", "name"]);
        assert_eq!(uses[2].line, 6);
        assert_eq!(uses[6].how, How::Plain);
        assert_eq!(uses[9].how, How::Declared);
        let renamed = "use cutlass_i18n as words; fn f() { words::text(\"menu-save\"); }";
        assert_eq!(read(renamed).uses.len(), 1);
        // Someone else's `text`.
        assert!(read("fn f() { text(\"menu-save\"); }").uses.is_empty());
    }

    #[test]
    fn a_file_that_is_not_rust_says_so() {
        let error = Source::read("a/b.rs", "fn f() {}\nfn (").unwrap_err();
        assert!(error.starts_with("a/b.rs:2: cannot be read"), "{error}");
        let error = Source::read("a/b.rs", "fn f() {}\nlet = 3;").unwrap_err();
        assert!(error.starts_with("a/b.rs:2: cannot be read"), "{error}");
        assert!(read("").literals.is_empty());
    }
}
