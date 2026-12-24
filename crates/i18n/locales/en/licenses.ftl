# The window that names the work of other people in the app, and its licences.

# $license is a name such as MIT. A crate is a package of Rust code; $count is always
# several hundred, and their list follows.
licenses-app =
    { $count ->
        [one] Cutlass is licensed { $license }. It is built with { $count } crate.
       *[other] Cutlass is licensed { $license }. It is built with these { $count } crates.
    }
# $name is a set of stickers, $author who made it, $license the name of a licence such as
# CC BY 4.0.
licenses-by = { $name } by { $author }, licensed { $license }.
# $name is a font, a word list or a model, $author who made it, $license the name of a
# licence such as SIL Open Font License 1.1.
licenses-under = { $name } by { $author }, licensed under the { $license }.
# A row that opens to show a licence's text. $name is a font or a set of stickers.
licenses-of = { $name } license
# A row that opens: lists of words that tell the app where a line may break in these
# languages.
licenses-words = Word lists for Thai, Lao, Khmer and Burmese
# A row that opens. The model that finds the people in a picture, for the effects of
# library-body-effects.
licenses-person = Person finder for body effects
# A row that opens. The model that follows a box drawn round something as it moves through
# the video.
licenses-tracking = Box finder for tracking
# A row that opens. The three are names of tools: write them as the glossary does.
licenses-voice = Voice model for Reduce noise, Enhance voice and Isolate voice
# A heading, over the fonts that are part of the app.
licenses-fonts = Fonts
# A family is a font with its bold and slanted forms; these are for titles in a video.
# $count is several dozen.
licenses-families =
    { $count ->
        [one] { $count } title family by other makers ships with the app, under an open license.
       *[other] { $count } title families by other makers ship with the app, each under an open license.
    }
# A link that lists those fonts.
licenses-families-show = Show the title families
# A link that puts that list away.
licenses-families-hide = Hide the title families
