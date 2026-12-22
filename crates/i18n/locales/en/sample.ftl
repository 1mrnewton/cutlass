# Only the tests of cutlass-i18n use this area. The app never shows it.

# A line with no variable, and a second line that belongs to it.
sample-plain = Nothing to see here
    .tooltip = A longer line about it
# Counts clips. $count is a whole number.
sample-clips =
    { $count ->
        [one] { $count } clip
       *[other] { $count } clips
    }
# $name is a file's name.
sample-saved = Saved { $name }
