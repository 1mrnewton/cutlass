# The export dialog, which writes the project as a movie, a sound, a GIF or captions. The
# names of its rows have 90 points; the choices of a row stand side by side, so keep them
# short.

# A question over the dialog's buttons: a file of this name is there already. $file is
# that file.
export-replace = Replace { $file }?
# The same for several files. $files are all but the last, with commas between them.
export-replace-many = Replace { $files } and { $last }?

## What part is exported

# The name of a row: what part of the timeline is exported.
export-range = Range
# A choice in that row.
export-range-all = Whole timeline
# A choice in that row: from the in mark to the out mark. Use the words of menu-range-in
# and menu-range-out.
export-range-marked = In to out
# A choice in that row.
export-range-picked = Selected clips
# A choice in that row: the one file picked in the library.
export-range-file = Library file
# A choice in that row: the files picked in the library.
export-range-files = Library files

## The picture

# A box to tick: writes a movie. The rows under it are about its picture.
export-video = Video
# The name of a row: the kind of file, such as MP4.
export-format = Format
# The name of a row: the way the picture or the sound is packed, such as H.264.
export-codec = Codec
# Tooltip on a video codec while checking the platform encoder.
export-checking-codec = Checking encoder availability…
# The name of a row: the kinds of ProRes, such as 422 HQ.
export-profile = Profile
# The name of a row. The four choices below follow.
export-quality = Quality
# A choice in that row: a smaller file.
export-quality-lower = Lower
# A choice in that row.
export-quality-recommended = Recommended
# A choice in that row: a larger file.
export-quality-higher = Higher
# A choice in that row: a number is typed.
export-quality-custom = Custom
# The unit after that number: megabits a second.
export-mbps = Mbps
# The name of a row: whether the bitrate changes with the picture (VBR) or stays the same
# (CBR), which follow.
export-rate = Rate
# The first choice of the frame rate, before 24, 25 and 30: the project's own.
export-rate-project = Project
# The name of a row: how many points the shorter side of the picture has, such as 1080.
export-short-side = Short side

## The sound

# A box to tick: writes the sound. The rows under it are about the sound.
export-audio = Audio
# The name of a row: how many values of the sound a second.
export-sample-rate = Sample rate
# A choice in that row. $rate is 44.1 or 48. kHz is kilohertz.
export-khz = { $rate } kHz
# The name of a row: Stereo and Mono follow.
export-channels = Channels
# A choice in that row.
export-stereo = Stereo
# A choice in that row.
export-mono = Mono
# The name of a row: how much data a second of the sound takes.
export-bitrate = Bitrate
# A choice in that row. $rate is a whole number. kbps is kilobits a second.
export-kbps = { $rate } kbps
# The name of a row: what keeps the loudest moments under a level. Use the term sound
# editors use.
export-limiter = Limiter
# A choice in that row.
export-limiter-none = No limiter
# The name of a row: how loud the whole export is made.
export-loudness = Loudness
# A choice in that row: the loudness stays as the project has it.
export-loudness-none = As mixed

## The other files

# The name of a row: how many points the shorter side of a GIF has.
export-size = Size
# The name of a row, and its second choice: a GIF starts again at its end, for ever.
export-loop = Loop
# The first choice in that row: a GIF plays one time.
export-once = Once
# A box to tick: writes the captions to a file of their own.
export-captions = Caption file
# The name of a row: the kind of that file, such as SRT.
export-file = File
