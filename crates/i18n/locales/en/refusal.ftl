# Why something could not be done. A notice at the window's foot, or the reason under a
# job that failed. English starts these in lower case and ends them with no full stop,
# since some follow a colon: "Could not save: the disk is full". Write each as a short
# plain sentence that reads well alone and after a colon.

## Nothing to act on

# A project has to be open first.
refusal-no-project = no project is open
# The command works on the picked clip, and none is picked.
refusal-nothing-selected = nothing is selected
# Exporting only the picked clips, with none picked.
refusal-no-clip-selected = no clip is selected
# The clip was deleted meanwhile.
refusal-clip-gone = the clip is not on the timeline
# A segment is a clip; a lane is a track. The clip is on none.
refusal-segment-gone = the segment is not on a lane
# $name is a command or a shortcut that does nothing at this moment, such as Cmd+B.
refusal-not-now = { $name } is not available
# Split was asked for where there is no clip to cut in two.
refusal-split-now = split is not available
# Deleting the part of a clip before or after the playhead, with no clip there.
refusal-delete-now = delete is not available
# Marking a beat of the music, with no clip in the project.
refusal-beat-now = beat is not available
# Adding a marker, with no clip in the project.
refusal-marker-now = marker is not available
# This computer cannot write a file of the kind asked for.
refusal-export-now = export is not available
# Nothing was copied before.
refusal-nothing-to-paste = nothing to paste
# There is no edit to take back.
refusal-undo-empty = the undo stack is empty
# There is no edit to make again.
refusal-redo-empty = the redo stack is empty
# Zoom to fit, with nothing on the timeline.
refusal-nothing-to-fit = the timeline has no duration to fit

## Tracks and clips

# Nothing on a locked track can be edited.
refusal-track-locked = the track is locked
# The magnet cannot be turned on or off while the main track is locked.
refusal-main-locked = the main track is locked
# Two clips cannot be at the same time on one track.
refusal-overlap = the clips overlap
# The cut would fall inside a transition.
refusal-transition-split = a transition cannot be split
# Close gap, where there is no empty space.
refusal-no-gap = there is no gap there
# The clip already goes with another one.
refusal-already-linked = the clip is already linked
# A compound clip inside a compound clip, and so on.
refusal-compound-depth = compound clips nest at most 16 deep
# A template placed in a project cannot be opened or taken apart.
refusal-template-closed = a template stays one clip
# A mark says which clips of a template get other media.
refusal-template-mark = that template mark does not fit this clip
# Only such a clip can be taken apart.
refusal-not-compound = that is not a compound clip played at its own speed
# The compound clip was made with another version of the app. The draft is the edit inside
# it.
refusal-inside-format = the draft inside names a format this version does not read
# Frameless: without the canvas's own edges cutting the picture.
refusal-frameless-compound = only a compound clip can be drawn frameless
# Apply to all gives a clip's look to the others on its track, and there are none. A row
# is a track.
refusal-same-row = no other clip is on this row

## Dragging on the timeline

# Something went wrong while a clip or card was dragged.
refusal-drag-unread = the drag could not be read
# The clip or card was let go outside the tracks.
refusal-drag-missed = the drag missed the lanes
# The ruler is the row of times above the tracks.
refusal-ruler-missed = the ruler click missed the timeline
# Something else was dropped on the window.
refusal-drop-files = only files and project folders can be dropped
# Files were dropped on the window with no project open.
refusal-drop-project = open a project to import into first
# Another kind of clip was dragged on the preview.
refusal-stage-kind = only a picture or title moves on the preview
# A drag on the preview went on after it had ended.
refusal-stage-closed = no preview gesture is open

## Media and files

# The file was taken out of the project's library meanwhile.
refusal-media-gone = the media is not in the library
# The video or sound is zero seconds long.
refusal-media-no-duration = the media has no duration
# Showing a library card's file, for a card that has none.
refusal-item-no-file = this item has no file
# Finding a clip's file again, for a clip that has none.
refusal-clip-no-file = the clip has no file
# $path is where the project says a file is.
refusal-not-in-project = { $path } is not in the project
# What was picked cannot be read as a file.
refusal-file-no-name = the file has no name
# The file could not be copied into the project.
refusal-copy-no-name = the copy has no name
# The still picture could not be saved in the project.
refusal-still-no-name = the still has no name
# Resources is the project's folder of files; no free name was left in it.
refusal-resources-full = the project resources are full
# The user stopped it.
refusal-import-stopped = the import was stopped
# $name is a file. Such as a sound picked for a video clip.
refusal-other-kind = { $name } is not the kind of file the clip plays
# $name is a file picked in place of a clip's missing one.
refusal-too-short = { $name } is shorter than the part the clip plays
# $path is a folder on this computer.
refusal-folder-missing = the folder { $path } is missing
# The system's file manager did not open. $error is why.
refusal-folder-unshown = the folder could not be shown: { $error }
# Saving the project ended with a fault in the app.
refusal-damaged-save = the save stopped unexpectedly
# $holder names the other program and computer.
refusal-project-held = this project is open in another Cutlass: it is held by { $holder }

## The picture

# The command needs a video or photo.
refusal-no-picture = the clip has no picture
# The file could not be decoded.
refusal-picture-unread = the clip's picture could not be read
# One frame of the video could not be decoded.
refusal-frame-unread = the clip's frame could not be read
# Moving and sizing work on pictures only, not on sound.
refusal-placement-picture = a placement belongs on a picture
# Blend modes work on pictures only.
refusal-blend-picture = a blend belongs on a picture
# Opacity works on pictures only.
refusal-opacity-picture = an opacity belongs on a picture
# Move blur, the smear of a picture that is moved, works on pictures only.
refusal-move-blur-picture = a move blur belongs on a picture
# A matte works on pictures only.
refusal-matte-picture = a matte belongs on a picture
# Chroma key works on pictures only.
refusal-chroma-picture = a chroma key belongs on a picture
# Flipping left for right works on pictures only.
refusal-mirror-picture = a mirror belongs on a picture
# Flipping top for bottom works on pictures only.
refusal-flip-picture = a flip belongs on a picture
# Rotating works on pictures only.
refusal-rotate-picture = a rotate belongs on a picture
# Cropping works on pictures only.
refusal-crop-picture = a crop belongs on a picture
# The fill around a picture works on pictures only.
refusal-letterbox-picture = a letterbox belongs on a picture
# Corrections of light and colour work on pictures only.
refusal-adjust-picture = adjustments belong on a picture
# Playing backwards works on these only.
refusal-reverse-kind = reverse belongs on a picture or a sound
# Another kind of clip is picked.
refusal-animation-kind = only a picture or title takes animations
# Aligning a clip whose size is not known.
refusal-no-size = the clip has no size to align
# The size typed was zero.
refusal-scale-zero = a scale is more than nothing
# Chroma key is a switch beside this setting.
refusal-chroma-off = turn Chroma key on first
# $name is one of the ready-made backgrounds.
refusal-background-name = there is no background named { $name }
# $reason is why, in a few words.
refusal-lut-unread = the LUT could not be read: { $reason }
# The reason in refusal-lut-unread: the LUT's file is too large.
refusal-lut-large = it is larger than 16 MB
# Auto adjust corrects light and colour by itself; it needs a picture.
refusal-auto-adjust = auto adjust looks at a picture
# Colour correction works out a picture's faults; it needs a picture.
refusal-correction-picture = color correction looks at a picture
# Colour match brings one clip's look to another's; it needs a picture.
refusal-match-picture = colour match looks at a picture
# The clip was matched with itself.
refusal-match-same = pick another clip to match
# Saving a preset of a clip whose colours were not changed.
refusal-no-grade = the clip has no colour work to keep
# The preset was deleted meanwhile.
refusal-no-preset = no such preset
# $error is why.
refusal-presets-unread = the presets were not saved: the file they are kept in could not be read: { $error }
# $error is why.
refusal-presets-unsaved = the presets were not saved: { $error }

## Freeze frames and scenes

# Holding a frame works on video only.
refusal-freeze-video = a freeze belongs on video
# The video shows nothing at the playhead.
refusal-freeze-none = the clip has no frame to hold
# The frame at the playhead is held, so it has to be on the clip.
refusal-freeze-outside = move the playhead onto the clip
# The clip is one held frame already.
refusal-freeze-held = the clip is already a still
# Cutting at each change of scene works on video only.
refusal-scenes-video = a scene split belongs on video
# The clip is one held frame, so there is nothing to cut.
refusal-scenes-still = a held frame has one scene
# The video was looked through and stays one clip.
refusal-scenes-none = no scene change was found
# The clip was edited while the search ran, so nothing was cut.
refusal-scenes-changed = the clip changed while its scenes were found
# The user stopped the search for scenes.
refusal-search-cancelled = the search was cancelled

## Sound

# The command needs sound.
refusal-no-sound = the clip has no sound
# The file could not be decoded.
refusal-sound-unread = the clip's sound could not be read
# Extract audio puts a video's sound on a track of its own.
refusal-extract-video = an extract belongs on video
# Recover audio, on a video whose sound was never taken out.
refusal-sound-joined = the clip still has its sound
# Extract audio was used on this video before.
refusal-sound-apart = the sound is already on its own clip
# Beats are marked on sound clips only.
refusal-beat-audio = a beat belongs on audio
# The place clicked for a beat is not on the sound clip.
refusal-beat-missed = the beat missed the clip
# Two beats cannot be at one moment.
refusal-beat-there = a beat is already there
# The moment for the marker is not on the picked clip.
refusal-marker-missed = the marker missed the clip
# Two markers cannot be at one moment.
refusal-marker-there = a marker is already there
# Another kind of clip is picked.
refusal-fade-kind = a fade belongs on a picture or a sound
# The length typed was below zero.
refusal-fade-negative = a fade cannot be negative
# The length typed is larger than the app can keep.
refusal-fade-long = a fade is too long

## Titles, captions and stickers

# The command works on titles and captions only.
refusal-text-kind = a text style belongs on text
# The title has no words.
refusal-text-empty = type something to add text
# A face is a font. There is none on this computer.
refusal-no-face = no face is installed
# A shelf is a page of the library. The card dragged from it is not known.
refusal-title-gone = the title is not on the text shelf
# A shelf is a page of the library. The card dragged from it is not known.
refusal-sticker-gone = the sticker is not on the sticker shelf
# A shelf is a page of the library. The card dragged from it is not known.
refusal-shape-gone = the shape is not on the shape shelf
# The folder that keeps the user's own stickers is missing.
refusal-no-stickers-folder = there is no stickers folder
# Only stickers the user added can be deleted.
refusal-sticker-not-own = the card is not your sticker
# $name is a picture file the user wanted as a sticker. $why is the reason.
refusal-sticker-failed = { $name } was not added: { $why }
# $reason is why, in a few words.
refusal-captions-unread = the captions could not be read: { $reason }
# $name is a file. SRT and LRC are file formats for captions.
refusal-captions-format = { $name } is not an SRT or LRC file
# The reason in refusal-captions-unread: the file of captions is too large.
refusal-captions-large = it is larger than 8 MB
# The clip was edited while its speech was being written down, so no captions were made.
refusal-heard-changed = the clip changed while it was heard
# The model that writes down what is said did not start.
refusal-speech-model = the speech model could not be loaded

## Export

# The size asked for the video's shorter side is not on the list.
refusal-short-side = the short side is not one of the steps
# In the export dialog, all three are off.
refusal-export-kinds = turn on the video, the audio or the GIF
# What was typed for the bitrate is not a number.
refusal-bitrate = the bitrate is not a number of bits a second
# The name typed has another ending. These are file formats.
refusal-movie-format = a movie is written as MP4, MOV, MKV, WebM, AVI or TS
# A folder has the name typed for the file.
refusal-export-folder = the export path is a folder
# No name was typed for the file.
refusal-export-no-name = the export has no file name
# The place typed for the file cannot be used.
refusal-path-no-folder = the export path has no folder
# The place typed for the file has no file's name in it.
refusal-path-no-name = the export path has no name
# The export ended with no file.
refusal-export-unfinished = export did not finish a file
# Saving one frame while work on a clip still runs. $waiting is a sentence that says what
# is not ready yet, and "it is" speaks of that being ready.
refusal-export-waits = { $waiting }; export the frame again once it is
# Exporting from the library, with no video or sound picked.
refusal-no-export-file = there is no file to export there
# Exporting the marked range, with no start or end marked.
refusal-mark-first = mark an in or an out first
# The timeline or the range is empty.
refusal-nothing-to-export = there is nothing to export
# The frame at the playhead could not be worked out.
refusal-playhead-frame = the playhead is not a frame
# A picture too large for the format. $rate is a frame rate, such as 60 fps. $what is the
# limit that was passed.
refusal-mpeg2-size = MPEG-2 cannot carry { $width }×{ $height } at { $rate }: { $what }
# $error is why.
refusal-mpeg2 = MPEG-2 cannot carry this export: { $error }
# Another file took the name meanwhile. It was not replaced.
refusal-file-appeared = a file appeared at { $path } while the export was written, and was left as it is
# $names are files that are there already, with commas between them.
refusal-overwrite = replace { $names } before writing
# The encoder is what packs the video. $error is what it said.
refusal-encoder = the encoder declined: { $error }
# Saving one frame, with no name typed.
refusal-still-no-file = the still has no file name
# Saving one frame, and a folder has the name typed.
refusal-still-folder = the still path is a folder
# Saving the app's log, and a folder has the name typed.
refusal-log-folder = the log path is a folder
# The app's log could not be written to a file. $error is why.
refusal-log-unsaved = the log was not saved: { $error }

## Work that runs in the background

# One such work runs at a time. $job is its name, such as Export or Split scenes.
refusal-still-running = { $job } is still running
# $job is the name of the work, such as Export.
refusal-job-not-started = { $job } could not start
# $job is the name of the work, such as Split scenes. What it made was dropped.
refusal-job-late = { $job } finished after its project closed
# $job is the name of the work, such as Export. It ended with a fault in the app.
refusal-job-lost = { $job } stopped unexpectedly
# The assistant's notes cannot be saved from here.
refusal-no-notes = this window keeps no notes
# The assistant's notes. $error is why.
refusal-notes-unsaved = the notes were not saved: { $error }

## A value the app does not take

# What was typed is not a number.
refusal-angle = the rotation is not a finite number of degrees
# The pivot is the point a picture turns about.
refusal-pivot = the pivot is not a finite number, or is too far from the picture
# What was typed is not a number.
refusal-position = the position is not a finite number
# The scale is a clip's size.
refusal-scale = the scale must be greater than zero
# A value typed for how loud a clip is.
refusal-volume = the volume must be zero or more
# A value for how solid a clip is.
refusal-opacity = the opacity must be from zero to one
# A value for the smear of a picture that is moved.
refusal-move-blur = the move blur must be from zero to four frames
# The clip picked as a matte cannot be one.
refusal-matte = a matte must be another picture clip on this timeline
# A value typed for a title.
refusal-text-size = the text size must be greater than zero and at most 512
# A hex color is written like #ffcc00.
refusal-text-color = the text color is not a hex color
# A value for a title's lines.
refusal-text-align = text alignment is not left, center, or right
# Relight is a tool that puts new light on a person.
refusal-relight = that light is not one Relight offers
# Auto reframe is a tool that fits a video into another shape.
refusal-reframe = that shape or setting is not one Auto reframe offers
# Motion blur is a tool that smears things that move fast.
refusal-motion-blur = that blur is not one Motion blur offers
# Optical flow is a tool that makes the frames between two frames.
refusal-flow-rate = Optical flow fills a clip to 30, 50 or 60 frames a second
# The letters picked in a title were deleted meanwhile.
refusal-text-range = Those letters are not in the text
# The space between a title's letters.
refusal-letter-spacing = letter spacing must be from -1 to 4
# The space between a title's lines.
refusal-line-spacing = line spacing must be greater than -1 and at most 4
# How wide a title's line may be before it wraps.
refusal-line-width = the line width must be from zero through 8192
# A face is a font, named by its file.
refusal-face-name = the face is not a file name
# A font's axes are settings such as its weight, written like wght=600.
refusal-face-axes = the face's axes are not written as tags and numbers
# OpenType features, written like liga=1.
refusal-face-features = the font features are not written as tags with 1 or 0
# A stop is one colour of the gradient and its place. Leave #rrggbb as it is.
refusal-gradient = a gradient takes 2 to 8 stops, each #rrggbb at 0 to 1, and an angle
# The effect came with a newer version of Cutlass.
refusal-effect-version = that effect is not in this version
# A .cube file is a LUT.
refusal-lut-kind = that file is not a 3D .cube table
# A value typed for a mask.
refusal-mask-range = a mask number is out of its range
# The track is the path of a followed thing, not a row of the timeline. Followers are
# clips that stick to it.
refusal-track-fit = the track or its followers do not fit the clip
# Another kind of clip is picked.
refusal-strength-kind = a strength belongs on an effect, filter, or adjustment
# The effect was dropped on a sound.
refusal-effect-target = an effect goes on a picture clip
# A value for how strong an effect is.
refusal-effect-strength = the strength must be from zero to one
# This effect has no strength of its own, only its other settings.
refusal-recipe-strength = this effect's controls set how strong it is
# A hex color is written like #ffcc00.
refusal-canvas-color = the canvas color is not a hex color
# The canvas's width or height, in pixels.
refusal-canvas-size = the canvas side must be from 1 to 7680
# The shape asked for the canvas is not on the list.
refusal-canvas-ratio = the canvas ratio is not a project ratio
# The frame rate asked for is not on the list.
refusal-frame-rate = the frame rate is not a project rate
# The colour space asked for is not on the list.
refusal-color-space = the color space is not a project color space
# The limiter's two settings. dBTP and LUFS are units.
refusal-mastering = the ceiling is -24 to 0 dBTP and the loudness target -40 to -5 LUFS
# $error is a technical word for why.
refusal-edit = the edit was refused ({ $error })
# What was typed for an export's bitrate is no number. Mbps is megabits a second: write the
# unit as in export-mbps.
refusal-bitrate-typed = type the bitrate in Mbps, like 16
# A face is a font. Said when the Text shape of a mask is picked and no font on this
# computer can draw its words. To set is to draw words in a font. Lower case and no full
# stop, as the other refusals.
refusal-mask-face = no face can set the text

## Sliding an angle of a multi-camera clip by a typed amount

# In the Angles tab, the field multicam-slide-by-field holds something that is no number.
# To slide an angle (glossary "angle") is to move it earlier or later beside the others.
# Lower case and no full stop, as the other refusals.
refusal-slide-typed = type how far to slide the angle, as a number
# The number typed in the field multicam-slide-by-field is 0, below 0, or too small to
# move the angle at all. Lower case and no full stop, as the other refusals.
refusal-slide-above-zero = type a number above 0
# The field multicam-slide-by-field counts frames (glossary "frame"; the choice
# multicam-slide-frames) and the number typed has a fraction. Lower case and no full stop,
# as the other refusals.
refusal-slide-whole-frames = type a whole number of frames
# The amount typed in the field multicam-slide-by-field is more than 24 hours. "Slides" is
# a verb: an angle can be moved by one day at most in one go. Lower case and no full stop,
# as the other refusals.
refusal-slide-too-far = an angle slides up to a day at a time
# A title clip preset was corrupt or the chosen duration merges keys.
refusal-title-insert = Cannot insert this title. Check the preset and its duration.
# A file name or subfolder is invalid.
refusal-title-name = Choose a valid name and folder without path separators.
# A saved title already uses the chosen name.
refusal-title-exists = A preset with this name already exists in this folder.
# The title preset folder cannot be opened or updated.
refusal-title-file = Could not access the title preset. { $error }
