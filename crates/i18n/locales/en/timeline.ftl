# The timeline, the panel at the foot: its tools, and what is on its tracks. Most of these
# appear when the mouse rests on something.

## A clip that is a timeline of its own

# A small button: leaves a compound clip that is open. Keep the arrow and the space; it
# points back.
timeline-back = ‹ Back
# Over that button.
timeline-back-tip = Back to the timeline the compound clip is on
# Beside that button: what is open now.
timeline-compound = Compound clip

## The tools

# What a screen reader calls the menu of the two tools.
timeline-tools = Tools
# The first tool in that menu, which picks and moves clips. A command, one word.
timeline-select = Select
# The second tool in that menu, which cuts a clip where it is clicked. A command, one
# word.
timeline-split = Split
# Over a tool.
timeline-marker-add = Add marker at the playhead
# Over a tool: puts in a still of the picture at the playhead.
timeline-freeze = Freeze frame
# Over a greyed tool that is not built yet. It brings sounds to the same loudness.
timeline-normalize = Normalize loudness (later)
# Over a greyed tool that is not built yet.
timeline-enhance-voice = Enhance voice (later)
# Over a greyed tool that is not built yet.
timeline-reduce-noise = Reduce noise (later)
# Over the tool of menu-reverse, while the picked clip plays backwards.
timeline-reversed = Reversed
# Over the tool of menu-mirror, while the picked clip is mirrored.
timeline-mirrored = Mirrored
# Over the tool of menu-rotate, while the picked clip is turned.
timeline-rotated = Rotated
# Over the tool of menu-crop, while the sides of the picked clip are cut away.
timeline-cropped = Cropped
# Over a switch: a dragged clip jumps to edges near it. It is on now.
timeline-snap-on = Snap on
# Over the same switch, while it is off.
timeline-snap-off = Snap off
# Over a switch: the clips of the main track close up and leave no gap. It is on now.
timeline-magnet-on = Magnet on
# Over the same switch, while it is off.
timeline-magnet-off = Magnet off
# Over a switch: what sits over a clip of the main track moves with it. It is on now.
timeline-linkage-on = Linkage on
# Over the same switch, while it is off.
timeline-linkage-off = Linkage off
# Over the line that shows the moment in the viewer.
timeline-playhead = Playhead

## The small menu and the dialog of linkage

# What a screen reader calls the arrow beside that switch.
timeline-linkage-options = Linkage options
# A row of the menu, and the dialog's title.
timeline-linkage-settings = Linkage settings
# In the dialog, over boxes to tick with kinds of clips. Audio is the word of
# library-audio.
timeline-linkage-note = With linkage on, the ticked kinds move, split and are deleted with the main-track clip they sit on. Audio includes sound effects.
# One of those boxes: clips that correct light and colour.
timeline-kind-adjust = Adjust
# One of those boxes: videos and pictures that lie over the main track.
timeline-kind-overlay = Overlay

## Writing down what is said

# Over a tool, and the button of its menu: writes down what is said, as captions. A
# command, one word.
timeline-transcribe = Transcribe
# What a screen reader calls the arrow beside that tool.
timeline-transcribe-options = Transcribe options
# Over that arrow.
timeline-transcribe-tip = Transcribe with a model and language
# A row of that menu. $model is a name such as Whisper turbo, $size a number such as 1.6.
# GB is gigabytes: write the unit as in settings-speech-note.
timeline-model = { $model } · { $size } GB
# The same, for a model that is not on this computer yet: it is fetched before it is used.
timeline-model-first = { $model } · { $size } GB · downloads first
# A heading of that menu, over the languages that can be spoken in the video. One word.
# Unlike settings-language.
timeline-speech-language = Language
# In the empty search field over those languages.
timeline-speech-search = Search languages

## A track's head

# The name of the track in the middle, which holds the film itself. One short word.
timeline-main = Main
# The name of a track of videos and pictures. One short word.
timeline-lane-video = Video
# The name of a track of sounds. One short word.
timeline-lane-audio = Audio
# The name of a track of titles. One short word.
timeline-lane-text = Text
# The name of a track of stickers. One short word.
timeline-lane-sticker = Sticker
# The name of a track of effects. One short word.
timeline-lane-effect = Effect
# The name of a track of filters. One short word.
timeline-lane-filter = Filter
# The name of a track of clips that correct light and colour. One short word.
timeline-lane-adjust = Adjust
# What a screen reader calls the field in which a track's name is typed.
timeline-track-name = Track name
# Over a track's icon. $name is the track's name.
timeline-track-rename = { $name } · double-click to rename
# Over the small button of common-lock, while the track is locked.
timeline-unlock = Unlock
# Over the small button of common-hide, while the track is hidden.
timeline-show = Show
# Over the small button of common-mute, while the track is silent.
timeline-unmute = Unmute
# Over the same button: the track is silent because only another one is heard. Use the
# word of common-solo.
timeline-solo-muted = Muted by solo
# Over the small button that opens the track's menu. One word.
timeline-more = More
# On the empty main track.
timeline-no-clips = No clips

## On a clip

# Over a clip filmed with several cameras. $name is its name.
timeline-multicam = Multi-camera clip, { $name }
# On a clip that has one effect. $name is the effect.
timeline-effect = Effect: { $name }
# What a screen reader calls a small mark on a clip: a setting has a value fixed at this
# moment. $time is such as 00:00:04:12.
timeline-key = Keyframe at { $time }
# Over that mark. Shift and Delete are keys.
timeline-key-tip = Keyframe: click to pick it and go to it, Shift-click to pick more, drag to move, Delete to remove
# Over a marker that has no title of its own.
timeline-marker = Marker
# Beside the mouse while a clip stays in its place and other footage is moved into it.
# $seconds is how far, with its sign, such as +1.20 or -0.40. s is the sign of the second.
timeline-slip = Slip { $seconds } s
