# The viewer, the picture in the middle, and the round buttons under it. Most of these
# appear when the mouse rests on a button.

# Over the button that starts the video. A command, one word.
viewer-play = Play
# Over the button that stops the video for a while. A command, one word.
viewer-pause = Pause
# Over the button that writes the picture shown to a file.
viewer-still = Export still frame
# Over a button: draws the frames that text should stay inside of.
viewer-guides-show = Show safe-area guides
# Over the same button, while those frames are shown.
viewer-guides-hide = Hide safe-area guides
# Over the button that makes the picture fill the screen.
viewer-full-screen = Full screen
# Over the same button, while the picture fills the screen.
viewer-full-screen-leave = Leave full screen
# Over a button: where the picture is see-through, a pattern shows it. The canvas is the
# picture's area.
viewer-canvas-clear = Show the canvas clear
# Over the same button: black shows where the picture is see-through.
viewer-canvas-black = Show the canvas on black

## Zoom

# On a small button, 44 points wide, in the place of a figure such as 150%: the whole
# picture is shown. One very short word.
viewer-zoom-fit = Fit
# Over that button: shows the whole picture again.
viewer-zoom-fit-tip = Fit the canvas

## The quality the picture is drawn in while it plays

# Over the button that opens the four choices below.
viewer-quality = Preview quality
# A choice in that menu.
viewer-quality-full = Full quality
# A choice in that menu.
viewer-quality-high = High quality
# A choice in that menu.
viewer-quality-medium = Medium quality
# A choice in that menu.
viewer-quality-low = Low quality
# Under Full quality, small.
viewer-quality-full-note = The canvas's own size
# Under High quality, small.
viewer-quality-high-note = Half size: smooth playback
# Under Medium quality, small: a third of the size.
viewer-quality-medium-note = A third: smoother playback
# Under Low quality, small: a quarter of the size.
viewer-quality-low-note = A quarter: smoothest playback
# On the round button itself, 32 points wide, in small letters: at most five letters, or a
# short form.
viewer-quality-full-short = Full
# On the round button itself, 32 points wide, in small letters: at most five letters, or a
# short form.
viewer-quality-high-short = High
# On the round button itself, 32 points wide, in small letters: at most five letters, or a
# short form. Short for medium.
viewer-quality-medium-short = Med
# On the round button itself, 32 points wide, in small letters: at most five letters, or a
# short form.
viewer-quality-low-short = Low
# At the foot of that menu: the choice changes the viewer only.
viewer-quality-export = Export is always full quality.

## Drawing on the picture

# On the picture, while a shape is drawn point by point and none is there yet.
viewer-pen-start = Click to put a point down, drag to curve it
# On the picture, once there are points. Enter and Esc are keys.
viewer-pen-end = Click the first point to close, Enter to finish, Esc to stop
# On the picture, while the brush is held. Esc is a key.
viewer-brush = Drag on the picture to draw. Esc puts the brush down
# What a screen reader calls a round spot of colour. $color is a code such as #FF0000.
viewer-brush-color = Color { $color }
# The slider for how thick the brush's line is. One word.
viewer-brush-width = Width

## The scene map: a small plan of the 3D scene in the viewer's lower left corner, each clip a line and the camera a dot

# A tab at the map's top: shows the scene from above. A noun, the side seen, not a verb.
# The two tabs stand side by side and have room for about 12 letters together.
viewer-scene-top = Top
# The tab beside viewer-scene-top: shows the scene from the side. A noun. The two tabs
# have room for about 12 letters together.
viewer-scene-side = Side
# What a screen reader calls the tab viewer-scene-top: the view from above.
viewer-scene-top-view = Top view
# What a screen reader calls the tab viewer-scene-side: the view from the side.
viewer-scene-side-view = Side view
# What a screen reader calls the small arrow at the map's top right: it folds the map away
# to its two tabs, and opens it again. A command.
viewer-scene-fold = Fold the map
# Over a clip or the camera on the map, when the mouse rests on it. Shift is a key. "It"
# is the clip or camera under the mouse; a fine move is a slower, more exact one.
viewer-scene-move-tip = Drag to move it. Hold Shift for a fine move.
# Over the empty part of the map, when the mouse rests on it. Cmd is a key. Pinch is two
# fingers on a trackpad; Cmd-scroll is the scroll wheel with that key held; to fit is to
# show the whole scene again.
viewer-scene-zoom-tip = Pinch or Cmd-scroll to zoom. Double-click to fit.

# Clickable transport clock, in hours, minutes, seconds and frames.
viewer-seek-time = Current timecode
viewer-seek-time-tip = Enter HH:MM:SS:FF, a frame number from 0, or a step like +10 or -5. Enter to seek, Esc to cancel.
# An invalid timecode leaves the playhead where it was.
viewer-seek-invalid = Enter a valid timecode (HH:MM:SS:FF) or frame number.
