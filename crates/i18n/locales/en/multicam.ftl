# A multi-camera clip (glossary "multi-camera clip": recordings of one moment from several cameras, joined into one clip) and its angles (glossary "angle": one camera of it, and what it filmed). The Angles tab of the inspector (inspector-tab-angles) is for the picked piece of such a clip: which angle it shows, which is heard, the list of all angles, and a way to slide one that is out of step. The angle viewer beside the picture shows the angles in a grid, to click while the film plays.
# "Cut" is a noun in all of these, in two senses the notes tell apart: a piece of the multi-camera clip that shows one angle, or the place where the film changes from one angle to the next. Use the word of menu-angle for an angle and the words of menu-angle-viewer for the angle viewer.

## Rows of the clip menu's Angle submenu and of the lists of angles in the Angles tab

# A row of the clip menu's Angle submenu (menu-angle): the angle (glossary "angle") that
# the picked cut shows now. $name is the angle's name, which the user can change, such as
# Camera 1. Keep the words in the brackets short.
multicam-angle-showing = { $name } (showing)
# A row of that submenu, or of a list of angles in the Angles tab, for an angle whose file
# cannot play. $name is the angle's name; $trouble says in two words what is wrong, such
# as "file missing". Only the brackets and the order are yours.
multicam-angle-trouble = { $name } ({ $trouble })
# A row of that submenu, or of the list beside multicam-shows: the camera of this angle
# was not recording through all of the picked cut, so the cut would show nothing then.
# $name is the angle's name; $when says for how long, such as "for 16.0 s", "for part" or
# "here". Keep it short.
multicam-angle-no-picture = { $name } (no picture { $when })
# A row of the list beside multicam-hear: this angle was not recording through all of the
# picked cut, so the cut would be silent then. $name is the angle's name; $when says for
# how long, such as "for 2.0 s", "for part" or "here". Keep it short.
multicam-angle-no-sound = { $name } (no sound { $when })
# In a closed list of angles in the Angles tab, where the chosen angle's name would be: no
# angle is chosen. It speaks of an angle. One word.
multicam-angle-none = None

## The hint over the edge that two touching clips share on the timeline

# Tip over the edge between two cuts of one multi-camera clip (glossary "multi-camera
# clip"), under the clip's name. "The cut" is a noun: the place where the film changes
# from one angle to the next. To trim (glossary "trim") is to move one clip's end. $hold
# is the name of the key to hold down: Alt, or Option on a Mac. Tips have room.
multicam-edge-cut = Drag to move the cut. Hold { $hold } to trim this clip alone
# Tip over the edge that two other touching clips share, under the clip's name. To trim
# (glossary "trim") is to move one clip's end. "The cut" is a noun: the place where one
# clip ends and the next starts. $hold is the name of the key to hold down: Alt, or Option
# on a Mac. Tips have room.
multicam-edge-trim = Drag to trim. Hold { $hold } to move the cut between the two clips

## The top of the Angles tab: the angle viewer and what the picked cut shows

# A note that fills the Angles tab when not exactly one cut of a multi-camera clip is
# picked. "Cut" is a noun: a piece of the clip, which shows one angle (glossary "angle").
# There is room.
multicam-pick-one = Pick one cut to see its angles.
# A wide button at the top of the Angles tab: shows the angle viewer, a grid of all
# angles, beside the picture. A command. Use the words of menu-angle-viewer.
multicam-viewer-open = Open angle viewer
# The same button while the angle viewer is open. A command. Use the words of
# menu-angle-viewer.
multicam-viewer-close = Close angle viewer
# Tip over the button multicam-viewer-open or multicam-viewer-close. The picture is the
# film in the viewer. To switch is to make the film show another angle from this moment
# on. Tips have room.
multicam-viewer-tip = See every angle beside the picture and switch while it plays
# A row's name: beside it stands the name of the angle the picked cut shows, in a list to
# pick another. "Cut" is a noun, the picked piece of the clip; "shows" is a verb. The
# names of rows have room for about 14 letters.
multicam-shows = This cut shows
# A warning line under the row multicam-shows: the camera of the angle shown was not
# recording for some of the picked cut. $when says when, such as "for the last 9.8 s",
# "for the first 2.0 s and the last 1.5 s", "for part" or "for all". "Cut" is a noun, the
# picked piece of the clip.
multicam-no-picture = No picture { $when } of this cut
# A button in the Angles tab. The same command as menu-join-cut: use its words. "The cut"
# is a noun: the change of angle at the start of the picked piece.
multicam-remove-cut = Remove the cut before
# Tip over the button multicam-remove-cut. Here "cut" is a piece of the clip: the piece
# before the picked one goes on showing its angle to the end of the picked one.
multicam-remove-cut-tip = The cut before this one plays on to the end of it
# A button beside multicam-remove-cut. The same command as menu-join-cuts: use its words.
multicam-remove-cuts = Remove all cuts
# Tip over the button multicam-remove-cuts: the multi-camera clip is in one piece again
# and shows the angle of the picked cut from start to end.
multicam-remove-cuts-tip = One clip again, showing this cut's angle all through

## Sound: which angle is heard

# A heading in the Angles tab, over the choice of which angle is heard. A noun.
multicam-sound = Sound
# Under the heading multicam-sound, in place of the choices, when no angle (glossary
# "angle") of the clip has sound.
multicam-sound-none = None of the angles has sound.
# One of two choices side by side under the heading multicam-sound: the sound of one angle
# is heard all through the clip. The two share the width of a narrow panel, so keep it
# short.
multicam-sound-one = One angle
# Tip over the choice multicam-sound-one. "Cut" is a noun: a piece of the clip.
multicam-sound-one-tip = The same sound under every cut
# The other choice beside multicam-sound-one: the sound changes with the picture. A
# command; "follow" is a verb. The two share the width of a narrow panel, so keep it
# short.
multicam-sound-follow = Follow the angle
# Tip over the choice multicam-sound-follow. "Cut" is a noun: a piece of the clip.
multicam-sound-follow-tip = Each cut plays the sound of the angle it shows
# A row's name: beside it stands the angle whose sound is heard, in a list to pick
# another. A verb. The names of rows have room for about 14 letters.
multicam-hear = Hear
# A warning line under the row multicam-hear: the angle that is heard was not recording
# for some of the picked cut, so nothing is heard then. "Silent" is an adjective. $when
# says when, such as "for the last 2.0 s", "for part" or "for all". "Cut" is a noun, the
# picked piece of the clip.
multicam-silent = Silent { $when } of this cut
# A warning line under the heading multicam-sound: the angle chosen to be heard has its
# volume (glossary "volume") at 0. $name is the angle's name.
multicam-quiet = { $name } is at volume 0, so it is not heard
# The same line when several angles chosen to be heard are at volume 0. $name is the name
# of the first, $count how many more there are, 1 or more.
multicam-quiet-more =
    { $count ->
        [one] { $name } and { $count } more are at volume 0, so they are not heard
       *[other] { $name } and { $count } more are at volume 0, so they are not heard
    }
# A button under the line multicam-quiet: makes those angles loud again. A command: turn
# the volume up. Keep it short.
multicam-turn-up = Turn up
# Tip over the button multicam-turn-up. "Them" are the angles that are at volume 0.
multicam-turn-up-tip = Give them the volume they had before

## The list of the clip's angles

# A heading in the Angles tab, over the list of all angles (glossary "angle") of the
# multi-camera clip. What is set under it holds for every cut, that is every piece, of the
# clip, not only for the picked one.
multicam-angles = Angles, in every cut of this clip
# What a screen reader calls the field with an angle's name, in that list. $number is the
# angle's place in the list, counted from 1.
multicam-angle-name = Name of angle { $number }
# In the empty field for an angle's name. A noun.
multicam-angle-name-hint = Name
# A small line under an angle's name: the file it plays and from where to where it lies in
# the clip. $file is the file's name, with a few words such as "and 2 more" when the angle
# has several files; $start and $end are timecodes such as 00:00:02:10. The line is cut
# short when it is too long.
multicam-angle-file = { $file }, { $start } to { $end }
# A note under the list of angles. "This" is the multi-camera clip (glossary "multi-camera
# clip"). There is room.
multicam-angles-fixed = The angles are the clips picked when this was made. To add a camera, pick all the recordings again, with the new one, and make another multi-camera clip.

## Sliding an angle that is out of step

# A heading in the Angles tab. To slide an angle is to move it earlier or later in time
# beside the others, so that all cameras show the same moment together. Out of step: not
# lined up with the others.
multicam-slide = Slide an angle that is out of step
# A row's name under the heading multicam-slide: beside it stands the angle to slide. A
# noun, the glossary term "angle": use the word of menu-angle. Unlike inspector-angle,
# which is a direction in degrees. The names of rows have room for about 14 letters.
multicam-slide-angle = Angle
# A row's name under the heading multicam-slide: beside it stand a number and its unit,
# how far the angle is slid, as in "slide by 2 frames". A preposition. Keep it very short.
multicam-slide-by = By
# What a screen reader calls the field with that number: how far to slide the angle.
multicam-slide-by-field = Slide by
# One of two choices beside the number: it counts frames (glossary "frame"). A plural
# noun, one short word.
multicam-slide-frames = Frames
# The other choice beside multicam-slide-frames: the number is in milliseconds. ms is the
# sign of the millisecond; write it as your language does.
multicam-slide-ms = ms
# A button under the heading multicam-slide: slides the angle so that it plays sooner. One
# word. It stands beside multicam-slide-later, each half as wide as the panel.
multicam-slide-earlier = Earlier
# Tip over the button multicam-slide-earlier. The others are the other angles of the clip.
multicam-slide-earlier-tip = Play this angle sooner beside the others
# A button beside multicam-slide-earlier: slides the angle so that it plays later. One
# word.
multicam-slide-later = Later
# Tip over the button multicam-slide-later. The others are the other angles of the clip.
multicam-slide-later-tip = Play this angle later beside the others

## The foot of the Angles tab

# A wide button at the foot of the Angles tab. A verb, one word. The same command as
# menu-flatten-multicam: use its word for Flatten.
multicam-flatten = Flatten
# Tip over the button multicam-flatten. The cuts, the pieces of the multi-camera clip,
# become ordinary clips of the cameras they show. "Track" is a noun, the glossary term
# "track": a row of the timeline.
multicam-flatten-tip = Turn the cuts into plain clips, with the sound on its own track
# A note at the foot of the Angles tab. Pre-process is the command of
# menu-preprocess-compound, which works out a clip's frames ahead of time into one file:
# use its word. See also menu-no-preprocess. "Cut" is a noun: a piece of the clip. There
# is room.
multicam-no-preprocess = Pre-process is off for a multi-camera clip: each cut shows its own angle, so one file cannot stand in for them all.

## The angle viewer: a grid of cells beside the picture, one for each angle, to click while the film plays

# In the middle of the empty angle viewer, when the playhead (glossary "playhead") is not
# on a multi-camera clip (glossary "multi-camera clip"). A command. It wraps; there is
# room.
multicam-viewer-empty = Move the playhead onto a multi-camera clip
# In the middle of the cell of an angle (glossary "angle") that is a sound recorder and
# has no picture. Two short words: a cell can be small, and words that do not fit are left
# out.
multicam-cell-sound-only = Sound only
# In the middle of a cell whose camera was not recording at this moment. Two short words:
# a cell can be small, and words that do not fit are left out.
multicam-cell-no-picture = No picture

## What a screen reader says of a cell of the angle viewer

# What a screen reader calls the cell of a camera. $number is the number on the cell, 1 to
# 9, which is also the key that shows it; $name is the angle's name, which the user can
# change, such as Camera 1. "Angle" is the glossary term "angle": use the word of
# menu-angle.
multicam-cell = Angle { $number }, { $name }
# The same as multicam-cell for the angle whose sound the film plays now. "Heard": it is
# the one being heard.
multicam-cell-heard = Angle { $number }, { $name }, heard
# The same as multicam-cell for an angle whose file cannot play. $trouble says in two
# words what is wrong, such as "file missing".
multicam-cell-trouble = Angle { $number }, { $name }, { $trouble }
# The same as multicam-cell-heard for an angle whose file cannot play. $trouble says in
# two words what is wrong, such as "file missing".
multicam-cell-heard-trouble = Angle { $number }, { $name }, heard, { $trouble }
# What a screen reader calls the cell of a sound recorder, an angle with no picture and no
# number. $name is the angle's name, such as Recorder 1. Use the words of
# multicam-cell-sound-only.
multicam-recorder = { $name }, sound only
# The same as multicam-recorder for the recorder whose sound the film plays now. "Heard":
# it is the one being heard.
multicam-recorder-heard = { $name }, sound only, heard
# The same as multicam-recorder for a recorder whose file cannot play. $trouble says in
# two words what is wrong, such as "file missing".
multicam-recorder-trouble = { $name }, sound only, { $trouble }
# The same as multicam-recorder-heard for a recorder whose file cannot play. $trouble says
# in two words what is wrong, such as "file missing".
multicam-recorder-heard-trouble = { $name }, sound only, heard, { $trouble }

## The tip over a cell of the angle viewer

# Tip over the cell of a camera when no keys are set for it. To switch to an angle is to
# make the film show it from this moment on; to hear it is to make the film play its sound
# and keep the picture. $name is the angle's name, such as Camera 2; $hold is the name of
# the key to hold down: Alt, or Option on a Mac. Tips have room.
multicam-cell-tip = Click to switch to { $name }. Hold { $hold } and click to hear it
# The same as multicam-cell-tip when keys are set for the angle. $keys is that shortcut,
# such as 2 or Ctrl+2; $name is the angle's name; $hold is the name of the key to hold
# down: Alt, or Option on a Mac.
multicam-cell-tip-keys = Click, or press { $keys }, to switch to { $name }. Hold { $hold } and click to hear it
# Tip over the cell of a sound recorder, which has no picture to switch to. To hear it is
# to make the film play its sound. $hold is the name of the key to hold down: Alt, or
# Option on a Mac; $name is the angle's name, such as Recorder 1.
multicam-recorder-tip = Hold { $hold } and click to hear { $name }

## The line under the cells that turns the pages, when there are more angles than fit in one grid

# In the middle of the line under the cells: which page of angles is on show. $page is the
# number of the page shown, from 1; $pages is how many pages there are, 2 or more. It
# counts pages, not angles. Keep it short: a button stands close on each side.
multicam-pages = Angles { $page } of { $pages }
# Tip and screen reader's name of the button "<" at the left of multicam-pages: shows the
# page of angles before this one.
multicam-pages-previous = Previous angles
# Tip and screen reader's name of the button ">" at the right of multicam-pages: shows the
# next page of angles.
multicam-pages-more = More angles

## The round button under the picture that opens the angle viewer

# Tip and screen reader's name of a round button under the picture, among those of
# viewer-play: shows the angle viewer beside the picture. A command. Use the words of
# menu-angle-viewer.
multicam-round-open = Open the angle viewer
# The same button while the angle viewer is open. A command. Use the words of
# menu-angle-viewer.
multicam-round-close = Close the angle viewer
