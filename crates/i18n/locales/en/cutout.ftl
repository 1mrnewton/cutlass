# The inspector's page that takes the background away from behind a person or an object of a video clip (its name is inspector-page-background): cutout by a model or by hand, an outline round the cutout, and chroma key.
# The list of picks and the brushes of Paint by hand show on the AI remove page too, where they mark what is taken out of the picture.

## The parts of the page

# The name of a part of the panel, with a switch: a model finds the person or object in
# every frame and takes the background away. This is the glossary's cutout, done by the
# app alone. Two or three words.
cutout-auto = Auto removal
# A note in the part cutout-auto while its switch is off: what the switch does. A command
# to the app, said as what it does. There is room.
cutout-auto-note = Take the background off from behind the person or object.
# The name of a part of the panel, with a switch: an outline drawn round what is kept of
# the clip. A noun, the glossary's stroke (an outline), not a stroke of a brush. One word.
cutout-stroke = Stroke
# The name of a part of the panel, with a switch: the user shows which object to keep by
# clicking it or painting it, and the background is taken away round it. The glossary's
# cutout, done by hand. Two or three words.
cutout-custom = Custom removal
# The name of a part of the panel, with a switch: makes one colour of the clip
# see-through. The glossary's chroma key. Two or three words.
cutout-chroma = Chroma key

## While the matte is made

# A note under the switch while the app works on the clip. $percent is a whole number from
# 0 to 100. Write the percent sign as your language does.
cutout-removing = Removing the background { $percent }%
# The same note once the app can tell how long it still takes. $percent is a whole number
# from 0 to 100, $time a wait such as "40 s" or "3 min" (job-seconds, job-minutes). Write
# the percent sign as your language does.
cutout-removing-left = Removing the background { $percent }%, about { $time } left
# A note under the switch when the work has not been done yet. Uncut means with its
# background still there, not unedited. Matte is the glossary's matte, clip the glossary's
# clip.
cutout-uncut = The clip shows uncut until its matte is made.
# A button under the note cutout-uncut: starts the work that takes the background away. A
# command. Matte is the glossary's matte. Two words.
cutout-make-matte = Make matte
# A note while a file is fetched from the internet. The model is the file the app needs to
# find the person or to follow the object. $percent is a whole number from 0 to 100. Write
# the percent sign as your language does.
cutout-model-downloading = Downloading the model { $percent }%
# Over the greyed button common-download, when the mouse rests on it: the app does one job
# at a time. A job is work that runs in the background.
cutout-wait = Wait for the job that is running.

## The edge of the cutout

# A row's name, beside a slider from 0 to 100: how wide the soft edge of what is kept is.
# Feather is a verb here, to soften. Also a row of chroma key. Room for about 14 letters.
cutout-feather = Feather edge
# A row's name, beside a slider from 0 to 100: pulls the edge of what is kept inwards, so
# that no rim of background is left on it. Clean up is a verb. Also a row of chroma key.
# Room for about 14 letters.
cutout-clean-up = Clean up edge

## The outline round the cutout

# A note in the part cutout-stroke while the clip has no cutout: its rows are greyed. Auto
# removal and Custom removal are cutout-auto and cutout-custom: use their words. To
# outline is to draw the stroke round it.
cutout-stroke-off = Turn Auto removal or Custom removal on to outline what is kept.
# A row's name, beside a slider from 0 to 100: how thick the outline (the glossary's
# stroke) is. A noun. Room for about 14 letters.
cutout-stroke-size = Size
# A row's name, beside a slider from 0 to 100: how wide the gap between what is kept and
# its outline is. A noun. Room for about 14 letters.
cutout-stroke-spacing = Spacing
# A row's name, beside a slider from 0 to 100: how much grain the outline (the glossary's
# stroke) has, as on rough paper. Room for about 14 letters.
cutout-stroke-texture = Object texture

## Choosing the object by hand

# A note in the part cutout-custom while the user chooses the object. Preview is the
# glossary's preview. Shift-click is a click with the Shift key held; name the key as
# timeline-key-tip does. To take a part out is to leave it out of what is kept. There is
# room.
cutout-custom-picking = Click the object on the preview a few times, across all of it: one click can find only the part under it. Shift-click to take a part out.
# A note in the part cutout-custom. The selection model is the file that finds an object
# from a click; this machine is the user's computer.
cutout-no-select-model = The selection model is not on this machine yet.
# A row's name, beside the buttons cutout-select-object and cutout-clear. A command, to
# choose the object; a noun such as Selection is fine too. Room for about 14 letters.
cutout-select = Select
# A button in the row cutout-select: the user then clicks the object to keep on the
# preview. A command. Two words.
cutout-select-object = Select object
# The button that stands in place of cutout-select-object while the user clicks the
# object: ends the choosing and keeps what was chosen. One word.
cutout-select-done = Done
# Over the greyed button cutout-select-object, when the mouse rests on it. Playhead is the
# glossary's playhead, clip the glossary's clip. Unlocked means its track is not locked
# (common-lock).
cutout-select-off = Put the playhead on an unlocked video clip.
# A button in the row cutout-select: takes the choice of the object away, and the cutout
# made from it. A command, a verb, not the adjective. One word.
cutout-clear = Clear

## The list of picks

# A row's name, before the list of picks. A pick is a frame of the clip on which the user
# marked the object, by clicks or with a brush. A noun in the plural. Room for about 14
# letters.
cutout-picks = Picks
# One line of that list. $at is the moment of the pick as a timecode such as 00:01:12:05,
# or the words of cutout-pick-off. $what is cutout-pick-clicks or cutout-pick-strokes.
# Keep the dot between them.
cutout-pick-line = { $at } · { $what }
# One line of that list, for a pick that has clicks and brush strokes. $at is the moment
# as a timecode, or the words of cutout-pick-off. $clicks is cutout-pick-clicks, $strokes
# is cutout-pick-strokes. Keep the dot.
cutout-pick-line-both = { $at } · { $clicks }, { $strokes }
# In a line of that list: how many times the user clicked the object on that frame. $count
# is the number, 0 too. A noun, the clicks of the mouse.
cutout-pick-clicks =
    { $count ->
        [one] { $count } click
       *[other] { $count } clicks
    }
# In a line of that list: how many strokes the user painted on that frame. $count is the
# number. A stroke of the brush here, not the outline of the glossary's stroke: use the
# word of cutout-undo-stroke.
cutout-pick-strokes =
    { $count ->
        [one] { $count } stroke
       *[other] { $count } strokes
    }
# In a line of that list, in place of the moment: the picked frame is no longer in the
# part of the video the clip shows, for example after a trim. Starts the line in lower
# case in English; write it as your language starts a line. Clip is the glossary's clip.
cutout-pick-off = off the clip
# A small button at the end of a line of that list: moves the playhead to the pick. A
# command. One or two short words.
cutout-pick-go = Go to
# Over the button cutout-pick-go, when the mouse rests on it. Playhead is the glossary's
# playhead; a pick is a frame on which the user marked the object.
cutout-pick-go-tip = Move the playhead to this pick.
# A small button at the end of a line of that list: takes that pick away. A command. One
# word.
cutout-pick-remove = Remove
# Over the button cutout-pick-remove, when the mouse rests on it. To make the clip again
# is to work it out once more without that pick.
cutout-pick-remove-tip = Take this pick out and make the clip again.
# Over the greyed button cutout-pick-remove, when the mouse rests on it. A job is work
# that runs in the background; picking is clicking the object, painting is marking it with
# a brush.
cutout-pick-remove-wait = Wait for the job, or finish picking or painting.

## Painting the object by hand

# A small heading over the four brushes: the user paints over the object on the preview. A
# command or a noun. There is room for about 30 letters.
cutout-paint = Paint by hand
# A small button, one of four in a row: a brush that paints what is kept and finds the
# object's edge by itself. A noun. Two short words.
cutout-smart-brush = Smart brush
# A small button, one of four in a row: a brush that takes away from what is kept and
# finds the edge by itself. A noun. Two short words.
cutout-smart-eraser = Smart eraser
# A small button, one of four in a row: a plain brush that paints what is kept. A noun.
# One word.
cutout-brush = Brush
# A small button, one of four in a row: a plain brush that takes away from what is kept. A
# noun. One word.
cutout-eraser = Eraser
# Over the greyed brushes, when the mouse rests on them. The model is a file that is not
# on the computer yet; it follows the painted object through the clip.
cutout-paint-needs-model = Painting needs the model that follows the object.
# A note under the brushes once one is chosen. A command to the user. Preview is the
# glossary's preview.
cutout-paint-note = Paint over the preview.
# A row's name, beside a slider from 0 to 100: how large the brush is. A noun. Room for
# about 14 letters.
cutout-brush-size = Size
# A button under the brush's size: takes back the last stroke painted. A command. A stroke
# of the brush here, not the outline of the glossary's stroke. Undo is the glossary's
# undo. Two words.
cutout-undo-stroke = Undo stroke
# A button beside common-cancel: keeps what was painted and follows it through the clip. A
# command, one word.
cutout-paint-apply = Apply

## Chroma key

# Over the greyed rows of the part cutout-chroma, when the mouse rests on them. Chroma key
# is cutout-chroma: use its words. To key out a colour is to make it see-through.
cutout-chroma-off = Switch Chroma key on to key out a colour.
# A row's name, beside a small field with the colour that is made see-through. A noun, the
# tool that picks a colour. Room for about 14 letters.
cutout-key-color = Color picker
# A button under the row cutout-key-color: sets the colour to the green of a green screen.
# Also stands in that row while the switch is off. The colour's name. One word.
cutout-key-green = Green
# A button beside cutout-key-green: sets the colour to the blue of a blue screen. The
# colour's name. One word.
cutout-key-blue = Blue
# A row's name, beside a slider from 0 to 100: how much of the darker parts of the keyed
# colour is kept, such as a person's shadow on a green wall. A noun. Room for about 14
# letters.
cutout-key-shadow = Shadow
