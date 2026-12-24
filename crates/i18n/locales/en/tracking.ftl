# Tracking in the inspector: the Tracking tab (inspector-tab-tracking) makes a text, caption, sticker, shape or overlay video follow a subject in the video under it; Camera tracking on a video clip's Basic page holds a subject still; Track mask on the Mask page makes a clip's mask follow a subject.
# Tracking is the glossary term "tracking". The subject is the thing in the picture that is followed; the box is the rectangle drawn round it on the preview. "To track" here is never the timeline's row (glossary "track").

## The Tracking tab of a text, caption, sticker, shape or overlay video

# A tile beside the None tile (inspector-none-tile): makes the item follow something that
# moves in the video under it. Glossary term "tracking". A tile breaks between words only
# and has two lines of about 10 letters each.
tracking-motion = Motion tracking
# Tip over the tile tracking-motion. A command. The box is the rectangle shown on the
# preview (glossary "preview"). There is room.
tracking-motion-tip = Follow what is under the box on the preview
# Note under the tiles while the item follows nothing. Motion tracking is the tile: use
# the words of tracking-motion. The item is the picked text, caption, sticker, shape or
# overlay video. There is room.
tracking-motion-how = Pick Motion tracking, then drag the box onto what the item follows.
# Note in place of tracking-motion-how or tracking-camera-how while tracking cannot start.
# $error is the reason, written elsewhere as a short sentence in lower case with no full
# stop, such as "move the playhead onto the clip" or "tracking belongs on a video clip"
# (the refusal messages and their like). Write it so that any such sentence can follow,
# for instance after a colon. Track is a verb: to follow a subject.
tracking-blocked = To track, { $error }.
# Name of a switch on the Tracking tab: on, the item grows and shrinks with what it
# follows. A noun, the item's size. May be the word of inspector-scale. Switch names may
# be a little longer than the 14 letters of a row name.
tracking-scale = Scale
# Tip over the switch tracking-scale. There is room.
tracking-scale-tip = The item grows and shrinks with what it follows
# Name of a switch on the Tracking tab: on, the gap between the item and what it follows
# grows and shrinks with it. A noun. Switch names may be a little longer than the 14
# letters of a row name.
tracking-distance = Distance
# Tip over the switch tracking-distance. "It" at the end is what the item follows. There
# is room.
tracking-distance-tip = The item's gap to what it follows grows and shrinks with it

## While a track is set up: the note, the direction and the buttons (Tracking tab and Track mask)

# Note on the Tracking tab before a box is drawn, when a click can find the subject. The
# item is the picked text, sticker or shape; "keeps its place against it" means it stays
# where it is relative to the subject. Glossary "preview". There is room.
tracking-draw-click-item = Click the subject on the preview, or drag a box around it. The item keeps its place against it.
# The same note under Track mask: the clip's mask (glossary "mask") stays where it is
# relative to the subject. There is room.
tracking-draw-click-mask = Click the subject on the preview, or drag a box around it. The mask keeps its place against it.
# The same note as tracking-draw-click-item when the subject cannot be found by a click,
# so only a box can be drawn. There is room.
tracking-draw-drag-item = Drag a box around the subject on the preview. The item keeps its place against it.
# The same note as tracking-draw-click-mask when only a box can be drawn. There is room.
tracking-draw-drag-mask = Drag a box around the subject on the preview. The mask keeps its place against it.
# Note while one frame of a finished track is put right (after tracking-fix-frame), when a
# click can find the subject. "Where it is at the playhead" is the subject's place in the
# frame now shown. Glossary "preview", "playhead". There is room.
tracking-fix-click = Click the subject on the preview, or drag a box around it where it is at the playhead.
# The same note as tracking-fix-click when only a box can be drawn. There is room.
tracking-fix-drag = Drag a box around the subject on the preview where it is at the playhead.
# Note once a box is on the preview. $target is the name of the video clip that is
# tracked, a name the user or the file gave. "Its corners" are the box's. Start tracking
# is the button: use the words of tracking-start-tracking. There is room.
tracking-box-ready = Drag the box onto the subject in { $target }, or its corners to fit it, then Start tracking.
# Name of a row with a list of three choices (tracking-both, tracking-forward,
# tracking-backward): which way in time the subject is followed from the frame where the
# box was drawn. Also read by screen readers as the list's name. About 14 letters.
tracking-direction = Direction
# A choice in the row tracking-direction: forward to the clip's end and backward to its
# start. One or two words.
tracking-both = Both
# A choice in the row tracking-direction: only onward in time, to the clip's end. One or
# two words.
tracking-forward = Forward
# A choice in the row tracking-direction: only back in time, to the clip's start. One or
# two words.
tracking-backward = Backward
# Button under the note: follows the box through the video. A command; Start is a verb.
# Glossary "tracking". Two or three words.
tracking-start-tracking = Start tracking
# Tip over the button tracking-start-tracking while it cannot be pressed: there is no box
# yet. There is room.
tracking-start-tracking-first = Click the subject or draw a box on the preview first

## An item or mask that follows

# Note on the Tracking tab and under Track mask once the item or the mask follows. $target
# is the name of the video clip it follows, a name the user or the file gave. The one that
# follows is not named: "(It) follows ...". There is room.
tracking-follows = Follows { $target }.
# Button: the box is drawn again at the playhead to put the track right from this frame
# on. Fix is a verb, to correct, not to fasten or freeze. Glossary "frame". Two words.
tracking-fix-frame = Fix frame
# Tip over the button tracking-fix-frame. A command; track is a verb, to follow the
# subject. Glossary "playhead". There is room.
tracking-fix-frame-tip = Draw the box again at the playhead and track from there
# Button on the Tracking tab: takes the motion off the item, so it follows nothing. A
# command. Two or three words.
tracking-stop-following = Stop following

## Camera tracking, a part of a video clip's Basic page

# Name of a part of the Basic page, with a box to turn it on: the clip's own picture moves
# so that a subject holds still, as if the camera followed it. Glossary term "tracking".
# Also read by screen readers. Two or three words.
tracking-camera = Camera tracking
# Note at the top of that part while the app follows the subject through the video.
# $percent is a whole number from 0 to 100. Write the percent sign as your language does.
tracking-progress = Tracking { $percent }%
# A tile under Camera tracking, and a small button in the row tracking-find: the app finds
# a face in the picture and boxes it. A noun. One word of about 10 letters.
tracking-face = Face
# A tile under Camera tracking, and a small button in the row tracking-find: the app finds
# a person's whole body and boxes it. A noun. One word of about 10 letters.
tracking-body = Body
# A tile under Camera tracking, and a small button in the row tracking-find: the app finds
# a hand and boxes it. A noun. One word of about 10 letters.
tracking-hand = Hand
# Tip over tracking-face. A command. Glossary "playhead": in the frame now shown. There is
# room.
tracking-find-face = Find the face at the playhead
# Tip over tracking-body. A command. Glossary "playhead". There is room.
tracking-find-body = Find the body at the playhead
# Tip over tracking-hand. A command. Glossary "playhead". There is room.
tracking-find-hand = Find the hand at the playhead
# Tip over tracking-face while it cannot be pressed. The detector is the file the app
# needs to find faces; this machine is the user's computer. There is room.
tracking-no-face-detector = The face detector is not on this machine
# Tip over tracking-body while it cannot be pressed. The detector is the file the app
# needs to find bodies. There is room.
tracking-no-body-detector = The body detector is not on this machine
# Tip over tracking-hand while it cannot be pressed. The detector is the file the app
# needs to find hands. There is room.
tracking-no-hand-detector = The hand detector is not on this machine
# The fourth tile under Camera tracking, after Face, Body and Hand: the user shows the
# subject with a click or a box. An adjective, "of your own choosing". One word of about
# 10 letters.
tracking-custom = Custom
# Tip over the tile tracking-custom. A command. There is room.
tracking-custom-tip = Click the subject or draw a box around it
# Name of a switch under Camera tracking: zooms the moving picture in so that it always
# covers the canvas. Fit is a verb. Glossary "canvas". Switch names may be a little longer
# than the 14 letters of a row name.
tracking-fit = Fit to canvas
# Tip over the switch tracking-fit. A command. There is room.
tracking-fit-tip = Zoom in just enough that the picture's edges never show
# Name of a switch under Camera tracking: the subject keeps one size in the picture. Lock
# is a verb, to hold fixed; the object is the subject that is followed. Switch names may
# be a little longer than the 14 letters of a row name.
tracking-lock-size = Lock object size
# Tip over the switch tracking-lock-size. A command; Scale is a verb, to make larger or
# smaller. There is room.
tracking-lock-size-tip = Scale the picture so the subject keeps its size
# Name of a switch under Camera tracking: the parts of the canvas that the moving picture
# leaves bare show a blurred copy of the picture. Blur is a verb. Glossary "canvas".
# Switch names may be a little longer than the 14 letters of a row name.
tracking-blur = Blur canvas
# Tip over the switch tracking-blur. A command; "it" is the picture. There is room.
tracking-blur-tip = Fill what the moving picture uncovers with a blurred copy of it
# Note under the switches while Camera tracking is set up and a box is drawn. There is
# room.
tracking-camera-change = Click or drag again to change the box.
# Note under the switches while Camera tracking is set up with no box yet, when a click
# can find the subject. Face, Body and Hand are the tiles: use the words of tracking-face,
# tracking-body and tracking-hand. Glossary "preview". There is room.
tracking-camera-pick-click = Pick Face, Body or Hand, or click the subject on the preview or drag a box around it.
# The same note as tracking-camera-pick-click when only a box can be drawn. Use the words
# of tracking-face, tracking-body and tracking-hand. There is room.
tracking-camera-pick-drag = Pick Face, Body or Hand, or drag a box around the subject on the preview.
# Button beside common-cancel while Camera tracking is set up: follows the boxed subject
# through the clip. A verb, a command. One word.
tracking-start = Start
# Tip over the button tracking-start while it cannot be pressed. A command; Box is a verb,
# to draw a box round. Glossary "preview". There is room.
tracking-start-first = Box the subject on the preview first
# Note under the switches once Camera tracking is on the clip. There is room.
tracking-camera-on = The picture moves so the subject holds still.
# Button under the note tracking-camera-on: sets Camera tracking up anew at the playhead.
# Track is a verb, to follow the subject. Two words.
tracking-again = Track again
# Tip over the button tracking-again. A command; Box is a verb, to draw a box round.
# Glossary "playhead". There is room.
tracking-again-tip = Box the subject again at the playhead
# Note under the switches before Camera tracking is set up. Custom is the tile: use the
# word of tracking-custom. The face, body and hand are the things found, in lower case
# where the language has it. There is room.
tracking-camera-how = Pick what to hold still: a face, a body, a hand, or Custom.

## Track mask, on the Mask page

# Heading of a part of the Mask page: the clip's own picture is tracked and its mask
# follows the subject. Track is a verb, to follow a subject, not a row of the timeline.
# Glossary "mask", "tracking". Two words.
tracking-mask = Track mask
# Note under the heading tracking-mask for the mask of the Adjust tab, which limits a
# colour correction to a part of the picture; a mark beside the heading says it comes
# later (menu-later). There is room.
tracking-mask-colour = A colour mask cannot follow a subject yet.
# Button under the row tracking-direction: starts setting up a track for the mask. A verb,
# a command: to follow a subject. Not the timeline's row (glossary "track"). One word.
tracking-mask-track = Track
# Tip over the button tracking-mask-track. A command. There is room.
tracking-mask-track-tip = Draw a box around what the mask follows
# Name of a row under Track mask while a track for the mask is set up; the small buttons
# tracking-face, tracking-body and tracking-hand follow it, and one of them finds that
# thing in the picture. A verb. About 14 letters.
tracking-find = Find
# Button under Track mask once the mask follows: the mask follows nothing any more. A
# command. Glossary "tracking". Two or three words.
tracking-stop = Stop tracking
