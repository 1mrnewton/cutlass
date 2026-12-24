# The Mask page of the inspector (inspector-page-mask): the masks of the picked clip. A mask is the glossary term "mask", a shape that shows only part of a clip: on a clip's Video tab the masks cut the clip, on its Adjust tab they keep the colour correction inside them.
# A clip has a list of masks, one of them in hand. The page shows that list, a tile for each shape, how the mask in hand joins the ones before it, what a text, brush or pen mask is drawn from, and Mask settings; a brush or pen mask is drawn on the preview.

## Under the shape tiles, while the clip has no mask yet

# A note under the tiles of shapes, on the Video tab. Here "mask" is a verb: to show only
# the part of the clip inside the shape. Glossary "mask", "clip". There is room.
mask-pick-shape = Pick a shape to mask the clip.
# The same note on the Adjust tab, where a mask does not cut the clip but limits its
# colour correction to the shape. The colour work is the colour correction made on that
# tab. There is room.
mask-pick-shape-color = Pick a shape to keep the colour work inside it.

## The list of the clip's masks: small buttons in a row, then the buttons for the one in hand

# A small button for one of the clip's masks; a clip has up to eight in a row, so keep it
# short. $number counts the masks from 1; in English it follows the word with no space.
# $shape is the shape's name, one of mask-shape-split to mask-shape-pen, such as Circle.
# Glossary "mask".
mask-chip = Mask{ $number } { $shape }
# Tip over the + button at the end of that row: puts one more mask on the clip. A command.
# Glossary "mask".
mask-add = Add a mask
# Over the greyed + button, when the clip has eight masks. Glossary "mask", "clip". There
# is room.
mask-full = A clip takes eight masks at most
# A button under the list: the mask in hand changes places with the one before it. A
# command, two short words.
mask-move-up = Move up
# Tip over mask-move-up. The masks are drawn in the order of the list, each joining the
# ones before it. Draw means the app draws it, not the user. Glossary "mask".
mask-move-up-tip = Draw this mask earlier
# A button beside mask-move-up: the mask in hand changes places with the one after it. A
# command, two short words.
mask-move-down = Move down
# Tip over mask-move-down. See mask-move-up-tip. Glossary "mask".
mask-move-down-tip = Draw this mask later
# Tip over the button with a bin: takes the mask in hand off the clip. A command. Glossary
# "mask".
mask-delete = Delete this mask

## The shapes: names under tiles 56 points wide, on one line, so about 10 letters. Each also stands in mask-chip

# A shape, a noun: a straight line across the picture; the clip shows on one side of it.
# Not the command that cuts a clip in two (glossary "split", timeline-split): where the
# language has another word for a picture divided in two, use that.
mask-shape-split = Split
# A shape, a noun: a band across the picture between two straight lines, like a strip of
# film; the clip shows inside the band.
mask-shape-filmstrip = Filmstrip
# A shape, a noun: a circle or an oval.
mask-shape-circle = Circle
# A shape, a noun.
mask-shape-rectangle = Rectangle
# A shape, a noun: one star with five points. English names it in the plural; the singular
# is as good.
mask-shape-stars = Stars
# A shape, a noun.
mask-shape-heart = Heart
# A shape, a noun: the clip shows through the letters of typed words.
mask-shape-text = Text
# A shape named after its tool, a noun: the mask is painted by hand on the preview.
mask-shape-brush = Brush
# A shape named after its tool, a noun: the mask's outline is drawn point by point on the
# preview.
mask-shape-pen = Pen

## How the mask in hand joins the masks before it: a name, then three small buttons

# The name before three small buttons, Add, Subtract and Intersect, which choose how this
# mask joins the ones before it in the list. A noun or a command, one word.
mask-combine = Combine
# Tip over the button Add: the clip shows inside the earlier masks and inside this one as
# well. Glossary "mask". There is room.
mask-add-tip = Keep what this mask covers too
# Tip over the button Subtract: what this mask covers is cut out of what the earlier masks
# show. Glossary "mask". There is room.
mask-subtract-tip = Take what this mask covers away
# Tip over the button Intersect: the clip shows only where this mask and the earlier ones
# overlap. Glossary "mask". There is room.
mask-intersect-tip = Keep only where this mask and those before it meet

## A text mask: the words it spells

# The name before the field with the words a text mask spells. A noun, one short word.
mask-text = Text
# What a screen reader calls that field: the words of the mask. Glossary "mask".
mask-text-field = Mask text

## A brush mask: the buttons in a row over the slider for the brush

# A small button, lit while it is on: the brush adds to the mask. A verb, a command. One
# short word, beside mask-erase, mask-done and mask-clear in one row.
mask-paint = Paint
# Tip over mask-paint: what is painted over on the preview stays visible, the rest of the
# clip is hidden. Glossary "preview".
mask-paint-tip = Paint on the preview to keep
# A small button beside mask-paint, lit while it is on: the brush takes painted strokes
# away again. A verb, a command. One short word.
mask-erase = Erase
# Tip over mask-erase: dragging over the preview wipes the paint off there. A command.
# Glossary "preview".
mask-erase-tip = Rub out on the preview
# A button beside them, there only while the brush is held: puts the brush down. One short
# word.
mask-done = Done
# Tip over mask-done. The handles are the small squares and dots on the preview by which
# the mask is moved, sized and turned.
mask-done-tip = Stop painting and show the handles
# A button at the row's end: takes off everything that was painted. A verb, a command, not
# an adjective. One short word.
mask-clear = Clear
# Tip over mask-clear. A stroke here is one drag of the brush, not the outline of the
# glossary's "stroke".
mask-clear-tip = Take every stroke off
# A slider's name: how wide the brush is, in pixels. The names of rows have room for about
# 14 letters.
mask-brush-size = Brush size

## A pen mask: one button, whose words change

# The button of a pen mask that has no outline yet: starts drawing the mask's edge point
# by point on the preview. A command. Two words.
mask-pen-draw = Draw outline
# The same button once the mask has an outline: starts a new one in its place. A command.
# Two words.
mask-pen-again = Draw again
# The same button while the outline is being drawn: gives the drawing up. A command. Two
# words.
mask-pen-stop = Stop drawing
# Tip over that button, whichever of the three it shows. To close is to join the last
# point to the first, which makes the outline the mask. Glossary "preview". There is room.
mask-pen-tip = Click points on the preview; click the first to close

## Mask settings: a part of the page with its own heading, two buttons on the heading and rows under it

# The heading of the part with the mask's numbers; also what a screen reader calls it, and
# the $section of inspector-show and inspector-hide. Glossary "mask". Two words.
mask-settings = Mask settings
# Tip over the round-arrow button on that heading: puts the mask's place, size, turn and
# soft edge back as they were at first. A command. Glossary "mask".
mask-reset = Reset the mask
# A button on that heading, lit while it is on: swaps what the mask shows and what it
# hides. A verb, a command. One word.
mask-invert = Invert
# Tip over mask-invert. There is room.
mask-invert-tip = Keep what is outside the shape
# A row's name: how far the mask is turned, in degrees. A noun. The names of rows have
# room for about 14 letters. The row above it, Position, is inspector-position.
mask-rotation = Rotation
# A row's name: how wide and how high the mask is, in percent of the clip; its boxes are
# marked W and H. A noun. About 14 letters.
mask-size = Size
# A row's name: how soft the mask's edge is, from 0, a sharp edge, to 100. The usual word
# of video editors for a soft edge of a mask; a noun. About 14 letters.
mask-feather = Feather
# A row's name, for a rectangle mask only: how round its corners are, in percent. The same
# thing as inspector-round, which is for a box behind letters: its words fit here too.
# About 14 letters.
mask-round = Round corners

## On the preview while a mask is drawn: one short line in a dark chip at the picture's top

# On the preview while a pen mask's outline is drawn, once it has points. Before the first
# point the line is viewer-pen-start. To close is to join the outline at its first point.
# Glossary "mask". One line: keep it short.
mask-pen-close = Click the first point to close the mask
# On the preview while the brush of a brush mask paints (mask-paint). What the mask keeps
# is the part of the clip that stays visible. Glossary "mask". One line: keep it short.
mask-paint-hint = Drag to paint what the mask keeps
# On the preview while the brush rubs out (mask-erase). One line: keep it short.
mask-erase-hint = Drag to rub out
