# The inspector's tab for a drawn shape (inspector-tab-shape), such as a rectangle, a circle, a line or an arrow: how it is filled, its outline, its corners, and its shadow, glow, frost and glass. The tab is a list of parts, each with a name, a box that switches it on and rows under it.

## The names of the tab's parts: each stands at the head of its rows, most beside a box to tick; one or two words

# The name of a part of the tab: the color inside the shape. A noun, not a command.
shape-fill = Fill
# The name of a part of the tab: the line drawn round the shape, or the line itself when
# the shape is a line or an arrow. A noun. Use the glossary's word for stroke, as
# inspector-stroke does for letters.
shape-stroke = Stroke
# The name of a part of the tab: draws only a part of the stroke, from one place along the
# outline to another, so that a line can draw itself on. A noun, not a command, and
# nothing to do with shortening a clip (menu-trim-clip).
shape-trim = Trim
# The name of a part of the tab: rounds the shape's corners. Also the name of the first
# row in it: how far each corner is rounded, in pixels. The names of rows have room for
# about 14 letters.
shape-corner-radius = Corner radius
# The name of a part of the tab: a shadow the shape throws on what is behind it. A noun.
shape-shadow = Shadow
# The name of a part of the tab: a soft light round the outside of the shape, which itself
# stays sharp. A noun.
shape-glow = Glow
# The name of a part of the tab: the shape's edge fades out instead of ending sharply.
shape-soft-edge = Soft edge
# The name of a part of the tab: the shape blurs what is behind it, as frosted glass does.
# A noun: the matt look of such glass, not ice or cold weather.
shape-frost = Frost
# The name of a part of the tab: the shape looks like a pane of thick, curved glass that
# bends what is behind it. A noun: the material.
shape-glass = Glass

## The shape's size: a row at the top, among the rows of inspector-transform

# A row's name: the shape's width and height in pixels, each in a box of its own; a line
# has only its length. The names of rows have room for about 14 letters.
shape-size = Size
# Inside the first box of that row, before the number: one letter that stands for width.
# Use the letter your language's drawing programs use. One letter only.
shape-width-letter = W
# Inside the second box of that row, before the number: one letter that stands for height.
# One letter only.
shape-height-letter = H

## Fill: the color inside the shape. Its rows Color and Opacity are inspector-color and inspector-opacity

# A row's name, beside a list: whether the fill is one color or a gradient, a color that
# changes into another. A noun: the kind of fill. Room for about 14 letters.
shape-fill-type = Type
# What a screen reader calls that list. Use the words of shape-fill and shape-fill-type.
shape-fill-type-name = Fill type
# In that list: the shape is filled with one plain color. An adjective for the fill. Not
# the same as shape-stroke-solid, which is an unbroken line. One word.
shape-fill-solid = Solid
# In that list: a gradient whose color changes along a straight line, from one side of the
# shape to the other. An adjective for the gradient. One word.
shape-fill-linear = Linear
# In that list: a gradient whose color changes from the middle of the shape outwards. An
# adjective for the gradient. One word.
shape-fill-radial = Radial
# A row's name, beside a small field with a color: the color a gradient of two colors ends
# in. Room for about 14 letters.
shape-fill-end-color = End color
# A row's name, beside a small field with a color: one of the colors of a gradient that
# has three or more. $number counts them from 1. Use the word of inspector-color.
shape-stop-color = Color { $number }
# A row's name, under such a color: where along the gradient this color stands, in percent
# from its start to its end. A noun. Room for about 14 letters.
shape-stop-position = Position
# A small button under the gradient's colors: gives the gradient one more color. A
# command. Two or three short words.
shape-color-add = Add color
# Over the button shape-color-add, when the mouse rests on it. Opacity is the word of
# inspector-opacity.
shape-color-add-tip = Add a colour to the gradient, with its own opacity
# A small button under each color of a gradient that has more than two: takes that color
# out. A command. Two or three short words.
shape-color-remove = Remove color
# Over the button shape-color-remove, when the mouse rests on it.
shape-color-remove-tip = Take this colour out of the gradient

## Stroke: the line round the shape. Its rows Color and Opacity are inspector-color and inspector-opacity

# A row's name, beside a list: whether the line is unbroken, made of dashes or made of
# dots. A noun. Room for about 14 letters.
shape-stroke-style = Style
# What a screen reader calls that list. Use the words of shape-stroke and
# shape-stroke-style.
shape-stroke-style-name = Stroke style
# In that list: an unbroken line. An adjective for the line. Not the same as
# shape-fill-solid, which is one plain color. One word.
shape-stroke-solid = Solid
# In that list: a line made of short dashes. An adjective for the line. One word.
shape-stroke-dashed = Dashed
# In that list: a line made of dots. An adjective for the line. One word.
shape-stroke-dotted = Dotted
# A row's name: how thick the line is, in pixels. A noun: the thickness of a line, as
# drawing programs say, not how heavy something is. Room for about 14 letters.
shape-stroke-weight = Weight
# A row's name, beside a list: how the two ends of a line that is not closed are finished.
# A noun in the plural: the ends of the line. Room for about 14 letters.
shape-stroke-ends = Ends
# In the list beside shape-stroke-ends: the line stops straight, exactly at its last
# point. An adjective for the ends of the line. One word.
shape-end-flat = Flat
# In the list beside shape-stroke-ends: each end of the line is a half circle. An
# adjective for the ends of the line, not a command. One word.
shape-end-round = Round
# In the list beside shape-stroke-ends: each end is straight and reaches half the line's
# thickness past its last point. An adjective for the ends of the line, not the shape
# called a square. One word.
shape-end-square = Square
# A row's name, beside a list: how the line looks where it turns a corner of the outline.
# A noun in the plural. Room for about 14 letters.
shape-stroke-corners = Corners
# In the list beside shape-stroke-corners: the line meets in a sharp point at each corner.
# An adjective for the corners. One word.
shape-join-pointed = Pointed
# In the list beside shape-stroke-corners: the line goes round each corner in a curve. An
# adjective for the corners, not a command. One word.
shape-join-round = Round
# In the list beside shape-stroke-corners: the point of each corner is cut off straight,
# as a bevel. An adjective for the corners (cut off), not a command. Unlike action-cut,
# which takes clips to the clipboard. One word.
shape-join-cut = Cut

## Trim: the part of the stroke that is drawn

# A row's name: where along the outline the drawn part of the stroke begins, in percent of
# the outline's length. A noun, not a command. Room for about 14 letters.
shape-trim-start = Start
# A row's name: where along the outline the drawn part of the stroke stops, in percent of
# the outline's length. A noun, not a command. Room for about 14 letters.
shape-trim-end = End
# A row's name: moves the drawn part along the outline without changing its length, in
# percent of the outline's length. A noun. Room for about 14 letters.
shape-trim-offset = Offset

## Corner radius: the switch under its first row, and a row for every corner

# A switch: on, every corner has a row of its own and can be rounded by itself. The names
# of switches may be longer than those of rows.
shape-each-corner = Each corner
# A row's name: how far the shape's upper left corner is rounded. Room for about 14
# letters.
shape-corner-top-left = Top left
# A row's name: how far the shape's upper right corner is rounded. Room for about 14
# letters.
shape-corner-top-right = Top right
# A row's name: how far the shape's lower right corner is rounded. Room for about 14
# letters.
shape-corner-bottom-right = Bottom right
# A row's name: how far the shape's lower left corner is rounded. Room for about 14
# letters.
shape-corner-bottom-left = Bottom left
# A row's name: how far the corner at the top of a triangle is rounded. It names that
# corner, as shape-corner-top-left names another. Room for about 14 letters.
shape-corner-top = Top
# A row's name: how far one corner is rounded, for a shape whose corners have no names,
# such as one drawn point by point with the pen. $number counts the corners from 1, in the
# order of the outline. Room for about 14 letters.
shape-corner-number = Corner { $number }

## Shadow, Glow, Soft edge and Frost. Their rows Color, Angle and Opacity are inspector-color, inspector-angle and inspector-opacity

# A row's name: how far the shadow stands from the shape, in pixels. Room for about 14
# letters.
shape-shadow-distance = Distance
# A row's name: how far the glow reaches out from the shape, in pixels. Room for about 14
# letters.
shape-glow-size = Size
# A row's name in the part shape-soft-edge: how wide the fading edge is, in pixels. A
# noun. Room for about 14 letters.
shape-softness = Softness
# A row's name in the part shape-frost: how strongly the shape blurs what is behind it, in
# percent. A noun, not a command. Room for about 14 letters.
shape-frost-blur = Blur

## Glass: its rows

# A row's name: how wide the curved rim of the glass is, in percent; inside it the glass
# is flat. A noun: the rim of the pane. Room for about 14 letters.
shape-glass-edge = Edge
# A row's name: how strongly the curved rim bends the picture behind the glass, as thick
# glass does, in percent. A noun: the amount of bending, not a command. Room for about 14
# letters.
shape-glass-bend = Bend
# A row's name: how bright the light on the rim of the glass is, in percent. A noun, not a
# command. Room for about 14 letters.
shape-glass-shine = Shine
# A row's name: how far the colors come apart at the rim of the glass, as a prism parts
# them, in percent. A noun: the parting of colors. Unlike timeline-split, which cuts a
# clip in two. Room for about 14 letters.
shape-glass-split = Split
# A row's name: the direction the light falls on the glass from, in degrees. A noun: the
# lamp or the sun, not the adjective for pale or not heavy. Room for about 14 letters.
shape-glass-light = Light
