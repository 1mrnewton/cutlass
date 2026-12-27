# The Model part of the inspector's panel for a 3D model, a clip that shows a 3D object from a file: the light it stands in, the animation it plays and its shadow.

## The light

# The name of the part. A noun, the 3D object: use the word inspector-tab-model has for
# it; "3D" may be left out.
model-section = Model
# Over a tile with a lit ball, when the mouse rests on it, and what a screen reader calls
# the tile: a ready way of lighting the model. $name is that light's name, such as Studio
# or Soft. Light is a noun here, the lamps that shine on the model, not "bright" or "not
# heavy".
model-light-tip = { $name } light
# A row's name, beside a round dial: how far the light is turned round the model, in
# degrees. Also what a screen reader calls the dial. Light is a noun, the lamp. Row names
# have room for about 14 letters.
model-light-angle = Light angle
# What a screen reader calls the number field beside that dial. Use the words of
# model-light-angle.
model-light-angle-degrees = Light angle in degrees
# Over the small button at the end of that row, when the mouse rests on it: puts the angle
# back to 0. A command. Use the words of model-light-angle.
model-light-angle-reset = Reset light angle
# A row's name, beside a dial: how far the light is raised or lowered, in degrees. Also
# what a screen reader calls the dial. Light is a noun, the lamp. About 14 letters.
model-light-height = Light height
# What a screen reader calls the number field beside that dial. Use the words of
# model-light-height.
model-light-height-degrees = Light height in degrees
# Over the small button at the end of that row, when the mouse rests on it: puts the
# height back to 0. A command. Use the words of model-light-height.
model-light-height-reset = Reset light height
# In place of the two dials, for a light that shines evenly from all round. Angle and
# height are those of model-light-angle and model-light-height. A whole sentence; there is
# room.
model-light-even = This light is the same from every side, so it has no angle or height.

## The animation

# In place of the animation's rows, when the model's file could not be read. $problem says
# why, as the end of a sentence in English, such as "the file is missing".
model-file-problem = The file cannot be shown: { $problem }.
# In place of the animation's rows, while the file is still being read.
model-reading = Reading the model…
# In place of the animation's rows, for a file with no movement stored in it.
model-no-animation = This model has no animation.
# A row's name, beside a list: which of the movements stored in the model's file plays.
# Also what a screen reader calls that list. A noun. About 14 letters.
model-animation = Animation
# In that list, and on it while nothing is chosen: no animation plays and the model stands
# still.
model-animation-none = None
# A switch under model-animation: on, the animation starts over each time it ends. One or
# two short words.
model-loop = Loop
# Over that switch, when the mouse rests on it. "Off" is the switch turned off: the model
# then stays as the animation left it.
model-loop-tip = Start the animation over when it ends; off, its last pose holds

## The shadow

# A switch: on, the model casts a shadow on the ground it stands on. The names of switches
# may be longer than those of rows.
model-shadow = Ground shadow
# Over that switch, when the mouse rests on it.
model-shadow-tip = A shadow on the ground under the model
