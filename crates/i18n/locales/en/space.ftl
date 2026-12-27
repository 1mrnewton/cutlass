# The 3D part of the inspector's panel for a picture, a title, a sticker, a shape or a 3D model: the clip stands as a flat card in a room the camera looks into. Where it stands in depth, how it is turned, and the body it has.

## Where the clip stands and how it is turned

# The name of the part, beside a switch that draws the clip in three dimensions. Mostly
# the same in every language.
space-3d = 3D
# A row's name: how far the clip stands toward the viewer, in pixels; a negative number
# puts it farther away. A noun. Use the word of camera-depth. Also the row's name on its
# chip over inspector-graphs. Row names have room for about 14 letters.
space-depth = Depth
# A row's name: how far the clip leans back or forward, turned about the line across its
# middle, in degrees. A noun. The clip itself leans here, where camera-tilt is the camera
# looking up or down; use the word of camera-tilt where it fits both. Also the row's name
# on its chip over inspector-graphs. About 14 letters.
space-tilt = Tilt
# A row's name: how far the clip is turned to the left or right, about the upright line
# through it, in degrees. A noun, not a command. This is one turn of the clip, where
# camera-turn is the heading over a camera's three. Also the row's name on its chip over
# inspector-graphs. About 14 letters.
space-turn = Turn
# A row's name: how far in front of the clip, toward the viewer, the point lies that it
# tilts and turns about, in pixels; a negative number puts the point behind the clip.
# Pivot is the point a thing turns about; for depth use the word of space-depth. About 14
# letters.
space-pivot-depth = Pivot depth
# A switch: on, the clip is not drawn while the camera sees it from behind; off, its back
# shows the picture mirrored. Hide is a command; back is a noun, the clip's rear side. The
# names of switches may be longer than those of rows.
space-hide-back = Hide back
# A switch: on, the clip is seen by a camera of its own, so it looks the same wherever on
# the picture it is put. Own as in "its own".
space-own-camera = Own camera
# A row's name, shown while space-own-camera is on: the lens of that camera, its focal
# length in mm. Use the word of camera-lens. About 14 letters.
space-lens = Lens

## The clip's body: not for a 3D model

# A row's name: how thick the clip is as a slab, in pixels; at 0 it is a flat sheet. A
# noun. The word of inspector-thickness, a line's thickness, is fine where it also fits a
# slab. About 14 letters.
space-thickness = Thickness
# A row's name, beside a small field with a color, shown while the clip has a thickness:
# the color of the slab's sides. A noun, the rim, not a command. About 14 letters.
space-edge = Edge
# A row's name: how far the clip is curled across its width, as a sheet rolled toward a
# tube, in degrees. A noun, not a command. Also the row's name on its chip over
# inspector-graphs. About 14 letters.
space-bend = Bend
# A row's name: how high the wave is that runs across the picture and that the clip rides,
# in pixels; a row of clips rides it as one ribbon. A noun, not a command. Also the row's
# name on its chip over inspector-graphs. About 14 letters.
space-wave = Wave
# A row's name, shown while there is a wave: how long one wave is from crest to crest, in
# pixels. A noun, not a length of time. About 14 letters.
space-wave-length = Length
# A row's name, shown while there is a wave: the point of its cycle at which the wave
# begins, in degrees; changing it makes the wave travel across. A noun, not a command and
# not a time. Also the row's name on its chip over inspector-graphs. About 14 letters.
space-wave-start = Start
