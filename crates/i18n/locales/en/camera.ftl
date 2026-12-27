# A camera's panel in the inspector, the panel at the right, while a camera clip is picked: the move it makes, its lens, its focus, where it stands and which way it is turned.

## The move

# The name of a part of the panel, and of the row in it, beside a list of ready camera
# moves such as a push in. Also what a screen reader calls that list. A noun, the movement
# itself, not a command. Row names have room for about 14 letters.
camera-move = Move
# In that list, and on it while nothing is chosen: the camera makes no move.
camera-move-none = None

## The lens

# The name of a part of the panel, and of the row in it: the lens's focal length in mm,
# from a wide 12 to a long 200. Also the row's name on its chip over inspector-graphs.
# About 14 letters.
camera-lens = Lens

## The focus

# The name of a part of the panel: what the camera draws sharp, and how soft the rest is.
# A noun.
camera-focus = Focus
# A row's name: how soft the camera draws what is nearer or farther than the depth it
# keeps sharp, in percent; at 0 everything is sharp. A noun. Also the row's name on its
# chip over inspector-graphs. About 14 letters.
camera-blur = Blur
# A row's name in the part camera-focus: the depth the camera keeps sharp, in pixels
# toward the viewer. A noun; the word of camera-focus is fine. Also the row's name on its
# chip over inspector-graphs. About 14 letters.
camera-focus-depth = Focus
# A row's name, beside a list: the opening of the lens, whose shape the soft spots of
# light take. Also what a screen reader calls that list. About 14 letters.
camera-iris = Iris
# In the list of camera-iris: an iris with no blades, a circle. An adjective that says
# what shape the iris has, not a verb.
camera-iris-round = Round
# In the list of camera-iris: an iris made of that many straight blades, so the soft spots
# of light have that many corners. $blades is a whole number from 3 to 9.
camera-iris-blades =
    { $blades ->
        [one] { $blades } blade
       *[other] { $blades } blades
    }

## Where the camera stands

# The name of a part of the panel, and of the row in it with the fields X and Y: where the
# camera stands across and up, in pixels. Use the word of inspector-position. Also the
# row's name on its chip over inspector-graphs. About 14 letters.
camera-position = Position
# A row's name: how far the camera stands back from the picture, in pixels; a negative
# number brings it nearer. A noun. Also the row's name on its chip over inspector-graphs.
# About 14 letters.
camera-depth = Depth

## Which way the camera is turned

# The name of a part of the panel, over the rows camera-tilt, camera-pan and camera-roll:
# which way the camera is turned. A noun, not a command.
camera-turn = Turn
# A row's name: how far the camera looks up or down, in degrees. A noun, the word camera
# people use. Also the row's name on its chip over inspector-graphs. About 14 letters.
camera-tilt = Tilt
# A row's name: how far the camera is turned to the left or right, in degrees. A noun, the
# word camera people use. Also the row's name on its chip over inspector-graphs. About 14
# letters.
camera-pan = Pan
# A row's name: how far the camera is turned about the line it looks along, so that the
# horizon leans, in degrees. A noun, the word camera people use. Also the row's name on
# its chip over inspector-graphs. About 14 letters.
camera-roll = Roll
# A switch under those rows: on, the camera turns round a point ahead of it, which stays
# in the middle of the picture, instead of turning on the spot. The names of switches may
# be longer than those of rows.
camera-orbit = Orbit
# A row's name, shown while camera-orbit is on: how far ahead of the camera the point it
# turns round is, in pixels. A noun. About 14 letters.
camera-orbit-distance = Distance
