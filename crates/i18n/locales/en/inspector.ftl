# The inspector, the panel at the right: the settings of what is picked.

# The name of the panel's only tab while a transition is picked. One word.
inspector-transition = Transition

## The tabs at the panel's top: they stand side by side, so keep each to one or two short words

# The tab with a clip's picture settings.
inspector-tab-video = Video
# The tab with a clip's sound settings.
inspector-tab-audio = Audio
# The tab with how fast a clip plays. Use the word of menu-speed.
inspector-tab-speed = Speed
# The tab with how a clip moves in, out and while it shows.
inspector-tab-animation = Animation
# The tab with a picture's color and light. Also the name of a section on it. Use the word
# of timeline-lane-adjust.
inspector-tab-adjust = Adjust
# The tab that makes a clip follow something that moves in the picture under it.
inspector-tab-tracking = Tracking
# The tab of a 3D object on the timeline.
inspector-tab-model = 3D model
# The tab with the list of all captions of a lane. Captions are the words spoken, written
# on the picture.
inspector-tab-captions = Captions
# The tab with a title's words and look.
inspector-tab-text = Text
# The tab that makes a voice say the words of a title.
inspector-tab-speech = Text to speech
# The tab that makes a voice sound like another. Also the name of a page.
inspector-tab-voice = Voice changer
# The tab of a sticker: a small picture or animation. Use the word of
# timeline-lane-sticker.
inspector-tab-sticker = Sticker
# The tab of a drawn shape, such as a circle or an arrow.
inspector-tab-shape = Vector image
# The tab of an effect on the timeline. Use the word of timeline-lane-effect.
inspector-tab-effect = Effect
# The tab of a filter, a ready color look, on the timeline. Use the word of
# timeline-lane-filter.
inspector-tab-filter = Filter
# The tab of a camera move. Use the word of library-camera.
inspector-tab-camera = Camera
# The tab of a clip of any other kind. Also a row's name, beside a choice of clips. Use
# the word of menu-clip.
inspector-tab-clip = Clip
# The tab with the cameras of a multi-camera clip. An angle is what one of the cameras
# filmed; see menu-angle.
inspector-tab-angles = Angles
# The tab of a template: a ready edit whose pictures and words can be changed. Use the
# word of dialog-template-name.
inspector-tab-template = Template

## The pages under a tab: up to five stand side by side in the panel, so keep each short

# A page's name: the settings used most. Also the name of a section with the main sound
# settings.
inspector-basic = Basic
# A page's name: takes the background away from behind a person. BG is short for
# background; a short form is fine.
inspector-page-background = Remove BG
# A page's name: shows only the part of a picture inside a shape.
inspector-page-mask = Mask
# A page's name: smooths skin and shapes a face.
inspector-page-retouch = Retouch
# A page's name: ready looks for captions.
inspector-page-presets = Presets
# A page's name: speech bubbles and other plates behind the words.
inspector-page-bubble = Bubble
# A page's name: ready looks for the letters of a title, such as neon.
inspector-page-effects = Effects
# A page's name: hue, saturation and lightness, set for one color at a time. Mostly the
# same in every language.
inspector-page-hsl = HSL
# A page's name: curves that set the light of a picture. Unlike menu-speed, not about
# time.
inspector-page-curves = Curves
# A page's name: round fields that tint the dark, middle and light parts of a picture.
inspector-page-wheels = Color wheel
# A page's name: how a clip comes in at its start. One short word.
inspector-page-in = In
# A page's name: how a clip leaves at its end. One short word.
inspector-page-out = Out
# A page's name: a movement that repeats while a clip shows. One short word.
inspector-page-loop = Loop
# A page's name: a movement for the start and the end in one. One short word.
inspector-page-combo = Combo

## Over the panel's rows, and on several of its pages

# Over a greyed row, when the mouse rests on it: the row does nothing yet. Start with the
# word of menu-later.
inspector-later = Later: Cutlass has no edit for this yet
# In place of the animations of a clip that can have none yet.
inspector-animations-later = Animations comes later. Cutlass has no edit for it yet.
# At the top of the panel. The row is the clip's lane on the timeline, locked against
# changes; see common-lock.
inspector-locked = This clip's row is locked.
# What a screen reader calls the small arrow that opens a part of the panel. $section is
# the part's name, such as Stroke.
inspector-show = Show { $section }
# What a screen reader calls the small arrow that closes a part of the panel. $section is
# the part's name, such as Stroke.
inspector-hide = Hide { $section }
# Over the button that puts a part of the panel back as it was at first. $section is the
# part's name, such as Position & Size.
inspector-reset = Reset { $section }
# A button: gives every clip of the row what this clip has. A command.
inspector-apply-all = Apply to all
# A button: keeps this look, to use it again later. A command.
inspector-save-preset = Save as preset
# A row's name: beside it stands the name of a transition, or of the file with a color
# table. The names of rows have room for about 14 letters.
inspector-name = Name
# A row's name: how long a transition or an animation lasts.
inspector-duration = Duration
# A row's name: how fast a voice speaks, a title types itself or an animation moves.
inspector-speed = Speed
# A row's name: how strongly a color correction or a glow works.
inspector-intensity = Intensity
# A row's name: how strongly the picture is steadied or cleaned; one level is chosen from
# a list.
inspector-level = Level
# While the app works on the clip. $percent is a number such as 42.5. Write the percent
# sign as your language does.
inspector-processing = Processing { $percent }%
# The first tile of a page of looks: takes the look off. One word.
inspector-none-tile = None

## A transition between two clips

# Over the button that gives the transition its first length again.
inspector-transition-reset = Reset the duration
# Over inspector-apply-all, for a transition. A cut is where two clips meet.
inspector-transition-all = Put this transition on every other cut of the track

## Where a clip is, and how large

# The name of a part of the panel.
inspector-position-size = Position & Size
# The name of the same part, for a caption or a shape: its size, place and turn.
inspector-transform = Transform
# A row's name: how large the clip shows, in percent.
inspector-scale = Scale
# A row's name: the width alone, in percent.
inspector-scale-x = Scale X
# A row's name: the height alone, in percent.
inspector-scale-y = Scale Y
# A switch: the width and the height grow together. The names of switches may be longer
# than those of rows.
inspector-uniform-scale = Uniform scale
# A row's name: how far the clip stands from the middle.
inspector-position = Position
# A row's name: how far the clip is turned, in degrees.
inspector-rotate = Rotate
# The same row for a title: turned flat, as a sheet on a table, unlike the turns in 3D.
inspector-plane-rotation = Plane rotation
# A row's name: how much a clip that is moved across the picture smears. Use the words of
# refusal messages for it, if they name it.
inspector-move-blur = Move blur
# Over a small button: puts the clip, or the lines of a title, at the left.
inspector-align-left = Align left
# Over a small button: puts the clip, or the lines of a title, in the middle between left
# and right.
inspector-align-center = Align center
# Over a small button: puts the clip, or the lines of a title, at the right.
inspector-align-right = Align right
# Over a small button: puts the clip at the picture's top.
inspector-align-top = Align top
# Over a small button: puts the clip in the middle between top and bottom. Unlike
# inspector-align-center.
inspector-align-middle = Align middle
# Over a small button: puts the clip at the picture's bottom.
inspector-align-bottom = Align bottom
# A switch: shows a title mirrored, its top at the bottom.
inspector-flip = Flip upside down
# The name of a part of the panel: how a clip mixes with the picture under it.
inspector-blend = Blend
# A row's name: the way of mixing, chosen from a list.
inspector-blend-mode = Mode
# A row's name: how much a clip, a box or a shadow covers what is behind it, in percent.
inspector-opacity = Opacity
# The name of a part of the panel: what fills the picture beside a clip that is too narrow
# or too low for it.
inspector-canvas = Canvas
# Over inspector-apply-all, for the canvas. The row is a lane of the timeline.
inspector-canvas-all = Give every movie clip on this row this canvas
# A row's name, beside a small field with a color.
inspector-color = Color

## Better pictures: each is a switch that starts work on the clip

# A switch: steadies a shaky video.
inspector-stabilize = Stabilize
# How strongly: the level that suits most videos.
inspector-stable-recommended = Recommended
# How strongly: the level that cuts the least off the picture's edges.
inspector-stable-minimum = Minimum cut
# How strongly: the steadiest level.
inspector-stable-most = Most stable
# A switch: makes the picture sharper and larger.
inspector-enhance = Enhance quality
# A switch: takes the grain out of a dark or old picture.
inspector-denoise = Reduce image noise
# How strongly the grain is taken out: a little.
inspector-denoise-weak = Weak
# How strongly the grain is taken out: a lot.
inspector-denoise-strong = Strong
# A switch: evens out light that jumps from picture to picture.
inspector-deflicker = Remove flicker
# Under that switch. Bands are the dark stripes that lamps leave in a video.
inspector-deflicker-note = Evens out brightness that pulses from frame to frame. Bands that roll across the picture stay.
# A switch: adds pictures between those of a video, so that it moves more smoothly. Use
# the words the refusal messages have for it.
inspector-optical-flow = Optical flow
# How many pictures a second, such as 60. fps is the short form of frames per second.
inspector-fps = { $rate } fps
# Over inspector-apply-all, for the smoother movement.
inspector-optical-flow-all = Fill every video clip to this frame rate

## Sound

# On the page of sound settings, when the clip is a photo.
inspector-photo-no-sound = A photo has no sound.
# On the page of speed settings, when the clip is a photo.
inspector-photo-no-speed = A photo has no speed.
# A row's name: how loud, in decibels.
inspector-volume = Volume
# A row's name: how many seconds the sound takes to grow from silence.
inspector-fade-in = Fade in
# A row's name: how many seconds the sound takes to fall to silence.
inspector-fade-out = Fade out

## The names of movements, on small tiles (64 points wide, about 10 letters)

# In the empty search field over the movements.
inspector-animations-search = Search animations
# The first tile: no movement. One word.
inspector-animation-none = None
# A clip grows visible out of nothing.
inspector-motion-fade-in = Fade in
# A clip grows invisible.
inspector-motion-fade-out = Fade out
# A title or sticker grows visible, or invisible.
inspector-motion-fade = Fade
# A clip glides upwards.
inspector-motion-slide-up = Slide up
# A clip glides downwards.
inspector-motion-slide-down = Slide down
# A clip glides to the left.
inspector-motion-slide-left = Slide left
# A clip glides to the right.
inspector-motion-slide-right = Slide right
# A title glides in or out from the side.
inspector-motion-slide = Slide
# A clip grows larger as it comes in.
inspector-motion-zoom-in = Zoom in
# A clip grows smaller as it leaves.
inspector-motion-zoom-out = Zoom out
# A clip springs up quickly, a little too large at first.
inspector-motion-pop = Pop
# A clip turns round and round.
inspector-motion-spin = Spin
# A clip is uncovered, or covered, from one side to the other.
inspector-motion-wipe = Wipe
# A clip starts blurred and grows sharp.
inspector-motion-blur-in = Blur in
# A clip grows blurred as it leaves.
inspector-motion-blur-out = Blur out
# A title starts or ends blurred.
inspector-motion-blur = Blur
# A clip comes up a little as it shows.
inspector-motion-rise = Rise
# A title falls into its place.
inspector-motion-drop = Drop
# A clip sinks away as it leaves.
inspector-motion-fall = Fall
# A clip turns over as a card does.
inspector-motion-flip = Flip
# A clip grows small until it is gone.
inspector-motion-shrink = Shrink
# The letters of a title come one after another, as if typed.
inspector-motion-type-on = Type on
# The letters of a title go one after another.
inspector-motion-type-off = Type off
# A clip hops up and down, as a ball does.
inspector-motion-bounce = Bounce
# A title opens as a folded sheet does.
inspector-motion-unfold = Unfold
# A clip trembles without stopping.
inspector-motion-shake = Shake
# A clip grows and shrinks, as a heart beats.
inspector-motion-pulse = Pulse
# A clip moves softly up and down, as on water.
inspector-motion-float = Float
# A clip wanders slowly to the side.
inspector-motion-drift = Drift
# A clip blinks irregularly, as a bad lamp does.
inspector-motion-flicker = Flicker
# A clip rocks from side to side, as a pendulum does.
inspector-motion-swing = Swing
# A clip grows and shrinks very slowly.
inspector-motion-breathe = Breathe

## Keyframes: the points in time at which a setting has a value of its own

# Over a small arrow: goes to the keyframe before. Use the word of timeline-key.
inspector-key-previous = Previous keyframe
# Over the small diamond, on a keyframe.
inspector-key-remove = Remove keyframe
# Over the small diamond, where there is no keyframe.
inspector-key-add = Add keyframe
# Over a small arrow: goes to the keyframe after.
inspector-key-next = Next keyframe
# Over a row of small curves: how a setting speeds up and slows down between two
# keyframes.
inspector-graphs = Graphs
# The first of those curves: an even movement. One word.
inspector-graph-none = None
# Over a button that chooses the setting the curves are for. To ease is to let it start
# and stop softly. $setting is a row's name, such as Position.
inspector-ease = Ease { $setting }

## Color

# Over inspector-apply-all, for the color settings. The row is a lane of the timeline.
inspector-grade-all = Give every clip on this row this clip's colour, in place of its own
# Over inspector-save-preset, for the color settings.
inspector-grade-save = Keep this clip's colour for every project
# Over the color looks the user has kept.
inspector-grade-saved = Your presets
# Over one of those looks.
inspector-grade-saved-tip = Give this clip the preset's colour. Right-click to delete it
# A switch: corrects a picture's color by itself.
inspector-correction = Color correction
# Under that switch. A color cast is a tint over the whole picture, exposure how light it
# is.
inspector-correction-note = Correct the colour cast and exposure for you.
# The name of a part of the panel: evens out the light and color once.
inspector-auto-adjust = Auto adjust
# The button in that part. A command, one word.
inspector-apply = Apply
# Over that button.
inspector-auto-adjust-tip = Even out exposure, contrast and colour cast
# The name of a part of the panel: gives a clip the colors of another. Use the words the
# refusal messages have for it.
inspector-match = Color match
# Under that name.
inspector-match-note = Pick a clip to match, or import an image.
# In the list of clips, before one is chosen.
inspector-match-pick = Match to…
# Over that list, when there is no other clip.
inspector-match-none = Add another picture clip to match
# What a screen reader calls the button with a plus.
inspector-match-import = Import an image
# The name of a part of the panel: a color table from a file. LUT is the name of such
# tables; mostly the same in every language.
inspector-lut = LUT
# Where the table's name would be: none is chosen.
inspector-lut-none = None
# A button: opens a window to choose a file. .cube is the ending of such files and stays.
inspector-lut-choose = Choose .cube…
# A box to tick: the table leaves the color of skin alone.
inspector-lut-skin = Protect skin tone
# Under that box.
inspector-lut-skin-note = Keep skin tones natural under the LUT.
# A heading over rows about color, such as Saturation.
inspector-adjust-color = Color
# A heading over rows about light, such as Contrast.
inspector-adjust-lightness = Lightness
# A heading over rows such as Sharpen and Grain.
inspector-adjust-effects = Effects

## Effects and filters

# A row's name: how strongly an effect or a filter works.
inspector-amount = Amount
# A row's name: the color temperature, from cold blue to warm yellow. A short form is
# fine.
inspector-temperature = Temp
# In place of an effect's rows.
inspector-effect-plain = This effect has no settings of its own.
# A switch: the effect runs over the whole length of the clip.
inspector-effect-fit = Fit to clip
# In the empty field for the name of an effect to keep.
inspector-effect-name = Preset name
# Over inspector-save-preset, for an effect. Yours is the page library-yours; use its
# word.
inspector-effect-save = Keep this effect, as set now, in Yours on the effects shelf
# The same when the clip has several effects. $count is a whole number, 2 or more. Yours
# is the page library-yours; use its word.
inspector-effect-save-many = Keep the { $count } effects on this clip, as set now, as one effect in Yours

## The words of a title, and its letters

# Over a field with the words of one of the titles inside a compound clip. $number counts
# them from 1.
inspector-compound-text = Text { $number }
# What a screen reader calls the field with a title's words.
inspector-words-field = Text
# Over inspector-save-preset, for a title. Preset style is inspector-preset-style; use its
# words.
inspector-text-save = Keep this look in Preset style for every project
# Over a row of ways to mark the word being spoken.
inspector-word-styles = Word styles
# The first of those ways: no word is marked. One short word.
inspector-word-plain = Plain
# A row's name.
inspector-size = Font size
# A row's name: large or small letters. In a language without them, name it as it is for
# English words.
inspector-case = Case
# Over a button: makes every letter a capital.
inspector-case-upper = Upper case
# Over a button: makes every letter small.
inspector-case-lower = Lower case
# Over a button: makes the first letter of every word a capital.
inspector-case-title = Title case
# A row's name: how wide a line of words may grow before it breaks, in pixels.
inspector-line-width = Line width
# A row's name, beside the buttons for bold, underlined and slanted letters.
inspector-pattern = Pattern
# Over a button: thicker letters.
inspector-bold = Bold
# Over a button: a line under the letters.
inspector-underline = Underline
# Over a button: slanted letters.
inspector-italic = Italic
# Over the same button while some letters are selected.
inspector-bold-selected = Bold the selected letters
# Over the same button while some letters are selected.
inspector-underline-selected = Underline the selected letters
# Over the same button while some letters are selected.
inspector-italic-selected = Italic the selected letters
# A row's name: how far the letters lean, in degrees.
inspector-slant = Slant
# A switch: letters whose color changes from one end to the other. Use the word of
# refusal-gradient.
inspector-gradient = Gradient
# A row's name: the first color.
inspector-gradient-start = Start
# A row's name: the last color.
inspector-gradient-end = End
# A switch: the color changes from the middle outwards.
inspector-gradient-radial = Radial
# A row's name: a direction in degrees. Unlike menu-angle, no camera.
inspector-angle = Angle
# A switch: every digit is equally wide, so that a counter does not shift.
inspector-even-digits = Even-width digits
# A row's name: special forms of letters a font has.
inspector-features = Features
# Over that row's field. OpenType is a name; tag=1 and tag=0 show what to type, tag
# standing for a feature's four letters: keep both as they are.
inspector-features-tip = OpenType features, each tag=1 to turn on or tag=0 to turn off
# A row's name.
inspector-font = Font
# The font of the computer itself, while no other is chosen.
inspector-font-system = System
# $font is a font this computer does not have.
inspector-font-missing = { $font } (missing)
# In the empty search field of the list of fonts.
inspector-font-search = Search fonts
# The first row of that list: opens a window to choose a file.
inspector-font-add = Add font file…
# In that list, when nothing fits what was typed.
inspector-font-unfound = No font has that name
# A row's name: the room between two letters.
inspector-letter-spacing = Character
# A row's name: the room between two lines.
inspector-line-spacing = Line spacing
# A row's name, beside the buttons for left, center and right.
inspector-alignment = Alignment
# Over a button: the words run downwards and start at the top.
inspector-vertical-top = Vertical text, top
# Over a button: the words run downwards, in the middle.
inspector-vertical-middle = Vertical text, middle
# Over a button: the words run downwards and end at the bottom.
inspector-vertical-bottom = Vertical text, bottom
# Over a row of ready looks for the letters.
inspector-preset-style = Preset style
# The name of a part of the panel: a line around the letters.
inspector-stroke = Stroke
# A row's name: how thick that line is.
inspector-thickness = Thickness
# The name of a part of the panel: a box behind the letters.
inspector-background = Background
# Over a tile: one box behind all lines.
inspector-box-one = One box
# Over a tile: every line has its own box.
inspector-box-lines = A box for each line
# A row's name: how round the box's corners are, in percent.
inspector-round = Round corners
# A row's name: how much room the box has above and under the letters.
inspector-height = Height
# A row's name: how much room the box has beside the letters.
inspector-width = Width
# A row's name: how far a box or a glow is moved to the side. X is the direction across.
inspector-offset-x = X-offset
# A row's name: how far a box or a glow is moved up or down. Y is the direction up and
# down.
inspector-offset-y = Y-offset
# The name of a part of the panel: light around the letters.
inspector-glow = Glow
# Over a tile: light in rays.
inspector-glow-rays = Rays
# Over a tile: soft light.
inspector-glow-soft = Soft
# A row's name: how far the light reaches. Unlike menu-range, not a length of time.
inspector-glow-range = Range
# A switch: the light is as strong around thin letters as around thick ones.
inspector-glow-even = Even on thin letters
# The name of a part of the panel: a shadow behind the letters.
inspector-shadow = Shadow
# A row's name: how soft the shadow's edge is.
inspector-shadow-blur = Bluriness
# A row's name: how far the shadow stands from the letters.
inspector-shadow-distance = Distance
# The name of a part of the panel: the line of words is bent. Unlike
# inspector-page-curves.
inspector-curve = Curve
# Over a tile: bent as a bow.
inspector-curve-arc = Arc
# A row's name: how far the line is bent, in degrees.
inspector-curve-strength = Strength
# A switch: the words run once all round a circle.
inspector-curve-circle = Fit to circle
# A row's name: how large that circle is.
inspector-curve-radius = Radius
# In the box beside Radius, 60 points wide: the size the words need by themselves. One
# short word.
inspector-curve-own = Own
# The name of a part of the panel: the words appear as if typed.
inspector-typing = Typing
# In the box beside Speed, 60 points wide: as fast as it takes to fill the whole clip. One
# short word.
inspector-typing-clip = Clip
# A row's name: how long it takes until the typing starts.
inspector-typing-delay = Delay
# A switch: shows the upright line that stands where the next letter comes.
inspector-caret = Caret
# A row's name: that line's color.
inspector-caret-color = Caret color
# A row's name: how often that line blinks.
inspector-caret-blink = Blink
# In the box beside Blink, 60 points wide: it does not blink. One short word.
inspector-caret-steady = Steady

## The list of captions

# A box to tick: changes go to every caption of the row.
inspector-captions-all = Apply to all main captions
# Over that box. The row is a lane of the timeline.
inspector-captions-all-tip = A change to the look or place styles every caption on this row
# In the empty search field over the list. There is little room.
inspector-captions-search = Search
# Over a button with a question mark. Search, Replace, Re-run and Translate are the field
# and the buttons beside it: use the words of inspector-captions-search, common-replace,
# inspector-captions-rerun and inspector-captions-translate.
inspector-captions-help = Search shows the captions that say it. Replace swaps what the search finds in every caption, as one undo step. Re-run hears the clip a caption was heard from again and keeps its look; on a translated lane it translates the new words too. Translate puts the captions, in another language, on a new lane with the same times and look, using the assistant's model. Click a line to type over it; + adds a caption after it.
# Over the button common-replace.
inspector-captions-replace-tip = Find and replace across every caption
# A small button: writes the caption down from the sound once more. A command.
inspector-captions-rerun = Re-run
# Over that button.
inspector-captions-rerun-tip = Hear this caption's clip again, keeping its look
# Over that button while it is greyed.
inspector-captions-rerun-none = This caption was not heard from a clip on the timeline
# A small button. A command, one word.
inspector-captions-translate = Translate
# Over that button. The model is the language model the user has chosen for the assistant.
inspector-captions-translate-tip = Translate these captions onto a new lane with the assistant's model
# In place of the list.
inspector-captions-off-row = This clip is not on a caption row.
# In place of the list, when nothing fits the search.
inspector-captions-none = No caption says that.
# Over the bin beside a caption.
inspector-caption-delete = Delete this caption
# Over the plus beside a caption.
inspector-caption-add = Add a caption after this one
# What a screen reader calls a caption's field. $number counts them from 1.
inspector-caption = Caption { $number }
# A choice of two: translate every caption of the lane. $count is a whole number.
inspector-translate-all =
    { $count ->
        [one] All { $count } caption
       *[other] All { $count } captions
    }
# The other choice: only the selected captions. $count is how many there are, 0 too.
inspector-translate-selected = Selected { $count }
# Over that choice while it is greyed.
inspector-translate-selected-tip = Select captions on this lane to translate only those
# On the button that starts, while no language is chosen.
inspector-translate-choose = Choose a language
# On the button that starts. $language is a language's name in English, such as German.
inspector-translate-into = Translate into { $language }
# Over that button while it is greyed: the app does one job at a time.
inspector-translate-busy = Another job is running
# Over that button while it is greyed: the list of languages is above it.
inspector-translate-above = Choose a language above
# In the empty field for the new words.
inspector-replace-with = Replace with
# The button beside that field. A command.
inspector-replace-all = Replace all
# After that button. $count is how many places were found and changed, a whole number.
inspector-replaced =
    { $count ->
        [one] Replaced { $count } match
       *[other] Replaced { $count } matches
    }
# Over a field with one page or line of a caption. $number counts them from 1; a plain
# number is fine, as in "Paragraph 2".
inspector-paragraph = The { $number } paragraph
# What a screen reader calls that field.
inspector-paragraph-field = Paragraph { $number }
# The name of a part that opens: every word of the caption with its time.
inspector-words = Words
# A row's name: how much later each word comes in than the one before, in milliseconds.
inspector-stagger = Stagger
# A row's name: the color of the marked word. Not about how somebody speaks.
inspector-accent = Accent
# Over the button that takes the chosen color back.
inspector-accent-reset = Use the style's own colour
# Over the star beside a word that is marked as an important one.
inspector-word-keyword-off = Take the keyword mark off
# Over the star beside a word. It then always looks as the word being spoken does.
inspector-word-keyword-on = Mark as a keyword, drawn in the spoken look
# Over the plus beside a word: makes one of two.
inspector-word-join = Join with the next word
# Over a button beside the first word of a line.
inspector-line-join = Join this line to the one before
# Over the same button beside any other word.
inspector-line-new = Start a new line here
# What a screen reader calls a word's field. $seconds is when it is spoken, such as 2.45.
# s is the sign of the second.
inspector-word-at = Word at { $seconds } s

## A voice that says the words

# In place of the settings, when a title is empty.
inspector-speech-none = This clip has no words to say.
# At the top. The rows are lanes of the timeline.
inspector-speech-captions = Says every caption on this list, each from its own start, on audio rows under them.
# At the top, for a title.
inspector-speech-title = Says this clip's words from its start, on an audio row under it.
# A row's name, beside a list of voices.
inspector-voice = Voice
# One of those voices. $name is its name, such as Heart. The voice is a woman's and speaks
# American English.
inspector-voice-american-female = { $name } · American female
# The voice is a man's and speaks American English. $name is its name.
inspector-voice-american-male = { $name } · American male
# The voice is a woman's and speaks British English. $name is its name.
inspector-voice-british-female = { $name } · British female
# The voice is a man's and speaks British English. $name is its name.
inspector-voice-british-male = { $name } · British male
# A small button: plays the voice. A command, or "Listen".
inspector-voice-preview = Preview
# Over that button.
inspector-voice-preview-tip = Hear a few words in this voice
# The button that makes the voice speak. $count is how many captions it will say; with
# just one the number is left out. A command.
inspector-speech-generate =
    { $count ->
        [one] Generate
       *[other] Generate { $count } lines
    }
# Over that button.
inspector-speech-generate-tip = Make the speech on this computer and place it on the timeline
# Under that button. The voice model is the file the app needs to speak; see
# dialog-voice-model.
inspector-speech-download = The voice model downloads the first time (about 340 MB). It runs on this computer.

## The pages of ready looks

# The first of a row of small buttons: shows the looks of every kind. Also the heading
# over them. One word.
inspector-look-all = All
# In place of the looks, when nothing fits the search.
inspector-look-none = Nothing matches
# In the empty search field over the looks for captions.
inspector-look-search-captions = Search caption presets
# In the empty search field over the looks for letters.
inspector-look-search-text = Search text effects

## AI remove: takes a thing out of a video clip and fills the place where it was

# The name of a part of the panel, with a box that switches it on: the user clicks a thing
# on the preview, and the app takes it out of the whole clip and fills the place where it
# was. AI is the short form of artificial intelligence; remove is the verb, used as the
# tool's name. Keep it short.
inspector-erase = AI remove
# Under that name, while the user is choosing the thing to take out. The preview is the
# picture of the film. Shift is a key of the keyboard: name it as timeline-key-tip does.
# To take a part back is to leave it in the picture after all. There is room.
inspector-erase-picking = Click what to remove on the preview a few times, across all of it: one click can find only the part under it. Shift-click to take a part back.
# Under that name. The selection model is the file the app needs to find a whole thing
# from a click; it has to be downloaded first. The machine is this computer.
inspector-erase-no-model = The selection model is not on this machine yet.
# A row's name: how far the area that is taken out reaches beyond the thing's edge, from 0
# to 100. A verb: to make larger. The names of rows have room for about 14 letters.
inspector-erase-grow = Grow
# A row's name, before the buttons inspector-erase-select-object and
# inspector-erase-clear. A verb: to choose the thing to take out. Room for about 14
# letters.
inspector-erase-select = Select
# A small button in that row: starts choosing a thing by clicks on the preview. A command.
# An object is anything in the picture, such as a person, a car or a sign.
inspector-erase-select-object = Select object
# The small button in its place while the user is choosing: ends the choosing and keeps
# what was chosen. Use the word of common-done.
inspector-erase-done = Done
# Over inspector-erase-select-object while it is greyed. Unlocked: on a track that is not
# locked against changes; see common-lock.
inspector-erase-select-tip = Put the playhead on an unlocked video clip.
# A small button in that row: takes away everything that was chosen, so that nothing is
# removed from the clip any more. A command, one word. Unlike project-clear, a verb.
inspector-erase-clear = Clear
# Under the name, while the app fills the clip where the thing was. $percent is a whole
# number from 0 to 100. Write the percent sign as your language does.
inspector-erase-progress = Removing { $percent }%
# The same, once the app can tell how long the work still takes. $percent is a whole
# number from 0 to 100, $time a wait such as "40 s" or "3 min". Write the percent sign as
# your language does.
inspector-erase-progress-left = Removing { $percent }%, about { $time } left
# Under the name, when a thing is chosen and the clip is not filled yet. Use the word of
# inspector-erase-select-object for the object.
inspector-erase-waiting = The clip shows as it was until the object is removed.
# The small button under that line: starts the work. A command.
inspector-erase-now = Remove now
# Under the name, while the files the app needs for this are fetched from the internet.
# $percent is a whole number from 0 to 100. Write the percent sign as your language does.
inspector-erase-downloading = Downloading the models { $percent }%
# Over the greyed button common-download: the app does one job at a time.
inspector-erase-wait = Wait for the job that is running.

## Relight: puts new light on a video clip

# The name of a part of the panel, with a box that switches it on: lights the clip again,
# with lamps that were not there when it was filmed. Use the word of refusal-relight.
inspector-relight = Relight
# Under that name, while the app works out how far each thing in the picture is from the
# camera, which the light needs. $percent is a number such as 42.5. Write the percent sign
# as your language does.
inspector-relight-reading = Reading depth { $percent }%
# The first of four small buttons side by side, each showing one group of lights: lights
# for a face or a person. An adjective. One word.
inspector-relight-facial = Facial
# The second of those buttons: colored light over the whole scene. An adjective. One word.
inspector-relight-ambient = Ambient
# The third of those buttons: lights that move or change while the clip plays. An
# adjective. One word.
inspector-relight-creative = Creative
# The fourth of those buttons, and the name of the one tile it shows: a single light whose
# color and direction the user sets. An adjective. One word of about 10 letters: it also
# stands in small letters on the tile.
inspector-relight-custom = Custom
# A row's name: how strongly the light works, in percent. A noun. The names of rows have
# room for about 14 letters.
inspector-relight-strength = Strength

## Track matte: a clip shows only inside the picture of another clip

# The name of a part of the panel, with a box that switches it on: the clip shows only
# where another clip of the timeline has its picture. Track is a noun here, the row of the
# timeline, not the verb to follow; for matte use the word of refusal-matte. Video editors
# mostly have a fixed name for this: use it.
inspector-matte = Track matte
# Under that name, while it is switched off: what it does. A command.
inspector-matte-note = Show this clip only inside another clip on the timeline.
# A row's name, before a list of clips: this clip shows only inside the picture of the one
# chosen there. A preposition, read as "inside" and then the clip's name. Also what a
# screen reader calls that list. The names of rows have room for about 14 letters.
inspector-matte-inside = Inside
# A row's name, before the list of inspector-matte-alpha and inspector-matte-luma: what of
# the other clip decides which parts of this clip are kept, that is, stay to be seen. Also
# what a screen reader calls that list. Room for about 14 letters.
inspector-matte-keep-by = Keep by
# A choice in that list: this clip is kept where the other clip covers the picture, that
# is, where it is not see-through. Alpha is the technical name of a picture's coverage;
# mostly the same in every language.
inspector-matte-alpha = Alpha
# The other choice in that list: this clip is kept where the other clip is bright, and cut
# where it is dark. Luma is the technical name of a picture's brightness; mostly the same
# in every language.
inspector-matte-luma = Luma
# A switch: turns the matte round, so that this clip shows where it was cut and is cut
# where it showed. A command, a verb.
inspector-matte-invert = Invert

## A clip's rounded corners and the line around it: rows of the part inspector-position-size

# A row's name: how far the corners of a video, photo or compound clip are rounded, in
# pixels. A noun in the plural. The names of rows have room for about 14 letters.
inspector-edge-corners = Corners
# A row's name: how wide the line around the clip is, in pixels; at 0 there is none. A
# noun. Room for about 14 letters.
inspector-edge-border = Border
# A row's name, beside a small field with a color: the color of that line. Use the word of
# inspector-edge-border. Room for about 14 letters.
inspector-edge-border-color = Border color

## Frameless: a compound clip drawn without the edges of its own canvas

# The name of a part of the panel, with a box that switches it on, shown for a compound
# clip only: its clips are drawn straight onto the picture and are not cut off at the
# edges of the compound clip's own canvas. An adjective. Use the word of
# refusal-frameless-compound.
inspector-frameless = Frameless
# Under that name: what the switch does, as a command. "Its" is the compound clip's each
# time. Cut means cut off, where the picture ends, not a cut in time. In 3D: when the
# compound clip is turned in space. There is room.
inspector-frameless-note = Draw its clips straight onto the canvas: nothing is cut at its edge, and in 3D its clips keep their depth and turn with it.

## The drawn backgrounds, in the part inspector-canvas

# The first of two choices side by side at the top of the part inspector-canvas: one plain
# color fills the picture behind the clip. A noun. One word; use the word of
# inspector-color.
inspector-backdrop-color = Color
# The other of those two choices: a ready drawn background, such as a gradient or a
# pattern, fills the picture behind the clip. A noun in the plural. One word.
inspector-backdrop-designs = Designs

## Sound: Normalize loudness and Fill channel, two parts of the page of sound settings

# The name of a part of the panel, beside a box to tick that turns it on: makes the clip
# as loud as a chosen level. A command. Glossary term "loudness". Use the words of
# timeline-normalize.
inspector-sound-normalize = Normalize loudness
# Note under inspector-sound-normalize. Glossary terms "clip" and "loudness". There is
# room.
inspector-sound-normalize-note = Bring the clip, or every selected clip, to one loudness.
# A small round button, one of three side by side: the loudness that suits videos on the
# internet. -14 is that loudness in LUFS and stays as it is. Keep the word short, about 10
# letters.
inspector-sound-target-online = Online -14
# A small round button, one of three side by side: the loudness that suits a podcast. -16
# is that loudness in LUFS and stays as it is. Keep the word short, about 10 letters.
inspector-sound-target-podcast = Podcast -16
# A small round button, one of three side by side: the loudness that television and radio
# ask for. -23 is that loudness in LUFS and stays as it is. Keep the word short, about 10
# letters.
inspector-sound-target-broadcast = Broadcast -23
# Tip over one of those three buttons. $target is the loudness, a number below zero such
# as -14. LUFS is the unit of loudness and stays as it is.
inspector-sound-lufs = { $target } LUFS
# Note in that part while the app listens to the clip to find how loud it is. Glossary
# term "loudness". Keep the … at the end.
inspector-sound-measuring = Measuring the loudness…
# Note in that part once the clip is measured. $gain is how much louder or softer the clip
# is made, with its sign and one decimal, such as +2.5 or -3.1. $target is the loudness it
# then has, such as -14. dB and LUFS are units and stay as they are. There is room.
inspector-sound-measured = Measured and set: { $gain } dB brings it to { $target } LUFS.
# The name of a part of the panel, beside a box to tick that turns it on: a sound recorded
# on the left or the right side only is played on both. Fill is a verb here, a command:
# one channel fills the other. A channel is one of the two sides of stereo sound.
inspector-sound-fill = Fill channel
# Note under inspector-sound-fill. A command. There is room.
inspector-sound-fill-note = Play a sound heard in one ear in both.
# A small round button, one of two side by side: the left channel plays on both sides.
# Left is the side, a noun. Keep it short, about 14 letters.
inspector-sound-fill-left = Left to both
# A small round button, one of two side by side: the right channel plays on both sides.
# Right is the side, a noun, not "correct". Keep it short, about 14 letters.
inspector-sound-fill-right = Right to both

## The Voice changer (inspector-tab-voice): makes the voice of a clip sound like another

# A page's name, one of two side by side under the tab inspector-tab-voice: ways to change
# how a voice sounds, such as an echo or a telephone. Filter here is about sound, not the
# color look of glossary term "filter". About 16 letters.
inspector-sound-voice-filters = Voice filters
# A page's name, the other of the two: voices of figures, such as a robot or a chipmunk. A
# character is a figure, not a letter. About 16 letters.
inspector-sound-voice-characters = Voice characters
# Note in place of the voices while no clip that fits is picked. A lane is a track of the
# timeline (glossary term "track"); locked as in common-lock. There is room.
inspector-sound-voice-pick = Pick a clip with sound, on a lane that is not locked, to change its voice.
# Note in place of the voices while a compound clip is picked. Glossary term "compound
# clip". There is room.
inspector-sound-voice-compound = A compound clip's voice is changed on the clips inside it: open it and pick one.
# A box to tick over the voices, and what a screen reader calls it: while ticked, a voice
# that is picked goes on every clip with sound, not only on this one. The words of
# inspector-apply-all fit if they suit a box to tick as well as a button.
inspector-sound-voice-all = Apply to all
# Tip over inspector-sound-voice-all. Glossary terms "clip" and "timeline". No full stop
# at the end. There is room.
inspector-sound-voice-all-tip = The next voice picked goes on every clip with sound on the timeline
# In the empty search field over the voices, and what a screen reader calls that field. A
# command.
inspector-sound-voice-search = Search voices
# The first tile of the voices: the voice as it was recorded, with no change. One word; a
# tile has about 10 letters a line.
inspector-sound-voice-original = Original
# Note in place of the row inspector-sound-voice-strength, when the project was made with
# a newer version of the app. Cutlass is the app's name and stays as it is. There is room.
inspector-sound-voice-unknown = This clip's voice is not one this version of Cutlass has; it plays as recorded.
# A row's name, beside a slider from 0% to 100%: how much of the changed voice is heard. A
# noun. The names of rows have room for about 14 letters.
inspector-sound-voice-strength = Strength
# Small note under the row inspector-sound-voice-strength: the voice gets higher or lower
# but no faster or slower. Pitch is how high or low a sound is. There is room.
inspector-sound-voice-note = Pitch moves without the speed changing.

## The voice tools on the page of sound settings: Reduce noise, Enhance voice, and Isolate voice or Separate audio

# The name of a part of the panel, beside a box to tick that turns it on: takes hum and
# hiss out of the sound of a clip. A command. Use the words that timeline-reduce-noise and
# licenses-voice have for it. It is about sound; inspector-denoise is the one for the
# picture.
inspector-voice-reduce-noise = Reduce noise
# Note under inspector-voice-reduce-noise. Hum is a low steady tone, hiss a high steady
# one. There is room.
inspector-voice-reduce-noise-note = Takes out hum, hiss and background noise; the voice stays.
# The name of a part of the panel, beside a box to tick that turns it on: makes speech
# clearer. A command. Use the words that timeline-enhance-voice and licenses-voice have
# for it.
inspector-voice-enhance = Enhance voice
# Note under inspector-voice-enhance. Rumble is a very low noise; presence is the part of
# a voice that makes it sound near and clear; the level is how loud it is. Intensity is
# the row above it: use the word of inspector-intensity. There is room.
inspector-voice-enhance-note = Makes speech clearer and fuller: noise turned down, rumble cut, presence lifted and the level evened, more with more intensity.
# The name of a part of the panel, on a video clip: puts the voice of the clip on a clip
# of its own. A command. Use the words that licenses-voice has for it.
inspector-voice-isolate = Isolate voice
# The name of the same part on a sound clip: takes the sound apart into its parts, such as
# the voice. A command. Use the words of menu-separate-audio.
inspector-voice-separate = Separate audio
# Note under inspector-voice-isolate and inspector-voice-separate. A command. Glossary
# term "clip". There is room.
inspector-voice-isolate-note = Pull the voice out onto its own clip.
# Note in that part while the app takes the voice out of the sound. $percent is a whole
# number from 0 to 100. Write the percent sign as your language does.
inspector-voice-isolating = Isolating { $percent }%
# A button in the part inspector-voice-separate, the first of seven that stand two to a
# row: the part of the sound to take out, here the speech or singing. A noun. About 14
# letters.
inspector-voice-stem-voice = Voice
# A greyed button, one of those seven: the music without the voice. Use the word of
# menu-stem-instruments. About 14 letters.
inspector-voice-stem-instruments = Instruments
# A greyed button, one of those seven. Use the word of menu-stem-drums. About 14 letters.
inspector-voice-stem-drums = Drums
# A greyed button, one of those seven. Use the word of menu-stem-guitar. About 14 letters.
inspector-voice-stem-guitar = Guitar
# A greyed button, one of those seven: the bass guitar or low line of the music. Use the
# word of menu-stem-bass. About 14 letters.
inspector-voice-stem-bass = Bass
# A greyed button, one of those seven: violins and the like. Use the word of
# menu-stem-strings. About 14 letters.
inspector-voice-stem-strings = Strings
# A greyed button, the last of those seven: all of the sound that is none of the other
# parts. Use the word of menu-stem-others. About 14 letters.
inspector-voice-stem-others = Others
# Under those buttons, before a small mark with the word of menu-later: the parts that
# cannot be taken out yet. Use the word of inspector-voice-stem-instruments.
inspector-voice-stems-later = Instruments and the rest
# A box to tick beside the button that starts, and what a screen reader calls it: the
# sound without the voice is put on a clip too. A command. Keep it short, about 22
# letters.
inspector-voice-keep-rest = Keep remaining audio
# The button that starts the work, in the part inspector-voice-isolate. A command, one
# word; use the verb of inspector-voice-isolate.
inspector-voice-isolate-start = Isolate
# The button that starts the work, in the part inspector-voice-separate. A command, one
# word; use the verb of inspector-voice-separate.
inspector-voice-separate-start = Separate
# Tip over that button while it is greyed: the three things that may be in the way. The
# model is the file the app needs for the voice tools; the app does one job at a time; a
# clip at one speed is one whose speed does not change along its length. There is room.
inspector-voice-isolate-unready = Download the model, wait for the job that is running, or pick a clip at one speed.
# Note under inspector-voice-reduce-noise or inspector-voice-enhance, after it is turned
# on and before the app has made the new sound. Glossary term "clip". There is room.
inspector-voice-pending = The clip plays as it was until its sound is cleaned.
# Note in place of the settings while a file is fetched from the internet. The model is
# the file the app needs for the voice tools. $percent is a whole number from 0 to 100.
# Write the percent sign as your language does.
inspector-voice-model-downloading = Downloading the model { $percent }%
# Tip over the greyed button common-download: the app does one job at a time. A command.
# There is room.
inspector-voice-wait = Wait for the job that is running.

## The question Sync video and audio asks, in a small dialog over the window, when a separate sound recording is among the picked clips

# The title of that dialog. Use the words of menu-sync, the menu item that opens it.
inspector-sync-title = Sync video and audio
# The text of that dialog, over the box to tick: what will happen. Glossary term "clip".
# The video is the video clip among the picked ones. There is room; the dialog is 420
# points wide.
inspector-sync-about = The clips move so the same sound plays at the same time in each. The video stays where it is.
# A box to tick in that dialog: the sound the camera recorded is silenced, so that only
# the separate recording is heard. A command. Glossary term "mute"; use the verb of
# common-mute. One line of about 40 letters.
inspector-sync-mute = Mute the video's own sound
# The button that starts, beside common-cancel at the foot of that dialog. A verb, a
# command, one word: use the verb of inspector-sync-title.
inspector-sync-confirm = Sync

## Auto reframe: fits a video into another aspect ratio and keeps its subject in view

# The name of a part of the panel, beside a box to tick that turns it on: cuts a video to
# another shape around its subject, the person or thing it shows. Use the words
# refusal-reframe has for it; glossary term "reframe".
inspector-reframe = Auto reframe
# In that part, while the app searches the video for its subject, the person or thing to
# keep in view. $percent is a number such as 42.5. Write the percent sign as your language
# does.
inspector-reframe-progress = Finding the subject { $percent }%
# A row's name, beside a list of shapes such as 16:9 and 9:16; also what a screen reader
# calls that list. Glossary term "aspect ratio". The names of rows have room for about 14
# letters.
inspector-reframe-ratio = Aspect ratio
# The first choice in that list: the shape the project has, in place of numbers such as
# 16:9. One word. May be the word of project-ratio-original.
inspector-reframe-original = Original
# A row's name, beside a list of three levels; also what a screen reader calls that list.
# How still the cut-out holds while the subject moves. A noun; not the switch
# inspector-stabilize, which steadies a shaky video. The names of rows have room for about
# 14 letters and what is longer is cut off, so keep it as short as the language allows.
inspector-reframe-stability = Image stabilization
# A level of inspector-reframe-stability: the cut-out follows the subject closely. An
# adjective, one word.
inspector-reframe-flexible = Flexible
# A level of inspector-reframe-stability: the middle one, between
# inspector-reframe-flexible and inspector-reframe-stable, and the one a clip starts with.
# One word.
inspector-reframe-stability-default = Default
# A level of inspector-reframe-stability: the cut-out holds still longest. An adjective,
# one word.
inspector-reframe-stable = Stable
# A row's name, beside a list of three speeds; also what a screen reader calls that list.
# How fast the cut-out moves after the subject, as a camera that pans. The names of rows
# have room for about 14 letters and what is longer is cut off, so keep it as short as the
# language allows.
inspector-reframe-speed = Camera moving speed
# A speed of inspector-reframe-speed: the cut-out follows the subject quickest. An
# adjective, one word.
inspector-reframe-fast = Fast
# A speed of inspector-reframe-speed: the middle one, between inspector-reframe-fast and
# inspector-reframe-slow, and the one a clip starts with. One word.
inspector-reframe-speed-default = Default
# A speed of inspector-reframe-speed: the cut-out follows the subject slowest. An
# adjective, one word.
inspector-reframe-slow = Slow
# Over the button inspector-apply at the foot of the Auto reframe part, when the mouse
# rests on it. A command. Cut means to cut the picture down to the chosen shape, not to
# split the clip in time; the subject is the person or thing the video shows. There is
# room.
inspector-reframe-apply-tip = Cut the clip to this shape around its subject

## The color pages HSL, Curves and Color wheel (inspector-page-hsl, inspector-page-curves, inspector-page-wheels)

# A row's name on the HSL page, beside a slider: turns the one color chosen above, such as
# red, toward its neighbours on the color circle. A noun. The names of rows have room for
# about 14 letters.
inspector-grade-hue = Hue
# A row's name on the HSL page, beside a slider: how strong or how grey the one chosen
# color is. A noun. The names of rows have room for about 14 letters.
inspector-grade-saturation = Saturation
# A row's name on the HSL page, beside a slider: how light or dark the one chosen color
# is. A noun. May be the word of inspector-adjust-lightness. The names of rows have room
# for about 14 letters.
inspector-grade-lightness = Lightness
# A button under those three rows: puts hue, saturation and lightness of the one chosen
# color back to zero. A command; color is that one color, not all colors of the picture.
# Two short words.
inspector-grade-reset-color = Reset color
# On the Curves page, a heading over the four curves, beside a button that puts all of
# them back. It means all curves. Also put into inspector-reset as $section, to read
# "Reset All" over that button. One word.
inspector-grade-curve-all = All
# On the Curves page, the name over the first curve: it sets the light of the whole
# picture, all colors together. Luma is the video word for brightness; a language may keep
# it or say brightness. Also put into inspector-reset as $section. One word.
inspector-grade-curve-luma = Luma
# On the Curves page, the name over the curve of the red channel. R is the channel's
# letter in RGB: keep it as it is, in brackets. Also put into inspector-reset as $section.
inspector-grade-curve-red = Red (R)
# On the Curves page, the name over the curve of the green channel. G is the channel's
# letter in RGB: keep it as it is, in brackets. Also put into inspector-reset as $section.
inspector-grade-curve-green = Green (G)
# On the Curves page, the name over the curve of the blue channel. B is the channel's
# letter in RGB: keep it as it is, in brackets. Also put into inspector-reset as $section.
inspector-grade-curve-blue = Blue (B)
# On the Color wheel page, the name over a greyed list that chooses which set of color
# wheels shows. A plural noun: the round fields of inspector-page-wheels; use its word.
inspector-grade-wheels = Wheels
# The only choice in that list: the wheels that work on the whole picture, as in "primary
# color correction". An adjective that goes with inspector-grade-wheels. One word.
inspector-grade-wheels-primary = Primary
# On the Color wheel page, the name over the first wheel: it tints the dark parts of the
# picture. A plural noun; nothing to do with the shadow behind letters (inspector-shadow).
# Also put into inspector-reset as $section.
inspector-grade-wheel-shadows = Shadows
# On the Color wheel page, the name over the second wheel: it tints the parts of the
# picture that are neither dark nor light, the midtones. A noun. Also put into
# inspector-reset as $section.
inspector-grade-wheel-middle = Middle grey
# On the Color wheel page, the name over the third wheel: it tints the light parts of the
# picture. A plural noun. Also put into inspector-reset as $section.
inspector-grade-wheel-highlights = Highlights
# A row's name under each wheel, beside a slider: makes the wheel's part of the picture
# lighter or darker. A noun. The names of rows have room for about 14 letters.
inspector-grade-brightness = Brightness
# On the Color wheel page, a greyed heading at the foot, beside the mark menu-later: a
# wheel to come that shifts all of the picture at once. A noun. One word.
inspector-grade-offset = Offset
# Under inspector-grade-offset. A tone is a level of light in the picture, from dark to
# light; Shift is a command. There is room.
inspector-grade-offset-note = Shift every tone at once.

## The Speed tab (inspector-tab-speed): how fast a clip plays, evenly or on a speed curve

# A page's name on the Speed tab, beside inspector-speed-page-curve: the clip plays at one
# even speed, set with a slider. An adjective, one short word.
inspector-speed-page-normal = Normal
# A page's name on the Speed tab, beside inspector-speed-page-normal: the clip's speed
# rises and falls along a line the user shapes. Glossary term "speed curve"; a noun in the
# singular, one short word. Not the bent line of words of inspector-curve.
inspector-speed-page-curve = Curve
# On the page inspector-speed-page-normal, over the slider inspector-speed, while the clip
# has a speed curve: setting one speed with the slider takes the curve away. Use the word
# of inspector-speed-page-curve for curve. There is room.
inspector-speed-on-curve = The clip runs on a curve; a speed here replaces it.
# A switch at the foot of the Speed tab: on, the sound gets higher when the clip plays
# faster and lower when it plays slower; off, it keeps its height. Pitch is how high or
# low a sound is. The names of switches may be longer than those of rows.
inspector-speed-pitch = Change pitch
# Over the switch inspector-speed-pitch, when the mouse rests on it. A command. There is
# room.
inspector-speed-pitch-tip = Let the voice go higher when faster and lower when slower
# Over the row inspector-duration on a sound clip's Speed tab, when the mouse rests on it:
# the row shows how many seconds the clip plays, and beside it the mark menu-later, as the
# number cannot be typed yet. Length is a length of time. There is room.
inspector-speed-duration-later = Typing a length comes later; set the speed instead
# A button at the foot of a sound clip's Speed tab: puts the clip back to normal speed. A
# command, one word.
inspector-speed-reset = Reset
# Over the button inspector-speed-reset, when the mouse rests on it. Normal speed is the
# speed the clip was recorded at.
inspector-speed-reset-tip = Back to normal speed
# The first of a row of small buttons on the page inspector-speed-page-curve: the clip has
# no speed curve. After it come the ready curves, then inspector-speed-curve-custom. It
# speaks of a curve. One word.
inspector-speed-curve-none = None
# The last of that row of small buttons: a speed curve of the user's own, in place of a
# ready one. An adjective that speaks of a curve. One word.
inspector-speed-curve-custom = Custom
# Under that row of small buttons, while the clip has no speed curve. A command to the
# user. There is room.
inspector-speed-curve-pick = Pick a curve to speed the clip up and slow it down as it plays.
# Under the drawing of the speed curve. $seconds is how long the clip plays with this
# curve, a number such as 4.5; s is the sign of the second and stands right after it, or
# with a space if your language writes it so. A point is one of the dots on the curve that
# bend it. There is room.
inspector-speed-curve-help = Length { $seconds }s. Drag a point; click to add one, double-click to take one away.

## Motion blur: smears what moves fast in a video

# The name of a part of the panel, beside a box to tick that turns it on: smears things
# that move fast in a video, as a slow camera shutter does. Use the words
# refusal-motion-blur has for it; glossary term "motion blur". Unlike inspector-move-blur,
# the smear of a clip that is itself moved across the picture. Also put into
# inspector-reset as $section.
inspector-blur = Motion blur
# A row's name in the Motion blur part, beside a slider from 0 to 100: how long the smear
# is. A noun. The names of rows have room for about 14 letters.
inspector-blur-length = Blur
# A row's name in the Motion blur part, beside a slider from 0 to 100: how much of the
# sharp picture is mixed back into the smeared one. A noun, the mixing; not the part of
# the panel inspector-blend. The names of rows have room for about 14 letters.
inspector-blur-blend = Blend
# A row's name in the Motion blur part, beside a list of three: which way in time the
# smear reaches from each picture. A noun. The names of rows have room for about 14
# letters.
inspector-blur-direction = Direction
# A choice of inspector-blur-direction: the smear reaches both ways, before and after each
# picture. It means both directions. One word.
inspector-blur-both = Both
# A choice of inspector-blur-direction: the smear trails after each picture. An adverb of
# direction, one word.
inspector-blur-forward = Forward
# A choice of inspector-blur-direction: the smear leads before each picture. An adverb of
# direction, one word.
inspector-blur-backward = Backward
# A row's name in the Motion blur part, beside a list of four: how many times the picture
# is made across each smear, from once to 6 times; more makes the smear smoother. A noun.
# May be the word of inspector-speed. The names of rows have room for about 14 letters.
inspector-blur-speed = Speed
# A choice of inspector-blur-speed: one time, the least. One word.
inspector-blur-once = Once
# A choice of inspector-blur-speed: two times. One word.
inspector-blur-twice = Twice
# A choice of inspector-blur-speed: four times. Keep the number as a digit.
inspector-blur-four-times = 4 times
# A choice of inspector-blur-speed: six times, the most. Keep the number as a digit.
inspector-blur-six-times = 6 times
# Opens the editable graph between two keyframes.
inspector-custom-curve = Custom curve
# The two kinds of curve in the graph editor.
inspector-curve-keys = Keyframes
# Returns to the clip inspector.
inspector-curve-done = Done
# Shown when there is no keyframe interval to ease.
inspector-curve-empty = Add two keyframes to the same setting, then open its graph.
# How to edit a cubic curve. Handles are the round controls on the graph.
inspector-curve-help = Drag a circle to bend the curve. Click the line to add a diamond with two handles. Esc cancels a drag.
# The stored shape cannot be edited without replacing it.
inspector-curve-preserve = Pick a preset or reset to start editing this curve.
# Select every property with exactly the same two key times.
inspector-curve-both = Link all
# Hold a modifier to add properties to the current graph edit.
inspector-curve-link-tip = Shift-click to link properties with matching key times.
# A second property needs the same start and end times.
inspector-curve-mismatch = Match the start and end keyframes to edit these properties together.
# Open the user's library of saved easing curves.
inspector-my-curves = My curves
# Store the current curve under the given name.
inspector-save-curve = Save curve
# Explain which properties a saved curve will change.
inspector-curve-reuse = Pick a curve to apply it to the selected properties. Use a new name to save another shape.
# Show the motion of the selected span again.
inspector-curve-replay = Replay
# Adds a point to the current keyframe interval.
inspector-curve-add = Add point
# Help for adding an intermediate anchor.
inspector-curve-add-tip = Add a point at the playhead or in the widest section
# Seek into the selected keyframe interval.
inspector-curve-middle = Preview the middle of this interval
# Set tangent handles horizontally.
inspector-curve-smooth = Smooth
# Explains the tangent tool.
inspector-curve-smooth-tip = Extend the handles on the selected point and level them
# Remove an internal anchor from a curve.
inspector-curve-remove = Remove point
