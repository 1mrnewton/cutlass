# Templates: an edit saved to be used again with other media. Here are the Template part of a clip in the inspector, the Save as template dialog, the Templates tab of the page of all projects, the strip of tiles over a template's clip on the timeline, and that clip's panel. A slot is a clip of a template that the person using it replaces with media of their own; the author is the person who made the template.

## A clip's Template part in the inspector, where the author marks what others may change

# The name of a part of the panel, with a switch: the picked photo, video or sticker is a
# slot of the template. A noun.
template-slot = Template slot
# The same on a title: the person using the template may change its words.
template-editable = Editable in template
# The same on a sound: it is the template's music, which the person using it may swap for
# theirs. A noun.
template-music-mark = Template music
# A row's name, a verb: what kind of media the slot takes. A menu with
# template-takes-either, template-takes-video and template-takes-photo is beside it. The
# names of rows have room for about 14 letters.
template-takes = Takes
# A choice in the menu beside template-takes: the slot takes a photo or a video.
template-takes-either = Photo or video
# A choice in that menu: the slot takes a video and no photo.
template-takes-video = Video only
# A choice in that menu: the slot takes a photo and no video.
template-takes-photo = Photo only
# What that menu shows for a slot that takes a sticker or a picture file.
template-takes-sticker = Sticker or picture
# A row's name: slots of one group are all filled by the one file the person picks. Fill
# is a verb here: to put media into slots. About 14 letters.
template-together = Fill together
# A choice in the menu beside template-together: the slot is in no group and gets a file
# of its own.
template-alone = On its own
# The other choices of that menu. $number is 1 to 6. A noun: slots that are filled
# together, not clips tied together on the timeline.
template-group = Group { $number }
# A row's name: how the media a person puts in the slot sits in the slot's frame. The
# choices template-fill and template-fit are beside it. About 14 letters.
template-new-media = New media
# A choice of two on a small button: the new picture covers the whole frame of the slot,
# and what sticks out is cut off. A verb, as a command. One short word.
template-fill = Fill
# The other choice: the new picture is shown whole inside the frame of the slot, with bars
# where it does not reach. A verb, as a command. One short word.
template-fit = Fit
# A switch: a video put in the slot is heard, not only seen.
template-plays-sound = Plays its sound
# A row's name: the frame of the clip that stands for the slot on its tile. A noun, the
# glossary's cover. Beside it stands template-first-frame or a time. About 14 letters.
template-cover = Cover
# Beside template-cover while no other frame is chosen: the tile shows the clip's first
# frame.
template-first-frame = First frame
# A time in seconds with one decimal, such as 3.0s: beside template-cover, and at the foot
# of a slot's tile, which is 52 points wide. s is the sign of the second. No longer than
# the English.
template-length = { $seconds }s
# A small button in the row template-cover: takes the frame under the playhead as the
# slot's cover. A command.
template-use-playhead = Use playhead
# Over that button.
template-use-playhead-tip = Show the frame under the playhead for this slot
# A small button in the row template-cover, once another frame was chosen: the slot's
# cover is the clip's first frame again. A command, one word.
template-reset = Reset
# Under the rows of a slot for a photo or a video.
template-slot-note = Someone using the template puts their own media here.
# Under the rows of a slot for a sticker.
template-slot-sticker-note = Someone using the template puts a sticker or a picture of theirs here.
# In place of those rows while the switch template-slot is off.
template-mark-note = Mark this clip so a template can take other media here.
# Under template-editable. The words are those of the title.
template-editable-note = Someone using the template can change these words.
# Under template-music-mark.
template-music-note = Someone using the template can swap this sound for theirs.

## The Save as template dialog

# The dialog's title. Use the words of menu-save-as-template, without its dots.
template-save-title = Save as template
# A heading: in this dialog over the template's name and category, where it shows in
# capitals, and in the panel of a template's clip over its name. A noun. Use the word of
# inspector-tab-template.
template-heading = Template
# The name of a row in the dialog, and what a screen reader calls its field: what the
# template is called.
template-name = Name
# The name of the next row, and of its field: a word the author types to file the template
# under, such as Travel.
template-category = Category
# In the dialog, while the project has no slot. Template slot is the switch template-slot:
# use its words. The inspector is the panel of a clip's settings.
template-save-none = Mark at least one clip as a template slot in the inspector first.
# In the dialog: what the template will ask of a person using it. $count is how many clips
# they replace, 1 or more.
template-asks =
    { $count ->
        [one] Asks for { $count } clip. The rest stays as you made it.
       *[other] Asks for { $count } clips. The rest stays as you made it.
    }
# The same, with the kinds of thing it asks for. $kinds is a list such as "video, text":
# the words of template-kind-video to template-kind-music, with commas between them.
template-asks-kinds =
    { $count ->
        [one] Asks for { $count } clip · { $kinds }. The rest stays as you made it.
       *[other] Asks for { $count } clips · { $kinds }. The rest stays as you made it.
    }
# In the list $kinds of template-asks-kinds and template-meta-kinds: the template has
# clips to replace with a video. A noun in the singular. Lower case where your language
# writes it so, for it may stand after a comma.
template-kind-video = video
# In that list: the template has clips to replace with a photo. As template-kind-video.
template-kind-photo = photo
# In that list: the template has stickers to replace. As template-kind-video.
template-kind-sticker = sticker
# In that list: the template has titles whose words can be changed. As
# template-kind-video.
template-kind-text = text
# In that list: the template's music can be swapped. As template-kind-video.
template-kind-music = music
# A switch in the dialog: the template's card on the Templates tab shows the frame at the
# playhead, not the first frame. $seconds is where the playhead stands, with one decimal,
# such as 3.0. s is the sign of the second.
template-card-playhead = Card shows the frame at the playhead ({ $seconds }s)
# A heading in the dialog, shown in capitals, over switches for what people who use the
# template may do. "it" is the template.
template-people = People using it
# A switch under template-people: a person using the template may add one more clip after
# a slot, or take a slot out.
template-flexible = Can add or remove clips
# A switch under template-people: the videos a person puts in are heard, not only seen.
template-own-sound = New clips play their own sound
# A switch under template-people: a freeze frame made from a slot's clip is made again
# from the media a person puts there. Freeze frame is the glossary's term.
template-freezes-follow = Freeze frames follow new media
# A switch under template-people: a sticker or a title that follows something moving in a
# slot's video follows the same place in the media put there. See the glossary's tracking.
template-tracks-follow = Tracked stickers and text follow new media
# The button at the dialog's foot, beside common-cancel: saves the template and closes the
# dialog. A command, one word.
template-save = Save
# A notice after the button template-save. $name is the template's name.
template-saved = Saved the template { $name }

## The Templates tab of the page of all projects, and a template's card

# A button over the cards: adds a template from a template file on the disk. A command.
template-add-file = Add from file…
# In place of the cards, before the first template is saved. Template slots is the plural
# of template-slot. File › Save as template is a way through the menus: use the words of
# menu-file and menu-save-as-template, without its dots.
template-none = No templates yet. Open a project, mark clips as template slots in the inspector, then choose File › Save as template.
# Under a template's name on its card, here and on the library's page library-templates.
# $shape is the picture's shape, such as 9:16. $seconds is the template's length with one
# decimal, such as 15.0; s is the sign of the second. $count is how many clips a person
# replaces. Keep it as short as the English.
template-meta =
    { $count ->
        [one] { $shape } · { $seconds } s · { $count } clip
       *[other] { $shape } · { $seconds } s · { $count } clips
    }
# The same, with the kinds of thing the template asks for. $kinds is a list such as
# "video, text": the words of template-kind-video to template-kind-music, with commas
# between them.
template-meta-kinds =
    { $count ->
        [one] { $shape } · { $seconds } s · { $count } clip · { $kinds }
       *[other] { $shape } · { $seconds } s · { $count } clips · { $kinds }
    }

## The strip of tiles over a template's clip on the timeline: one tile for each clip to replace

# A small button at the strip's start: puts the strip away. A command, one short word.
template-strip-hide = Hide
# What a screen reader calls a tile: a click picks a file to put in that clip's place.
# $number counts the template's clips from 1.
template-tile-name = Replace clip { $number }
# Over a tile, when the mouse rests on it. $number counts the template's clips from 1.
# $seconds is the shortest the video may be, with one decimal, such as 3.0; s is the sign
# of the second.
template-tile-video = Clip { $number }: replace with a video of { $seconds }s or more
# As template-tile-video, for a tile that stands for a group: the one file picked goes
# into $count clips of the template. $count is 2 or more.
template-tile-video-group =
    { $count ->
        [one] Clip { $number }: replace with a video of { $seconds }s or more (fills { $count } clip)
       *[other] Clip { $number }: replace with a video of { $seconds }s or more (fills { $count } clips)
    }
# Over a tile whose clip takes a photo only. $number counts the template's clips from 1.
template-tile-photo = Clip { $number }: replace with a photo
# As template-tile-photo, for a tile that stands for a group: the one file picked goes
# into $count clips of the template. $count is 2 or more.
template-tile-photo-group =
    { $count ->
        [one] Clip { $number }: replace with a photo (fills { $count } clip)
       *[other] Clip { $number }: replace with a photo (fills { $count } clips)
    }
# Over a tile whose clip takes a photo or a video. $number counts the template's clips
# from 1. $seconds is the shortest the video may be, with one decimal, such as 3.0; s is
# the sign of the second.
template-tile-either = Clip { $number }: replace with a photo, or a video of { $seconds }s or more
# As template-tile-either, for a tile that stands for a group: the one file picked goes
# into $count clips of the template. $count is 2 or more.
template-tile-either-group =
    { $count ->
        [one] Clip { $number }: replace with a photo, or a video of { $seconds }s or more (fills { $count } clip)
       *[other] Clip { $number }: replace with a photo, or a video of { $seconds }s or more (fills { $count } clips)
    }
# Over a tile whose clip takes a sticker or a picture file. $number counts the template's
# clips from 1.
template-tile-sticker = Clip { $number }: replace with a sticker or a picture
# As template-tile-sticker, for a tile that stands for a group: the one file picked goes
# into $count clips of the template. $count is 2 or more.
template-tile-sticker-group =
    { $count ->
        [one] Clip { $number }: replace with a sticker or a picture (fills { $count } clip)
       *[other] Clip { $number }: replace with a sticker or a picture (fills { $count } clips)
    }

## The panel of a template's clip in the inspector (inspector-tab-template)

# Under the template's name, in the part template-heading.
template-no-slots = This template has no clips to replace.
# In the same place, once the person has put media of theirs in every slot.
template-all-replaced = Every clip is replaced.
# In the same place. $count is how many clips still hold the author's sample, 1 or more.
template-left =
    { $count ->
        [one] { $count } clip to be replaced.
       *[other] { $count } clips to be replaced.
    }
# A small button: brings the strip of tiles back over the clip, after template-strip-hide.
# A command.
template-strip-show = Show clips
# A small button: works out the template's frames ahead of time, so that it plays
# smoothly. A command. Use the word of menu-preprocess-compound.
template-preprocess = Pre-process
# Over that button. "it" is the template's clip.
template-preprocess-tip = Draw it ahead so the preview plays it smoothly
# In place of that button, once it is done. "it" is the template's clip.
template-preprocessed = Pre-processed: the preview plays it from one file.
# The name of a part of the panel: the clips to replace, one under the other.
template-places = Clips
# In that part, over the rows of one clip. $number counts the template's clips from 1.
template-place = Clip { $number }
# The same while the clip still holds the author's sample. sample is a noun: media that
# only shows what belongs there.
template-place-sample = Clip { $number } · sample
# As template-place, for a clip that stands for a group: the one file picked for it goes
# into $count clips of the template. $count is 2 or more.
template-place-group =
    { $count ->
        [one] Clip { $number } · fills { $count } clip
       *[other] Clip { $number } · fills { $count } clips
    }
# As template-place-group, while the clip still holds the author's sample; see
# template-place-sample.
template-place-group-sample =
    { $count ->
        [one] Clip { $number } · fills { $count } clip · sample
       *[other] Clip { $number } · fills { $count } clips · sample
    }
# A small button under template-place: picks a file to put in the clip's place. A command.
# The word of common-replace, with dots.
template-replace = Replace…
# Over the button template-replace. $seconds is the shortest the video may be, with one
# decimal, such as 3.0; s is the sign of the second.
template-replace-video = Replace with a video of { $seconds }s or more
# Over the button template-replace, for a clip that takes a photo only.
template-replace-photo = Replace with a photo
# Over the button template-replace, for a clip that takes a photo or a video. $seconds is
# the shortest the video may be, with one decimal, such as 3.0; s is the sign of the
# second.
template-replace-either = Replace with a photo, or a video of { $seconds }s or more
# Over the button template-replace, for a clip that takes a sticker or a picture file.
template-replace-sticker = Replace with a sticker or a picture
# A small button beside template-replace, on a sticker's slot: opens a list of the app's
# stickers to pick one from. A noun.
template-sticker = Sticker…
# A small button beside template-replace, when the author allows it: adds one more clip
# after this one. A command.
template-add-after = Add after
# Over the button template-add-after.
template-add-after-tip = Add one more clip after this one
# A small button beside template-add-after, when the author allows it and the template has
# more than one clip: takes this clip out of the template. A command, one word.
template-remove = Remove
# Over the button template-remove.
template-remove-tip = Take this clip out
# A switch under a clip that was replaced with a video: whether the video's own sound is
# heard. A noun.
template-sound = Sound
# A slider's name under a replaced clip: moves the picture sideways inside the clip's
# frame, from 0% to 100%, when the picture is wider than the frame. An adverb. About 14
# letters.
template-across = Across
# The slider under it: moves the picture up and down inside the clip's frame, when the
# picture is taller than the frame. An adverb. About 14 letters.
template-down = Down
# The name of a part of the panel: how loud the template plays. Use the word of
# inspector-volume.
template-volume = Volume
# A slider's name in the part template-volume: how loud the whole template is, in
# decibels. A noun. About 14 letters.
template-volume-whole = Template
# The slider under it: how loud the template's music is, in decibels. About 14 letters.
template-volume-music = Music
# A small button under those sliders: picks a sound file to play in place of the
# template's music. A command.
template-replace-music = Replace music…
# The name of a part of the panel: the titles whose words the person may change, each with
# a field.
template-text = Text
# Over the field of one such title, and what a screen reader calls that field. $number
# counts them from 1. Use the word of inspector-compound-text.
template-text-number = Text { $number }
