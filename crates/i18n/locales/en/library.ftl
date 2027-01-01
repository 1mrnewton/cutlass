# The library, the panel at the left: what can be put on the timeline, on one page for each
# kind.

## The pages

# A page of the library, under its icon: videos and pictures. The room is 60 points wide:
# one short word.
library-media = Media
# A page of the library: music and sounds. Also the kind of clip, among the kinds that
# follow the main track. One short word.
library-audio = Audio
# A page of the library: titles. Also the kind of clip, among the kinds that follow the
# main track. One short word.
library-text = Text
# A page of the library, a part of that page, and a heading. Also the kind of clip, among
# the kinds that follow the main track. One short word.
library-stickers = Stickers
# A page of the library: squares, circles, arrows. One short word.
library-shapes = Shapes
# A page of the library. Also the kind of clip, among the kinds that follow the main
# track. One short word.
library-effects = Effects
# A page of the library: ways to go from one clip to the next. One word.
library-transitions = Transitions
# A page of the library: ready-made looks. Also the kind of clip, among the kinds that
# follow the main track. One short word.
library-filters = Filters
# A page of the library: clips that correct light and colour of what is under them. One
# word.
library-adjustments = Adjustments
# A page of the library: clips that move the view of the whole picture. One word, the one
# of name-camera.
library-camera = Camera
# A page of the library: finished videos to put one's own clips in. One word.
library-templates = Templates

## In the empty search field

# In the empty search field of the page of videos and pictures.
library-search-media = Search media
# In the empty search field of the page of sounds.
library-search-audio = Search audio
# In the empty search field of the page of titles.
library-search-text = Search text
# In the empty search field of the page of stickers.
library-search-stickers = Search stickers
# In the empty search field of the page of shapes.
library-search-shapes = Search shapes
# In the empty search field of the page of effects.
library-search-effects = Search effects
# In the empty search field of the page of transitions.
library-search-transitions = Search transitions
# In the empty search field of the page of filters.
library-search-filters = Search filters
# In the empty search field of the page of adjustments.
library-search-adjustments = Search adjustments
# In the empty search field of the page of camera moves.
library-search-camera = Search camera moves
# In the empty search field of the page of templates.
library-search-templates = Search templates
# In the empty search field of the page of free videos and pictures from the internet.
library-search-stock = Search free stock

## When a page has nothing to show

# File › Import is a way through the menus: use the words of menu-file and menu-import,
# without its dots.
library-none-media = No media yet. Use File › Import.
# As library-none-media, for sounds.
library-none-audio = No audio yet. Use File › Import.
# A title is text shown over the video.
library-none-text = No title matches the search.
# In place of the cards.
library-none-stickers = No stickers.
# In place of the cards.
library-none-shapes = No shapes.
# In place of the cards.
library-none-effects = No effect matches the search.
# In place of the cards.
library-none-transitions = No transitions in this project.
# In place of the cards.
library-none-filters = No filters in this project.
# In place of the cards.
library-none-adjustments = No adjustments in this project.
# In place of the cards.
library-none-camera = No camera move matches the search.
# A slot is a clip of a template that others replace with their own. File › Save as
# template is a way through the menus: use the words of menu-file and
# menu-save-as-template, without its dots.
library-none-templates = No templates yet. Mark clips as slots, then File › Save as template.
# In place of the cards, inside a folder of the library.
library-none-folder = This folder is empty.
# In place of the cards, while no project is open.
library-none-open = Open a project, then import a file.
# On the page of free videos and pictures from the internet: no service that offers them
# is connected.
library-none-stock = Free stock needs a source. None is set up yet.
# GIPHY is the name of a service with moving pictures. It is not built yet.
library-none-giphy = GIPHY search will show here.

## Bringing files in

# Across the window while files are dragged over it: let go to bring them into the
# project.
library-drop = Drop to import
# The button that brings files into the project. A command, one word.
library-import = Import
# Over that button.
library-import-tip = Import a photo, video, sound or 3D model (GLB or glTF) into this project
# A button on the page of titles. A command.
library-import-captions = Import captions
# Over that button. SRT and LRC are file formats. A lane is a track.
library-import-captions-tip = Bring in an SRT or LRC file as captions on a new lane
# The left of two choices, beside library-stock: shows the project's own files. One word.
library-project = Project
# The right of two choices, beside library-project: shows free videos and pictures from
# the internet. Short.
library-stock = Free stock

## Stickers

# The first of three parts of the sticker page, beside Stickers and GIPHY: the stickers
# the user brought in. One short word, the one used in notice-stickers-added.
library-yours = Yours
# The button there. A command.
library-yours-import = Import stickers
# Over that button. The four are file formats.
library-yours-import-tip = Keep a PNG, GIF, WebP or Lottie file here for every project
# In place of the stickers, before the first is brought in.
library-yours-none = Import a picture or animation to keep it here for every project.
# A heading, over sets of stickers that can be downloaded.
library-sets = Sticker sets
# While the list of the sets is being fetched.
library-sets-looking = Looking for sticker sets…
# When the list could not be fetched. cutlass.sh is a web address.
library-sets-offline = Sticker sets download from cutlass.sh. Connect to the internet and try again.
# When the list is empty.
library-sets-none = No sticker sets are offered yet.
# How many stickers a set has.
library-sets-count =
    { $count ->
        [one] { $count } sticker
       *[other] { $count } stickers
    }
# A button beside a set that has a newer version. A command, one word.
library-sets-update = Update

## Cards

# The left of two parts of the page of effects: effects on the whole picture. Short.
library-video-effects = Video effects
# The right of two parts of the page of effects: effects on the people in the picture.
# Short.
library-body-effects = Body effects
# The first of a row of small buttons: shows every kind. Also the library's first page,
# above its folders. One short word, the one used in notice-moved-top.
library-all = All
# What a screen reader calls the field in which a folder's name is typed.
library-folder-name = Folder name
# Over the plus on a card.
library-add = Add to timeline
# A small label on the picture of a file that is on the timeline. One short word.
library-added = Added
# The name of a card: a brush to draw on the picture with. A command or a noun, one word.
library-draw = Draw
# Over that card. The preview is the picture in the viewer.
library-draw-tip = Draw freehand lines on the preview
# Over the card of the pen, which draws a shape point by point.
library-pen-tip = Draw a shape on the preview
# A small label before a file's name: the viewer plays a smaller copy of the file. Use the
# glossary's word, short.
library-proxy = Proxy
# Over a file's card. $percent is a whole number from 0 to 100.
library-proxy-making = Making a proxy: { $percent }%
# Over a file's card, while another copy is being made.
library-proxy-waiting = Waiting to make a proxy
# A tab of complete, reusable text clips.
library-my-presets = My presets
# The built-in text styles tab.
library-titles = Titles
# The full title, including its animation.
library-save-title = Save title
# Label for a preset's destination folder.
library-preset-folder = Folder
# Name of the default folder for animated text presets.
library-title-folder = My titles
# Empty text clip library.
library-no-titles = Right-click a title and choose Save preset to keep its text, timing and keyframes here.
# The number of keyframes on a saved clip.
library-title-keys = { $number } keys
# Help beside the duration of a saved title.
library-title-timing = Keyframes and animations scale to the new duration. The saved preset stays unchanged.
# Button to add a whole clip at the playhead.
library-insert-title = Insert at playhead
# The user is about to permanently delete one preset file.
library-delete-title = Delete “{ $name }”?
# Human-readable duration unit.
library-seconds = sec
# Help in the form for saving a text clip.
library-keep-title = Includes text, style, duration, keyframes and curves.
# Reload the list from the presets folder.
library-refresh-presets = Refresh
# Commit the full title to the selected preset folder.
library-save-title-button = Save title preset
