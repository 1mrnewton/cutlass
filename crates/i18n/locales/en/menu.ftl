# The menu bar, the window's own menus and the right-click menus. The commands
# that have a keyboard shortcut are in action.ftl. Keep a row to a few words, and
# keep the … at the end of a row that opens a dialog.

## The menu bar

# Title of a menu, on the bar. One word.
menu-file = File
# Title of a menu, on the bar. One word.
menu-edit = Edit
# Title of a menu, on the bar: what can be done to a clip. One word.
menu-clip = Clip
# Title of a menu, on the bar: how much of the timeline is shown. One word.
menu-timeline = Timeline
# Timeline menu. Shows less time, larger.
menu-zoom-in = Zoom in
# Timeline menu. Shows more time, smaller.
menu-zoom-out = Zoom out
# Timeline menu. Shows the whole timeline at once.
menu-zoom-fit = Zoom to fit
# Title of a menu, on the bar: playing and marking. One word.
menu-playback = Playback
# Title of the Mac's menu that lists the app's windows. One word.
menu-window = Window
# Title of a menu, on the bar. One word.
menu-help = Help

# File menu. Picks a project to open.
menu-open = Open…
# File menu, and a button on the bar. Goes back to the page of all projects.
menu-projects = Projects
# File menu. Saves the open project.
menu-save = Save
# File menu. Saves the edit so that it can be used again with other media.
menu-save-as-template = Save as template…
# File menu. Brings files into the project.
menu-import = Import…
# File menu. Brings in a file of captions, such as .srt.
menu-import-captions = Import captions…
# File menu. Writes the finished video to a file. Also a template's right-click menu, where it writes the template to a file.
menu-export = Export…
# File menu, and the app's own menu on a Mac. Opens the settings window.
menu-settings = Settings…
# Edit menu. Forgets every edit that Undo could take back, after a question.
menu-clear-undo-history = Clear undo history…
# Clip menu. Hides the picked clip and silences it without deleting it, or shows it again.
menu-toggle-clip = Turn the clip off or on
# Help menu. Looks for a newer version of the app.
menu-check-for-updates = Check for updates…
# Help menu. Shows the licences of the software the app is built with.
menu-licenses = Licenses
# Help menu. Saves the app's log to a file, to send with a report of a problem.
menu-export-log = Export log…

## The app's own menu on a Mac. Use the words macOS itself uses in the language.

# Shows the app's version. Cutlass is the app's name: leave it as it is.
menu-app-about = About Cutlass
# The Mac's submenu of services that other apps offer.
menu-app-services = Services
# Hides the app's windows. Cutlass is the app's name: leave it as it is.
menu-app-hide = Hide Cutlass
# Hides the windows of every other app.
menu-app-hide-others = Hide Others
# Shows the windows of every app again.
menu-app-show-all = Show All
# Closes the app. Cutlass is the app's name: leave it as it is.
menu-app-quit = Quit Cutlass
# Window menu on a Mac. Puts the window in the Dock.
menu-window-minimize = Minimize
# Window menu on a Mac. Fills the screen with the window, or goes back.
menu-window-full-screen = Toggle Full Screen

## The menu of a clip on the timeline

# Opens a submenu with Freeze, Reverse, Mirror, Rotate and Crop. A command.
menu-clip-edit = Edit
# Puts in a still of the frame at the playhead.
menu-freeze = Freeze
# Plays the clip backwards. A command.
menu-reverse = Reverse
# Flips the picture, left for right. A command.
menu-mirror = Mirror
# Turns the picture a quarter to the right. A command.
menu-rotate = Rotate
# Cuts away the sides of the picture. A command. Unlike action-cut, which is in
# the same menu and takes the whole clip away.
menu-crop = Crop
# Cuts the video at each change of scene.
menu-split-scenes = Split scenes
# Writes down what is said in the clip, as text to edit by. A noun.
menu-transcript = Transcript
# Opens a submenu of the parts to take out of the sound, from Vocals to Others.
menu-separate-audio = Separate audio
# A part of the sound, under Separate audio: the singing.
menu-stem-vocals = Vocals
# A part of the sound, under Separate audio: the music without the singing.
menu-stem-instruments = Instruments
# A part of the sound, under Separate audio.
menu-stem-drums = Drums
# A part of the sound, under Separate audio.
menu-stem-guitar = Guitar
# A part of the sound, under Separate audio: the bass guitar or low line.
menu-stem-bass = Bass
# A part of the sound, under Separate audio: violins and the like.
menu-stem-strings = Strings
# A part of the sound, under Separate audio: all that is none of the parts above.
menu-stem-others = Others
# Gives a video back the sound that was taken out of it with Extract audio.
menu-recover-audio = Recover audio
# Moves clips so that the sound of one falls in with the sound of the other.
menu-sync = Sync video and audio
# Joins the picked clips into one, which opens as a project of its own.
menu-compound = Create compound clip (subproject)
# Opens a compound clip to edit the clips in it.
menu-open-compound-clip = Open compound clip
# Compound clips only: more ways to edit it.
menu-edit-more = Edit more
# Works out a compound clip's frames ahead of time, so that it plays smoothly.
menu-preprocess-compound = Pre-process compound clip (subproject)
# Joins recordings of one event from several cameras into one clip.
menu-multicam = Create multi-camera clip
# Opens a multi-camera clip to edit the recordings in it.
menu-open-multicam = Open multi-camera clip
# Multi-camera clips only. Opens a submenu of its cameras, to show another one.
# A noun: the view of one camera.
menu-angle = Angle
# Multi-camera clips only. Opens or closes the view that shows every camera at once. A noun.
menu-angle-viewer = Angle viewer
# Multi-camera clips only. Takes out the cut where the clip starts, so that the
# camera before it plays on. Nothing is deleted from the film.
menu-join-cut = Remove the cut before
# Multi-camera clips only. Takes out every cut between cameras. Nothing is deleted from the film.
menu-join-cuts = Remove all cuts
# Turns a multi-camera clip into ordinary clips of the cameras it shows. The
# usual word in video editors for giving up the other cameras.
menu-flatten-multicam = Flatten multi-camera clip
# In place of menu-preprocess-compound on a multi-camera clip, where it cannot
# be used. The brackets say why.
menu-no-preprocess = Pre-process (off: each cut has its own angle)
# Keeps the clip's look, to give it to other clips later.
menu-save-preset = Save preset
# Right-click menu of a title style the user saved. Deletes the style, not the title.
menu-delete-preset = Delete preset
# Writes only the picked clips to a file. Also in the library's menus.
menu-export-clips = Export selected clips
# Hides the clip and silences it without deleting it.
menu-deactivate = Deactivate clip
# Shortens the clip by its ends.
menu-trim-clip = Trim clip
# Puts another file in a video clip's place.
menu-replace-clip = Replace clip
# Puts another file in a sound's place.
menu-replace = Replace
# Undoes the colours a LUT gave the clip.
menu-restore-lut = Restore LUT
# Finds the clip's file again after it was moved. Also in the library's menus.
menu-link-media = Link to media
# Shows the file in Finder or the file manager. Also in the library's menus.
menu-open-file = Open file location
# Opens a submenu that moves the clip over or under the ones it overlaps.
menu-arrange = Arrange
# Under Arrange. One step up.
menu-bring-forward = Bring forward
# Under Arrange. One step down.
menu-send-backward = Send backward
# Under Arrange. Over all the others.
menu-bring-to-front = Bring to front
# Under Arrange. Under all the others.
menu-send-to-back = Send to back
# Opens the settings of the effects on the clip.
menu-edit-effects = Edit effects
# Opens a submenu that sets the marked range. A noun: a stretch of the timeline.
menu-range = Range
# Under Range. Puts its start where the picked clips start. Unlike
# action-mark-in, which puts it at the playhead.
menu-range-in = Set in
# Under Range. Puts its end where the picked clips end. Unlike
# action-mark-out, which puts it at the playhead.
menu-range-out = Set out
# Opens a submenu that works out the clip's finished frames ahead of time; a plain row on some clips.
menu-render = Render
# Under Render. Quickly, as a small picture.
menu-render-preview = Preview
# Under Render. In the finished video's own size.
menu-render-full = Full

## The menus of the other kinds of clip

# A sound's menu. Opens how loud it is.
menu-volume = Volume
# A sound's menu. Opens how fast it plays.
menu-speed = Speed
# A sound's menu. Opens how it comes up at its start and goes away at its end.
menu-fade = Fade
# A sound's menu. Starts marking the beats of the music by hand. A noun.
menu-beat = Beat
# A sound's menu. Finds the beats of the music and marks them all.
menu-auto-beats = Auto beats
# A title's menu. Opens its words.
menu-edit-text = Edit text
# A title's menu. Opens how it looks. A noun.
menu-style = Style
# An effect's menu. Opens its settings.
menu-edit-effect = Edit effect
# A filter's menu. Opens its settings.
menu-edit-filter = Edit filter
# An adjustment's menu. Opens its settings.
menu-edit-adjust = Edit adjustment

## The menus of the timeline's gaps and tracks

# Menu of the empty space between two clips. Moves the later clips up to it.
menu-close-gap = Close gap
# A track's menu.
menu-add-video-track = Add video track
# A track's menu.
menu-add-audio-track = Add audio track
# A track's menu. A track for titles.
menu-add-text-track = Add text track
# A track's menu.
menu-rename-track = Rename track
# A track's menu. Plays its sound alone, with the other tracks silent.
menu-solo-track = Solo track
# A track's menu.
menu-delete-track = Delete track

## The menus of the library

# Makes a folder and puts what is picked in it.
menu-new-folder-with = New folder with selected item
# Makes a smaller copy of the video that plays more easily.
menu-make-proxy = Make proxy
# Stops making the smaller copy, or lets go of it.
menu-cancel-proxy = Cancel proxy
# Gives a folder or a project another name.
menu-rename = Rename
# Makes an empty folder.
menu-new-folder = New folder
# Opens a submenu of what to put the files in order by.
menu-sort = Sort
# Under Sort. By the files' names.
menu-sort-name = Name
# Under Sort. By how long the files play.
menu-sort-duration = Duration

## Rows that do nothing yet

# A small badge beside a row the app cannot do yet. One short word, as in "coming later".
menu-later = Later
# A notice, after a click on such a row. $name is the row's own name, such as Trim clip.
menu-not-built = { $name } is not built yet
