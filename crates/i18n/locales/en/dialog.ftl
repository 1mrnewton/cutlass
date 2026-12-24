# The system's own dialogs: the ones that pick or save a file, and the box that asks when
# a save failed as the app closes.

## Picking and saving files

# The kind of file to pick, in the system's file dialog: a colour table in a .cube file.
dialog-lut-files = LUT
# The kind of file to pick, in the system's file dialog.
dialog-font-files = Fonts
# The kind of file to pick, in the system's file dialog: photos and other pictures.
dialog-picture-files = Pictures
# The kind of file to pick or save, in the system's file dialog. Cutlass is the app's
# name: leave it as it is.
dialog-template-files = Cutlass template
# The kind of file to pick, in the system's file dialog: captions, such as .srt.
dialog-caption-files = Subtitles
# The kind of file to pick, in the system's file dialog.
dialog-sticker-files = Stickers
# The kind of file to save, in the system's file dialog: plain text.
dialog-text-files = Text
# The name offered for a file, when a template without a name is saved to one. A noun. No
# signs that a file's name cannot have, such as / or :.
dialog-template-name = Template
# The name offered for the finished video's file, when the project has no name. A noun. No
# signs that a file's name cannot have, such as / or :.
dialog-export-name = Export
# The name offered for the file of one saved frame, when the project has no name. A noun.
# No signs that a file's name cannot have, such as / or :.
dialog-still-name = Still
# The name offered for a copy of the app's log. The ending .txt is added to it. Cutlass is
# the app's name: leave it as it is. No signs that a file's name cannot have, such as / or :.
dialog-log-name = Cutlass log

## The box that asks when a save failed as the app closes

# The box's title.
dialog-save-failed = Could not save
# In the box. The reason follows it on a line of its own.
dialog-save-failed-note = Your latest edits are not saved. Quitting now loses them.
# A button of the box: tries the save once more.
dialog-save-again = Try Again
# The other button of the box: closes the app and loses the edits.
dialog-quit-unsaved = Quit Without Saving
