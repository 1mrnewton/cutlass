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

## Questions the window asks

# A button under the question of dialog-save-failed: gives up the edits.
dialog-unsaved-quit = Quit without saving
# The title of a question asked on quitting while a movie is being written.
dialog-exporting = An export is running
# Under that title.
dialog-exporting-note = Quitting now stops the export, and its file is not kept.
# The button that answers that question: stops the export and quits the app.
dialog-exporting-quit = Stop and quit
# The title of a question: the assistant wants to change a setting or run something, and
# what it wants is listed under the title.
dialog-allow = Allow this?
# The button that says yes to that question.
dialog-allow-yes = Allow
# The button that says no to that question.
dialog-allow-no = Don't allow
# A question: the model that reads text aloud is not on this computer yet.
dialog-voice-model = Download the voice model?
# The title of a question. Use the words of menu-clear-undo-history.
dialog-clear-history = Clear undo history
# Under that title. Undo and Redo are the two commands: use the words of action-undo and
# action-redo. What was deleted from the project is also removed from the project's folder
# on the disk.
dialog-clear-history-note = Undo and Redo forget every step, the ones saved with the project too, and what was deleted from it leaves its folder. This cannot be undone.
# The button that answers that question: empties the undo history.
dialog-clear-history-yes = Clear
# The title of a question: a transition was dropped on a cut that has one already.
dialog-transition = Replace transition
# Under that title. $old and $new are names of transitions, such as Dissolve.
dialog-transition-note = This cut has { $old }. Replace it with { $new }?
# A box to tick under that question.
dialog-transition-never = Do not ask again
# The title of a question: the user chose Delete in the menu of a project.
dialog-delete-project = Delete project
# Under that title. $name is the project. Trash is Cutlass's own: use the word of
# home-tab-trash. The last sentence is about the files the user brought into the project
# from elsewhere on the computer.
dialog-delete-project-note = { $name } will move to Trash, where you can restore it. The original videos, sounds and pictures you imported will not be touched.
# Under the title home-delete-for-good. $name is the project.
dialog-delete-for-good-note = { $name } and everything in its folder will be deleted. This cannot be undone. The original videos, sounds and pictures you imported will not be touched.
# Under the title home-trash-empty. $count is how many projects are in Trash.
dialog-empty-trash-note =
    { $count ->
        [one] { $count } project will be deleted for good. This cannot be undone. The original videos, sounds and pictures you imported will not be touched.
       *[other] { $count } projects will be deleted for good. This cannot be undone. The original videos, sounds and pictures you imported will not be touched.
    }
# The title of a dialog with one field, the project's name. Its button is menu-rename.
dialog-rename-project = Rename project
