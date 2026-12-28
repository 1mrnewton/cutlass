# What was just done, said in a notice at the window's foot for a few seconds. Keep each
# to one short line.

# When a project opens after the app or the computer stopped suddenly. Cutlass is the
# app's name.
notice-recovered = Cutlass did not close last time; this is the project as it was last saved
# The first of a few sentences that follow one another, when a project opens.
notice-damaged = Part of this project was damaged.
# After notice-damaged. $files are files, with commas between them.
notice-damaged-copy = Read from the last good copy: { $files }.
# After notice-damaged. $files are files, with commas between them, whose content is gone.
# What could still be read is in a file of the same name with .damaged after it.
notice-damaged-lost = Lost, and started empty: { $files }. What was left is kept beside each, ending in .damaged.
# After notice-damaged. $files are files, with commas between them, that the project no
# longer uses.
notice-damaged-left-out = Left out of the project, and left as it is on disk: { $files }.
# The last of those sentences.
notice-damaged-check = Check the project before you go on.
# The project could not be written to the disk. $error is why.
notice-save-failed = Could not save: { $error }
# $name is a preset or a picture file.
notice-saved = Saved { $name }
# $name is a file or a folder of the library, or a project.
notice-deleted = Deleted { $name }
# $count files were taken out of the library.
notice-deleted-items =
    { $count ->
        [one] Deleted { $count } item
       *[other] Deleted { $count } items
    }
# $name is a project. Trash is Cutlass's own: use the word of home-tab-trash.
notice-project-trashed = Moved { $name } to Trash
# $name is a project, brought back from Trash.
notice-project-restored = Restored { $name }
# Every project in Trash was deleted for good.
notice-trash-emptied = Trash is empty now
# $name is a file or folder of the library, $place the folder it is in now.
notice-moved = Moved { $name } to { $place }
# $name is a file or folder of the library. All is the library's first page, which shows
# everything.
notice-moved-top = Moved { $name } to All
# A clip's missing file was found again. $name is the file.
notice-linked = Linked to { $name }
# The missing file of several clips was found again. $count is how many entries of the
# project's media it stands for, always more than one. $name is the file.
notice-linked-many =
    { $count ->
        [one] Linked { $count } material to { $name }
       *[other] Linked { $count } materials to { $name }
    }
# A clip plays another file now. $name is the file.
notice-replaced = Replaced with { $name }
# $name is a file, now in the project.
notice-imported = Imported { $name }
# Yours is the page of the library with the user's own stickers.
notice-stickers-added =
    { $count ->
        [one] Added { $count } sticker to Yours
       *[other] Added { $count } stickers to Yours
    }
# Apply to all: the other clips of the track now have this clip's background.
notice-background-given =
    { $count ->
        [one] { $count } clip took the background
       *[other] { $count } clips took the background
    }
# Apply to all: the other clips of the track now have the same colour around the picture.
notice-canvas-given =
    { $count ->
        [one] { $count } clip took the canvas colour
       *[other] { $count } clips took the canvas colour
    }
# Apply to all: the other clips of the track now have this clip's corrections of light and
# colour.
notice-colour-given =
    { $count ->
        [one] { $count } clip took this clip's colour
       *[other] { $count } clips took this clip's colour
    }
# After Recover audio.
notice-sound-back = The clip has its sound again
# $name is the file they came from.
notice-captions-added =
    { $count ->
        [one] Added { $count } caption from { $name }
       *[other] Added { $count } captions from { $name }
    }
# After colour correction looked at a clip and found its light and colour right.
notice-no-correction = The picture needs no correction
# $name is the finished file.
notice-exported = Exported { $name }
# A file was written, without a part of the edit. $done is one of the messages such as
# "Exported film.mp4", $unmade says what is missing from it.
notice-done-but = { $done }, but { $unmade }

## Settings, files and history

# The library's files are in the order of their names now.
notice-sorted-name = Sorted by name
# The library's files are in the order of their length now.
notice-sorted-duration = Sorted by duration
# After the user chose to forget every step that Undo could take back.
notice-history-cleared = Undo history cleared
# $path is the finished file with its folder.
notice-template-exported = Exported the template to { $path }
# $path is the text file the app's log was written to, with its folder.
notice-log-saved = Saved the log to { $path }
