# Work that runs in the background. A strip at the window's foot shows its name and,
# after a colon, what it is doing just now: "Transcribe: Listening".

## Names. The name of the command that started it, or a noun. Keep it short.

# Writes the finished video to a file.
job-export = Export
# Finds a clip's missing file again.
job-link = Link
# Puts another file in a clip's place.
job-replace = Replace
# Brings a file into the project.
job-import = Import
# Writes down what is said in a clip, as captions.
job-transcribe = Transcribe
# Hears a clip again and writes its captions anew.
job-rerun-captions = Re-run captions
# Cuts the video at each change of scene.
job-split-scenes = Split scenes
# Saves one frame as a picture.
job-still = Still
# Makes a copy of a whole project.
job-duplicate = Duplicate project

## What it is doing just now

# The user pressed Cancel; the work ends in a moment.
job-stopping = Stopping
# $file is the file being written.
job-writing = Writing { $file }
# The model is hearing the speech of a clip.
job-listening = Listening
# Captions. $language is a language's name.
job-translating = Translating into { $language }
# Looks for the changes of scene in a video.
job-looking-for-cuts = Looking for cuts
# The model that writes down what is said.
job-speech-loading = Loading the speech model
# It takes up to a minute, once.
job-speech-first = Getting the speech model ready on this device, the first time only

## Beside a running or a finished job

# On the bar of a running job. $percent is a whole number from 0 to 100, $time a wait such
# as "40 s" or "3 min". Write the percent sign as your language does.
job-progress = { $percent }%, about { $time } left
# A wait or a length of time in seconds, a whole number. s is the sign of the second.
job-seconds = { $count } s
# A wait or a length of time in minutes, a whole number. min is the short form of minutes.
job-minutes = { $count } min
# The title over the reason a job stopped. $job is one of the names of this file, such as
# Export.
job-failed = { $job } failed
