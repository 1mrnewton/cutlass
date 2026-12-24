# The settings window. It is 500 points wide inside. The name of a row stands at the
# row's left, and a field or a few choices follow it: one or two words fit best.

# The window's title.
settings-title = Settings
# A tab, the first of three side by side at the top. One short word each.
settings-tab-general = General
# A tab. The assistant is the chat inside Cutlass that edits when asked to.
settings-tab-assistant = Assistant
# A tab. The keys that run commands.
settings-tab-shortcuts = Shortcuts

## The General page

# The name of the first row: the language Cutlass itself is shown in, not one spoken in a
# video. A list of languages is beside it. One word.
settings-language = Language
# The first choice in that list: use the computer's own language. $language is that
# language's name in the language itself, such as Deutsch. Keep it short.
settings-language-system = Follow the system ({ $language })
# In that list, in place of a language's own name when the computer has no font to draw
# it. $language is the language's code, such as ja. Keep it short.
settings-language-no-font = { $language } (needs a font)
# Shown over such a language in the list.
settings-language-no-font-hint = No font on this computer has the letters of this language. Install one, then open Cutlass again.

# A heading, over how the preview plays.
settings-playback = Playback
# A switch. When the end is reached, play again from the start.
settings-loop = Loop at the end
# A switch. The sound is heard while the user drags the playhead along the timeline.
settings-scrub-audio = Play sound while the playhead is dragged
# The name of a row. After it stand Off, 720p and 540p. One word.
settings-proxies = Proxies
# The first choice of that row: new projects make no proxies. One short word.
settings-proxies-off = Off
# Shown over the choices of that row. The smaller copy is the proxy; the viewer is the
# preview.
settings-proxies-hint = A new project makes a smaller copy of each clip larger than this for the viewer. Each project keeps its own choice in its settings.
# The name of a row: how good the picture of the preview is. The four choices after it
# are Full, High, Medium and Low.
settings-preview = Preview
# Preview quality, the best of four. One short word: the four stand side by side.
settings-quality-full = Full
# Preview quality, the second of four. One short word.
settings-quality-high = High
# Preview quality, the third of four. One short word.
settings-quality-medium = Medium
# Preview quality, the lowest of four. One short word.
settings-quality-low = Low
# The name of a row: what happens when the user moves the playhead during playback. In
# English it reads on into its two choices, "A seek keeps playing" or "A seek pauses". A
# plain name such as "When seeking" does as well.
settings-seek = A seek
# A choice after "A seek": playback goes on from the new place.
settings-seek-plays = keeps playing
# A choice after "A seek": playback stops there.
settings-seek-pauses = pauses
# A heading, over two switches that show or hide the panels at the window's sides.
settings-panels = Panels
# A switch: the panel at the left, with the media, texts and effects to add.
settings-panel-library = Library
# A switch: the panel at the right, with the settings of what is selected.
settings-panel-inspector = Inspector
# A heading, over how files are brought into a project. A noun.
settings-import = Import
# A switch.
settings-import-copy = Copy imported files into the project
# Under that switch: what happens while it is off. The files are then not copied.
settings-import-note = Off, the project points at each file where it is.
# A heading, over the model that writes down what is said in a video.
settings-speech = Speech
# The name of a row: which speech model is used. The names of the models follow.
settings-speech-model = Model
# The name of a row: the language spoken in the videos, not the app's own, whose row is on
# the same page. Unlike settings-language. Keep it short.
settings-speech-language = Spoken language
# The first choice in that list: the model finds out by itself which language is spoken.
settings-speech-detect = Tell from the speech
# What the speech model Parakeet is good at. It hears only English.
settings-speech-parakeet = English only. The fastest.
# What the speech model Whisper is good at.
settings-speech-whisper = About a hundred languages.
# Under the choice of speech model. $about is one of the two messages before this one, a
# whole sentence with its full stop. $size is a number such as 1.6. $license is the name
# of the model's license, such as MIT License, which is not translated.
settings-speech-note = { $about } { $size } GB, downloaded the first time it is needed, under the { $license }.
# A heading. A codec packs video into a file; the computer's chips can do it too.
settings-hardware = Hardware codecs
# A switch. To decode is to read a video file. The system is macOS, Windows or Linux.
settings-hardware-decode = Decode with the system codecs
# A switch. To encode is to write a video file.
settings-hardware-encode = Encode with the system codecs
# Under the two switches: a change is used from the next start of Cutlass on.
settings-hardware-note = These take effect when Cutlass opens again.
# A heading, over the switch for new versions of Cutlass.
settings-updates = Updates
# A switch.
settings-updates-check = Check for updates
# Under that switch. $version is the version that is running, such as 0.9.1. The second
# sentence is about the switch being off.
settings-updates-note = Cutlass { $version } looks for a new release once a day. Off, it never asks.

## The Assistant page

# A heading, over the language models the assistant can use.
settings-model = Model
# A switch: use a model that runs on this computer.
settings-model-local = Local model
# A switch: use a model on the internet.
settings-model-cloud = Cloud model (sends messages off this computer)
# The name of a row: the web address of the model's server.
settings-model-address = Address
# The name of a row: the name of the model to use, typed by the user.
settings-model-name = Model
# A small button after that field. It asks the server which models it has.
settings-model-find = Find models
# After Find models, when the server lists none. $command is what to type in a terminal.
# Ollama is a program's name.
settings-model-none = The server has no models yet. With Ollama, run: { $command }
# Under the local model's fields: what kind of address is wanted. Ollama and llama.cpp are
# names of programs.
settings-model-local-hint = A chat server on this computer, such as Ollama or llama.cpp.
# The name of a row: which company's service the cloud model is on.
settings-cloud-service = Service
# The second choice of that row, after Claude: any service that speaks the "chat
# completions" API that OpenAI began. Developers know it by its English name.
settings-cloud-chat = Chat completions
# The name of a row: the secret API key for the service. Not a key of the keyboard.
settings-cloud-key = Key
# In the empty field for that key.
settings-cloud-key-hint = Paste your API key
# What a screen reader calls that field.
settings-cloud-key-name = API key
# Under the field for the key. "It" is the key in the second sentence.
settings-cloud-note = Your own key, kept in its own file on this computer and sent only to this service. It is not a setting and the assistant never sees it.
# A small button: throw away the key, or the assistant's notes. Next to what it empties.
settings-forget = Forget
# A heading, over where the assistant may run the small programs it writes.
settings-code = Code
# A switch.
settings-code-local = Run code on this computer
# A switch, which cannot be turned on yet.
settings-code-online = Run code online
# Under the two switches.
settings-code-note = Running code online needs a Cutlass account, which is not available yet. Scripts run on this computer.
# A heading, over what the assistant remembers. Not the computer's memory.
settings-memory = Memory
# A switch. A conversation is one chat with the assistant.
settings-memory-on = Remember across conversations
# In the empty box for the notes.
settings-memory-hint = Notes the assistant reads at the start of every chat, such as how you like titles
# Under that box, about the notes.
settings-memory-note = Kept on this computer, with each project's chat. Sent to a model only as part of the chat.
# A heading. A turn is everything the assistant does for one message from the user.
settings-turns = Turns
# The name of a row: the most steps the assistant may take in one turn. A number follows.
settings-turns-steps = Steps a turn
# A heading. MCP is a standard for tools an assistant can use; the name stays as it is.
settings-servers = MCP servers
# In the empty field for a server's name.
settings-server-name = Name
# A choice for a server: it is reached at a web address. One short word.
settings-server-url = URL
# A choice for a server: it is a program on this computer. Also in the empty field for
# the path of that program. One short word.
settings-server-program = Program
# In the empty field for what is passed to the program when it starts.
settings-server-arguments = Arguments
# A small button at the end of a row: takes a server or a skill folder off the list.
settings-remove = Remove
# A button under the list of servers.
settings-server-add = Add server
# Read aloud by a screen reader: the switch that lets the assistant use this MCP server.
settings-server-use = Use this server
# A heading, over folders on this computer that teach the assistant new skills.
settings-skills = Skill folders
# A button under the list of those folders. It opens the system's window to pick one.
settings-skill-add = Add folder…

## The Shortcuts page
# The names of the commands are in action.ftl.

# A button at the top: every command gets its first keys back.
settings-shortcuts-reset = Reset shortcuts
# On a command's button after it was clicked, until the user presses the new keys.
settings-shortcut-press = Press keys…
# On the button of a command that has no keys. It speaks of the keys. One short word.
settings-shortcut-none = None
# A small button after a command's keys: takes them away. One short word.
settings-shortcut-clear = Clear
# Shown over the button with a command's keys.
settings-shortcut-hint = Click, then press the new keys
# A notice, after a command was given keys that another one had. $action and $other are
# names of commands, such as Split at the playhead. $keys is a shortcut, such as Cmd+B.
settings-shortcut-took = { $action } took { $keys } from { $other }
