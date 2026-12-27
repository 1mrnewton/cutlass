# The assistant's panel, which takes the inspector's place while it is open: a chat in which the user asks Cutlass to edit the project, sees each step it takes and reads its answers. Cutlass is the app's name and is never translated.

## The head of the panel

# The panel's title, at its top left. The assistant is the chat inside Cutlass that edits
# when asked to. Use the word of settings-tab-assistant. One word.
assistant-title = Assistant
# Over the small button with a cross at the panel's top right, when the mouse rests on it:
# closes the panel. Use the word of assistant-title.
assistant-close = Close the assistant
# A small button at the panel's top right, beside the cross: empties the conversation and
# starts a new one. A noun with its adjective, not a sentence. It shares the line with the
# title: two short words.
assistant-new-chat = New chat

## The conversation

# In the empty conversation, before anything is asked; there is room for a few lines.
# Cutlass is the app's name: leave it as it is. A turn is one request of the user and
# everything the assistant does to answer it. Undo turn is the button assistant-undo-turn:
# use its words. An undo step is what action-undo takes back at once: use the glossary's
# word for undo.
assistant-intro = Cutlass reads the project and edits it with its tools. Each edit is one undo step, and Undo turn takes a whole turn back.
# Beside a turning wheel at the foot of the conversation, while the assistant thinks or
# edits. Keep the … at the end.
assistant-working = Working…
# A small button under a question the assistant asks in the conversation: it wants to
# change a setting or run something and waits for the user's yes. A command (verb). The
# same button as dialog-allow-yes, in the chat and not in a dialog: use its words.
assistant-allow = Allow
# The small button beside assistant-allow: says no to that question. The same button as
# dialog-allow-no: use its words.
assistant-deny = Don't allow
# Under that question, in the place of the two buttons, once the user said yes: what was
# answered. One or two words, the form of assistant-allow that says it is done.
assistant-allowed = Allowed
# The same, in red, once the user said no. The form of assistant-deny that says it is
# done.
assistant-not-allowed = Not allowed

## The foot of the panel

# A small button over the box to type in, shown after a turn of the assistant changed the
# project: takes back all the edits of that turn at once. A command (verb with its
# object). A turn is one request of the user and everything the assistant did to answer
# it. Use the glossary's word for undo. Two or three short words.
assistant-undo-turn = Undo turn
# Over the button assistant-undo-turn, when the mouse rests on it. Undo is the command of
# the Edit menu, action-undo: use its word.
assistant-undo-turn-tip = Put the project back to how the assistant's last turn found it. Undo brings its edits back.
# In grey in the empty box to type in, at the panel's foot. Cutlass is the app's name:
# leave it as it is. Keep the … at the end. One line of the panel: about 35 letters.
assistant-hint = Ask Cutlass to edit…
# What a screen reader calls that box. A noun: the message the user writes to the
# assistant.
assistant-message = Message
# The button under the box, at its right: sends what was typed to the assistant. A command
# (verb), one short word.
assistant-send = Send
# The button in the place of assistant-send while the assistant works: makes it stop at
# once. A command (verb), one short word.
assistant-stop = Stop

## A block of program code in an answer of the assistant

# A small button at the top right of a block of program code in an answer: puts the
# block's code on the clipboard. A command (verb), one short word.
assistant-code-copy = Copy
# Over the button assistant-code-copy, when the mouse rests on it. The code is the program
# text in the block.
assistant-code-copy-tip = Copy the code
