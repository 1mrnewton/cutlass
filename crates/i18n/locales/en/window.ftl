# The window itself: the bar at its top and its own buttons on Windows and Linux, and
# what it says outside itself.

## The bar at the window's top

# Over the button that opens the assistant, the chat inside the app that edits when asked
# to. $keys is its shortcut, such as Ctrl+J.
window-assistant-tip = Ask Cutlass to edit ({ $keys })
# Over the window's own button on Windows and Linux. Use the word of Windows.
window-minimize = Minimize
# Over the window's own button on Windows and Linux. Use the word of Windows.
window-maximize = Maximize
# Over the window's own button when the window fills the screen: makes it smaller again.
# Use the words of Windows.
window-restore = Restore Down
# What a screen reader calls the window's own close button.
window-close = Close the window

## When the graphics driver restarted. The system shows these in a box, as the window
## can show nothing of its own by then.

# The title of that box. The graphics driver restarted while Cutlass was open, and
# Cutlass can only close. Cutlass is the app's name: leave it as it is. Keep it to a
# few words.
window-graphics-lost = Cutlass has to close
# The text of that box when the open project was saved first. A few plain sentences.
# Cutlass is the app's name: leave it as it is.
window-graphics-lost-saved = The graphics driver stopped and restarted, so Cutlass can no longer draw. Your project is saved. Open Cutlass again to go on. If this keeps happening, update the graphics driver.
# The text of that box when the latest changes could not be saved first. The same
# sentences as window-graphics-lost-saved but the second.
window-graphics-lost-unsaved = The graphics driver stopped and restarted, so Cutlass can no longer draw. Your latest changes could not be saved. Open Cutlass again to go on. If this keeps happening, update the graphics driver.
# The text of that box when the window ended before it could save and the last changes
# were still waiting to be saved. The same sentences as window-graphics-lost-saved but
# the second.
window-graphics-lost-maybe-unsaved = The graphics driver stopped and restarted, so Cutlass can no longer draw. Changes from the last moment may not be saved. Open Cutlass again to go on. If this keeps happening, update the graphics driver.
