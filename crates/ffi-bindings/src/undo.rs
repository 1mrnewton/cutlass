//! Undo kept across a reopen for the phones, and Clear undo history, as on
//! the desktop's Edit menu.

use crate::{Editor, EditorError};

/// Whether Undo and Redo have a step to take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct UndoState {
    pub can_undo: bool,
    pub can_redo: bool,
}

/// What to ask before Clear undo history forgets every step.
#[uniffi::export]
#[must_use]
pub fn clear_undo_question() -> String {
    cutlass_ffi::CLEAR_UNDO_QUESTION.to_owned()
}

#[uniffi::export]
impl Editor {
    /// Whether Undo and Redo have a step to take, the saved ones included.
    pub fn undo_state(&self) -> Result<UndoState, EditorError> {
        self.run(|host| {
            let (can_undo, can_redo) = host.can_undo_redo();
            UndoState { can_undo, can_redo }
        })
    }

    /// Forget every undo and redo step, the ones saved with the project
    /// too, and write the project at once. Ask first
    /// ([`clear_undo_question`]).
    pub fn clear_undo_history(&self) -> Result<(), EditorError> {
        self.edit(cutlass_ffi::PhoneHost::clear_undo_history)
    }
}
