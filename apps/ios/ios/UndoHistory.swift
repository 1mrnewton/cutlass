import SwiftUI

extension EditorModel {
    /// Forget every undo and redo step, the ones saved with the project
    /// too, as the desktop's Edit, Clear undo history does. Ask first.
    func clearUndoHistory() {
        pause()
        edit({ try $0.clearUndoHistory() }, then: { [weak self] _ in
            self?.say("Undo history cleared")
        })
    }
}

/// Clear undo history, offered on a long press of Undo, and the desktop's
/// question before it forgets every step.
struct ClearUndoMenu: ViewModifier {
    let model: EditorModel
    @State private var asking = false

    func body(content: Content) -> some View {
        content
            .contextMenu {
                Button("Clear undo history…", role: .destructive) { asking = true }
            }
            .alert("Clear undo history", isPresented: $asking) {
                Button("Clear", role: .destructive) { model.clearUndoHistory() }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text(clearUndoQuestion())
            }
    }
}
