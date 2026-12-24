import SwiftUI

/// The speech model captions are heard with, and its language, as the
/// desktop's Settings, Speech offers them: Parakeet hears English and is
/// the fastest, Whisper hears about a hundred languages. Each downloads
/// the first time it is needed, after its own question. The choice is
/// kept in the Cutlass folder's settings, as on the desktop.
struct SpeechModelSheet: View {
    @Environment(\.dismiss) private var dismiss
    @State private var models: [SpeechModelCard] = []
    @State private var choice = SpeechChoice(model: "", language: "")
    @State private var failed: String?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(models, id: \.id) { model in
                        Button { pick(model.id, language: "") } label: { row(model) }
                            .accessibilityAddTraits(model.id == choice.model ? .isSelected : [])
                    }
                } footer: {
                    Text("Downloaded the first time captions need it.")
                }
                if let model = models.first(where: { $0.id == choice.model }), model.languages.count > 1 {
                    Section("Language") {
                        Picker("Language", selection: Binding(
                            get: { choice.language },
                            set: { pick(model.id, language: $0) }
                        )) {
                            Text("Tell from the speech").tag("")
                            ForEach(model.languages, id: \.code) { language in
                                Text(language.name).tag(language.code)
                            }
                        }
                        .pickerStyle(.navigationLink)
                    }
                }
                if let failed {
                    Text(failed).font(.footnote).foregroundStyle(.red)
                }
            }
            .navigationTitle("Speech model")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .onAppear(perform: load)
    }

    private func row(_ model: SpeechModelCard) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(model.name).foregroundStyle(Palette.text)
                Text(model.note + " " + (model.ready
                    ? "On this phone."
                    : String(format: "%.1f GB to download.", Double(model.bytes) / 1e9)))
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                Text(model.license)
                    .font(.caption2)
                    .foregroundStyle(Palette.muted)
            }
            Spacer()
            if model.id == choice.model {
                HugeIcon("done").foregroundStyle(Palette.accent)
            }
        }
        .contentShape(Rectangle())
    }

    private func load() {
        models = speechModels(root: Places.root)
        choice = speechChoice(root: Places.root)
    }

    private func pick(_ model: String, language: String) {
        let wanted = SpeechChoice(model: model, language: language)
        do {
            try setSpeechChoice(root: Places.root, choice: wanted)
            failed = nil
        } catch let EditorError.Failed(message) {
            failed = message
        } catch {
            failed = error.localizedDescription
        }
        load()
    }
}
