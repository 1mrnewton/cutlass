import SwiftUI

extension EditorModel {
    /// The effect clip's own controls at the playhead; nil when it is not
    /// an effect.
    func effectControls(_ clip: String) -> [EffectControl]? {
        (try? editor?.effectControls(clipId: clip, atUs: playheadUs)) ?? nil
    }

    func setEffectControl(_ clip: String, _ control: String, _ value: Double) {
        pause()
        edit { try $0.setEffectControl(clipId: clip, atUs: self.playheadUs, controlId: control, value: value) }
    }

    /// How many effects Save as preset keeps together.
    func effectPresetSize(_ clip: String) -> Int {
        Int((try? editor?.effectPresetSize(clipId: clip, atUs: playheadUs)) ?? 0)
    }

    func saveEffectPreset(_ clip: String, _ name: String) -> Bool {
        guard let editor else { return false }
        do {
            let saved = try editor.saveEffectPreset(clipId: clip, atUs: playheadUs, name: name)
            say("Saved \(saved) to Yours in Effects")
            return true
        } catch {
            show(error)
            return false
        }
    }

    func forgetEffectPreset(_ id: String) {
        guard let editor else { return }
        do {
            try editor.forgetEffectPreset(effectId: id)
        } catch {
            show(error)
        }
    }
}

/// An effect clip's Settings: a slider for each of its own controls, set at
/// the playhead as one undo step each, and Save as preset, which keeps it
/// with the effects it runs with on its clip under Yours for every project.
struct EffectSettingsPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    /// The slider values while a finger is on them, by control id.
    @State private var moving: [String: Double] = [:]
    @State private var name = ""
    @FocusState private var naming: Bool

    var body: some View {
        let _ = model.edits
        let _ = model.playheadUs
        PanelFrame(title: "Settings", close: close) {
            VStack(spacing: 12) {
                if let controls = model.effectControls(clip) {
                    if controls.isEmpty {
                        Text("This effect has no settings")
                            .font(.footnote)
                            .foregroundStyle(.white.opacity(0.6))
                    }
                    ScrollView {
                        VStack(spacing: 10) {
                            ForEach(controls, id: \.id) { control in
                                row(control)
                            }
                        }
                    }
                    .frame(maxHeight: 150)
                    .fixedSize(horizontal: false, vertical: true)
                    save
                } else {
                    Text("Select an effect clip to set it")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.6))
                        .frame(height: 64)
                }
            }
        }
    }

    private func row(_ control: EffectControl) -> some View {
        HStack(spacing: 12) {
            Text(control.name)
                .font(.footnote)
                .lineLimit(1)
                .frame(width: 84, alignment: .leading)
            Slider(
                value: Binding(
                    get: { moving[control.id] ?? control.value },
                    set: { moving[control.id] = $0 }),
                in: control.min...max(control.max, control.min + 0.0001)
            ) { editing in
                guard !editing, let value = moving[control.id] else { return }
                moving[control.id] = nil
                model.setEffectControl(clip, control.id, value)
            }
            .tint(Palette.accent)
            .accessibilityLabel(control.name)
            .accessibilityValue(control.label)
            Text(moving[control.id] == nil ? control.label : "…")
                .font(.footnote.monospacedDigit())
                .frame(width: 52, alignment: .trailing)
        }
        .contextMenu {
            Button("Reset") { model.setEffectControl(clip, control.id, control.default) }
        }
    }

    private var save: some View {
        let size = model.effectPresetSize(clip)
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                TextField("Preset name", text: $name)
                    .font(.footnote)
                    .focused($naming)
                    .submitLabel(.done)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
                Button("Save as preset") {
                    naming = false
                    if model.saveEffectPreset(clip, name) { name = "" }
                }
                .font(.footnote.weight(.semibold))
                .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty || size == 0)
            }
            if size > 1 {
                Text("Keeps the \(size) effects on this clip as one")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.55))
            }
        }
    }
}
