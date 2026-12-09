import SwiftUI

/// The project's limiter and loudness target, as the desktop's Export
/// dialog offers them. Export carries them and playback follows them, so
/// they are the project's own and each change is one undo step.
struct MasteringRows: View {
    let model: EditorModel

    private static let ceilings = limiterCeilings()
    private static let targets = loudnessTargets()

    var body: some View {
        let now = model.reading("mastering", or: Mastering(ceiling: -1, loudness: nil)) {
            try $0.mastering()
        }
        VStack(spacing: 20) {
            row("Limiter") {
                Picker("Limiter", selection: Binding(
                    get: { now.ceiling },
                    set: { set(Mastering(ceiling: $0, loudness: now.loudness)) }
                )) {
                    ForEach(Self.ceilings, id: \.self) { ceiling in
                        Text("\(Self.number(ceiling)) dBTP").tag(Float?.some(ceiling))
                    }
                    Text("Off").tag(Float?.none)
                }
            }
            row("Loudness") {
                Picker("Loudness", selection: Binding(
                    get: { now.loudness },
                    set: { set(Mastering(ceiling: now.ceiling, loudness: $0)) }
                )) {
                    Text("As mixed").tag(Float?.none)
                    ForEach(Self.targets, id: \.self) { target in
                        Text("\(Self.number(target)) LUFS").tag(Float?.some(target))
                    }
                }
            }
        }
    }

    private func set(_ mastering: Mastering) {
        model.edit { try $0.setMastering(mastering: mastering) }
    }

    private func row<Choice: View>(
        _ title: String, @ViewBuilder picker: () -> Choice
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.footnote)
                .foregroundStyle(Palette.muted)
            picker().pickerStyle(.segmented)
        }
    }

    static func number(_ value: Float) -> String {
        value == value.rounded() ? String(Int(value)) : String(format: "%.1f", value)
    }
}
