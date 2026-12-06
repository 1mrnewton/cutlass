import SwiftUI
import UIKit

extension EditorModel {
    /// The selected clip's chroma key at the playhead, when it has one.
    func chroma(_ clip: String) -> ClipChroma? {
        let at = playheadUs
        return reading("chroma:" + clip, atPlayhead: true, or: nil) {
            try $0.chroma(clipId: clip, atUs: at)
        }
    }

    func setChroma(_ clip: String, _ chroma: ClipChroma) {
        let at = playheadUs
        edit { try $0.setChroma(clipId: clip, atUs: at, chroma: chroma) }
    }
}

/// Chroma key: a colour to key out of the picture, then its strength,
/// shadow, feather and clean up. Rust builds the edit, keying a keyed
/// strength or shadow at the playhead; None takes the key off.
struct ChromaPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    /// The colours a screen is usually lit in, then a few more.
    private static let colors = ["#00ff00", "#00b140", "#0047bb", "#0000ff", "#ffffff", "#000000"]

    @State private var parts: [Double] = [0.5, 0, 0, 0]
    @State private var custom = Color.green

    private static let names = ["Strength", "Shadow", "Feather", "Clean up"]

    var body: some View {
        let _ = model.edits
        let chroma = model.chroma(clip)
        PanelFrame(title: "Chroma key", close: close) {
            VStack(spacing: 10) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        NoneTile(chosen: chroma == nil, size: 36) { put("") }
                        ForEach(Self.colors, id: \.self) { color in
                            SwatchTile(color: color, chosen: chroma?.color == color, size: 36) {
                                put(color)
                            }
                        }
                        ColorPicker("Other colour", selection: $custom, supportsOpacity: false)
                            .labelsHidden()
                            .frame(width: 36, height: 36)
                    }
                    .padding(4)
                }
                ForEach(0..<4, id: \.self) { index in
                    row(index, on: chroma != nil)
                }
            }
        }
        .onAppear { load(chroma) }
        // The key is read off the main thread: load it as it lands.
        .onChange(of: chroma) { _, chroma in load(chroma) }
        .onChange(of: custom) { _, color in put(Self.hex(color)) }
    }

    private func row(_ index: Int, on: Bool) -> some View {
        HStack(spacing: 12) {
            Text(Self.names[index])
                .font(.footnote)
                .frame(width: 68, alignment: .leading)
            Slider(value: $parts[index], in: 0...1) { editing in
                if !editing, let chroma = model.chroma(clip) { put(chroma.color) }
            }
            .tint(Palette.accent)
            .accessibilityLabel(Self.names[index])
            .accessibilityValue("\(Int((parts[index] * 100).rounded())) percent")
            Text("\(Int((parts[index] * 100).rounded()))")
                .font(.footnote.monospacedDigit())
                .frame(width: 32, alignment: .trailing)
        }
        .disabled(!on)
        .opacity(on ? 1 : 0.4)
    }

    private func load(_ chroma: ClipChroma?) {
        guard let chroma else { return }
        parts = [chroma.strength, chroma.shadow, chroma.feather, chroma.cleanUp]
    }

    private func put(_ color: String) {
        model.setChroma(
            clip,
            ClipChroma(
                color: color, strength: parts[0], shadow: parts[1], feather: parts[2],
                cleanUp: parts[3]))
    }

    /// `#rrggbb` of a picked colour.
    private static func hex(_ color: Color) -> String {
        var red: CGFloat = 0
        var green: CGFloat = 0
        var blue: CGFloat = 0
        UIColor(color).getRed(&red, green: &green, blue: &blue, alpha: nil)
        func byte(_ part: CGFloat) -> Int { Int((min(max(part, 0), 1) * 255).rounded()) }
        return String(format: "#%02x%02x%02x", byte(red), byte(green), byte(blue))
    }
}
