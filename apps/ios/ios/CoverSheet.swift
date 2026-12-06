import PhotosUI
import SwiftUI

extension EditorModel {
    func cover() -> ProjectCover? {
        reading("cover", or: nil) { try $0.cover() }
    }

    func setCoverFrame(_ time: Int64) {
        pause()
        edit { try $0.setCoverFrame(timeUs: time) }
        say("Cover saved")
    }

    func setCoverImage(_ url: URL) {
        let path = url.path
        edit { try $0.setCoverImage(path: path) }
        say("Cover saved")
    }

    func clearCover() {
        edit { try $0.clearCover() }
    }
}

/// Cover: the frame of the cut the project shows, picked by sliding the
/// playhead, or a picture from the library cut to the canvas. Rust draws
/// the cover file as the desktop does, and export gives it to the movie.
struct CoverSheet: View {
    let model: EditorModel
    let close: () -> Void

    private enum Page: String, CaseIterable { case frame = "Frame", picture = "Picture" }

    @State private var page = Page.frame
    @State private var picked: [PhotosPickerItem] = []
    @State private var choosing = false

    var body: some View {
        let _ = model.edits
        NavigationStack {
            VStack(spacing: 16) {
                Picker("Cover", selection: $page) {
                    ForEach(Page.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                switch page {
                case .frame: frame
                case .picture: picture
                }
                Spacer(minLength: 0)
            }
            .padding(16)
            .background(Color(white: 0.08))
            .navigationTitle("Cover")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close", action: close)
                }
                if model.cover() != nil {
                    ToolbarItem(placement: .destructiveAction) {
                        Button("Remove") { model.clearCover() }
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
        // The Frame page shows the still at the playhead.
        .onAppear { model.holdStill() }
        .onDisappear { model.releaseStill() }
        .photosPicker(
            isPresented: $choosing, selection: $picked, maxSelectionCount: 1, matching: .images,
            preferredItemEncoding: .current)
        .onChange(of: picked) { _, items in usePicked(items) }
    }

    /// The preview at the playhead, a bar to slide it, and Save.
    private var frame: some View {
        VStack(spacing: 12) {
            ZStack {
                Color.black
                if let picture = model.picture {
                    Image(decorative: picture, scale: 1)
                        .resizable()
                        .aspectRatio(model.canvasAspect, contentMode: .fit)
                }
            }
            .aspectRatio(model.canvasAspect, contentMode: .fit)
            .frame(maxHeight: 300)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            Slider(
                value: Binding(
                    get: { Double(model.playheadUs) },
                    set: { model.seek(Int64($0)) }),
                in: 0...Double(max(model.durationUs - 1, 1))
            )
            .tint(Palette.accent)
            .accessibilityLabel("Cover frame")
            Text(clock(timeUs: model.playheadUs))
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.white.opacity(0.6))
            Button {
                model.setCoverFrame(model.playheadUs)
            } label: {
                Text("Save this frame")
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity, minHeight: 40)
                    .background(Palette.accent, in: RoundedRectangle(cornerRadius: 8))
                    .foregroundStyle(.black)
            }
        }
    }

    /// The cover now, and a button to pick a picture for it.
    private var picture: some View {
        VStack(spacing: 12) {
            ZStack {
                Color(white: 0.14)
                if case .picture = model.cover(), let image = model.coverImage {
                    Image(uiImage: image).resizable().scaledToFit()
                } else {
                    Text("A picture from your library, cut to the canvas")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.55))
                        .multilineTextAlignment(.center)
                        .padding()
                }
            }
            .aspectRatio(model.canvasAspect, contentMode: .fit)
            .frame(maxHeight: 300)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            Button { choosing = true } label: {
                Text("Choose a picture")
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity, minHeight: 40)
                    .background(Palette.accent, in: RoundedRectangle(cornerRadius: 8))
                    .foregroundStyle(.black)
            }
        }
    }

    private func usePicked(_ items: [PhotosPickerItem]) {
        guard let item = items.first else { return }
        picked = []
        Task {
            do {
                let file = try await PickedFile.load(item)
                model.setCoverImage(file)
                model.afterSent { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
            } catch {
                model.show(error)
            }
        }
    }
}
