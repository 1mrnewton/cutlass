import Observation
import SwiftUI

/// The sticker sets Cutlass offers for download, as the desktop's Stickers
/// shelf lists them: Download, Update or Remove for each. Rust fetches the
/// signed list, checks every file and reads a set onto the shelf when it
/// lands; this only holds what to draw. One for the app, so a download goes
/// on while the panel is closed.
@Observable
final class StickerSetShelf {
    static let shared = StickerSetShelf()

    /// The sets offered, then any on this phone the list no longer names.
    private(set) var cards: [StickerSetCard] = []
    /// A fresh list is on its way.
    private(set) var looking = false
    /// The last try for a fresh list failed; the cards are the kept list's.
    private(set) var offline = false
    /// The set downloading and how far it is, 0 to 1.
    private(set) var downloading: (id: String, fraction: Double)?
    /// Raised whenever the shelf's stickers change, so a panel reads them
    /// again.
    private(set) var generation = 0

    private var listener: JobListener?
    private var fresh = false

    /// The panel opened: show what is kept, and ask for a fresh list once
    /// per launch, or again after it failed.
    func appear() {
        reread()
        if !fresh, !looking { refresh() }
    }

    /// Ask for a fresh list.
    func refresh() {
        looking = true
        let root = Places.root
        Task.detached(priority: .utility) {
            let came = (try? refreshStickerSetList(root: root)) != nil
            let cards = stickerSetCards(root: root)
            await MainActor.run {
                self.looking = false
                self.fresh = came
                self.offline = !came
                self.cards = cards
            }
        }
    }

    /// Download set `id`, or its update. `model` says how it went.
    func download(_ id: String, model: EditorModel) {
        guard downloading == nil else { return }
        downloading = (id, 0)
        let listener = JobListener { fraction in
            Task { @MainActor in
                guard let now = self.downloading else { return }
                self.downloading = (now.id, fraction)
            }
        }
        self.listener = listener
        let root = Places.root
        let name = cards.first { $0.id == id }?.name ?? id
        Task.detached(priority: .userInitiated) {
            let result = Result { try downloadStickerSet(root: root, id: id, progress: listener) }
            let cards = stickerSetCards(root: root)
            await MainActor.run {
                self.downloading = nil
                self.listener = nil
                self.cards = cards
                switch result {
                case let .success(landed):
                    if landed {
                        self.generation += 1
                        model.say("\(name) is on the sticker shelf")
                    }
                case let .failure(error): model.show(error)
                }
            }
        }
    }

    /// Stop the download; nothing of it is kept.
    func stop() {
        listener?.stop()
    }

    /// Take set `id` off this phone. Projects keep the stickers they placed.
    func remove(_ id: String, model: EditorModel) {
        let root = Places.root
        Task.detached(priority: .userInitiated) {
            let result = Result { try removeStickerSet(root: root, id: id) }
            let cards = stickerSetCards(root: root)
            await MainActor.run {
                self.cards = cards
                self.generation += 1
                if case let .failure(error) = result { model.show(error) }
            }
        }
    }

    private func reread() {
        let root = Places.root
        Task.detached(priority: .utility) {
            let cards = stickerSetCards(root: root)
            await MainActor.run { self.cards = cards }
        }
    }
}

/// Under the sticker tiles: the sets Cutlass offers, each with Download,
/// Update or Remove. With none listed it says why; offline it says so
/// quietly under the sets on this phone.
struct StickerSetsSection: View {
    let model: EditorModel
    let shelf: StickerSetShelf
    /// The set whose download waits for a yes, on a connection that costs.
    @State private var asked: StickerSetCard?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Sticker sets")
                .font(.footnote.weight(.semibold))
                .padding(.top, 12)
            if shelf.cards.isEmpty {
                HStack(spacing: 10) {
                    Text(emptyMessage)
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.55))
                    if !shelf.looking {
                        Button("Try again") { shelf.refresh() }
                            .font(.footnote)
                    }
                }
            } else {
                ForEach(shelf.cards, id: \.id) { card in row(card) }
                if shelf.offline {
                    Text("Offline: showing the sets kept on this phone.")
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.45))
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .alert("Download \(asked?.name ?? "")?", isPresented: Binding(
            get: { asked != nil }, set: { if !$0 { asked = nil } }
        ), presenting: asked) { card in
            Button(Connection.now.download) { shelf.download(card.id, model: model) }
            Button("Not now", role: .cancel) {}
        } message: { card in
            Text(Connection.now.asking("It is \(Self.size(card.bytes))."))
        }
    }

    private var emptyMessage: String {
        if shelf.looking { return "Looking for sticker sets…" }
        if shelf.offline {
            return "Sticker sets download from cutlass.sh. Connect to the internet and try again."
        }
        return "No sticker sets are offered yet."
    }

    private func row(_ card: StickerSetCard) -> some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(card.name).font(.footnote)
                Text(meta(card))
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.55))
                    .lineLimit(2)
                if let now = shelf.downloading, now.id == card.id {
                    ProgressView(value: now.fraction)
                        .tint(Palette.accent)
                }
            }
            Spacer(minLength: 8)
            if let now = shelf.downloading, now.id == card.id {
                Button("Stop") { shelf.stop() }
                    .font(.footnote)
            } else {
                if !card.installed || card.update {
                    Button(card.installed ? "Update" : "Download") {
                        // The row says how large it is; only a connection
                        // that costs something is worth a question.
                        if Connection.now.cost.words == nil {
                            shelf.download(card.id, model: model)
                        } else {
                            asked = card
                        }
                    }
                    .font(.footnote.weight(.semibold))
                    .disabled(shelf.downloading != nil)
                }
                if card.installed {
                    Button("Remove", role: .destructive) { shelf.remove(card.id, model: model) }
                        .font(.footnote)
                }
            }
        }
        .padding(.vertical, 4)
        .accessibilityElement(children: .contain)
    }

    private func meta(_ card: StickerSetCard) -> String {
        var parts: [String] = []
        if card.stickers > 0 { parts.append("\(card.stickers) stickers") }
        if card.bytes > 0, !card.installed || card.update { parts.append(Self.size(card.bytes)) }
        if !card.license.isEmpty {
            parts.append(card.author.isEmpty ? card.license : "\(card.license) by \(card.author)")
        }
        return parts.joined(separator: " · ")
    }

    /// KB under a megabyte, else MB, as the desktop shows it.
    private static func size(_ bytes: UInt64) -> String {
        if bytes < 1_000_000 { return "\((bytes + 999) / 1000) KB" }
        return String(format: "%.1f MB", Double(bytes) / 1_000_000)
    }
}
