import Photos
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// A clip picked for one place of a template.
struct PlacePick {
    /// The place's number, from 0, in fill order.
    let place: UInt32
    /// The item's id, the same for one item in several places.
    let id: String
    let media: PickedMedia
}

/// A template's places while clips are picked for them. The rules (which
/// place a tap fills, linked places, what fits) are in Rust; this mirrors
/// their state so SwiftUI redraws.
@Observable
final class TemplatePlaces: Identifiable {
    private(set) var places: [PickPlace] = []
    /// The place the next tap fills; nil once all are filled.
    private(set) var current: Int?
    /// The library item in each place, for its picture, by id.
    @ObservationIgnored private var media: [String: PickedMedia] = [:]
    @ObservationIgnored private let pick: TemplatePick
    let template: TemplateSummary

    init(_ template: TemplateSummary) throws {
        self.template = template
        pick = try TemplatePick(root: Places.root, template: template.path)
        read()
    }

    /// What the library shows: one kind when every place takes only it.
    var kinds: MediaLibrary.Kinds {
        let takes = places.map { MediaLibrary.Kinds.taken(by: $0.takes) }
        guard let first = takes.first, takes.allSatisfy({ $0 == first }) else { return .all }
        return first
    }

    /// The clips picked so far, by place.
    var picked: [PlacePick] {
        places.enumerated().compactMap { index, place in
            guard let id = place.item, let media = media[id] else { return nil }
            return PlacePick(place: UInt32(index), id: id, media: media)
        }
    }

    func media(in place: PickPlace) -> PickedMedia? { place.item.flatMap { media[$0] } }

    /// The numbers, from 1, of the other places linked to the one at `index`.
    func linked(to index: Int) -> [Int] {
        guard let link = places[index].link else { return [] }
        return places.indices.filter { $0 != index && places[$0].link == link }.map { $0 + 1 }
    }

    func tap(_ asset: PHAsset) -> PlaceTap {
        tap(.library(asset, nil), id: asset.localIdentifier,
            video: asset.mediaType == .video, lengthUs: Int64(asset.duration * 1_000_000))
    }

    /// Put an item in the chosen place. Its length is not known when it
    /// comes from Files or the system picker; Rust checks it when it is read.
    func tap(_ item: PickedMedia, id: String, video: Bool, lengthUs: Int64? = nil) -> PlaceTap {
        media[id] = item
        defer { read() }
        return pick.tap(id: id, video: video, lengthUs: lengthUs)
    }

    /// Put an item picked where the places were not on screen in the first
    /// empty place that takes it.
    func putWhereItFits(_ item: PickedMedia, id: String) -> PlaceTap {
        media[id] = item
        defer { read() }
        return pick.putWhereItFits(id: id, video: item.isVideo, lengthUs: nil)
    }

    /// How many items fill every place, linked places sharing one.
    var separate: Int { Int(pick.separate()) }

    func choose(_ index: Int) { pick.choose(at: UInt32(index)); read() }
    func takeOut(_ index: Int) { pick.takeOut(at: UInt32(index)); read() }
    func replaceLinked() { pick.replaceLinked(); read() }
    func undo() { pick.undo(); read() }

    /// In how many places the item is.
    func count(_ id: String) -> Int { places.count { $0.item == id } }

    /// Whether the chosen place takes the item.
    func takes(_ asset: PHAsset) -> Bool {
        _ = current
        return pick.takes(
            video: asset.mediaType == .video, lengthUs: Int64(asset.duration * 1_000_000))
    }

    private func read() {
        places = pick.places()
        current = pick.current().map(Int.init)
    }
}

extension MediaLibrary.Kinds {
    /// A sticker place takes a still, so the library shows photos for it.
    static func taken(by takes: SlotKind) -> Self {
        switch takes {
        case .either: .all
        case .video: .videos
        case .photo, .sticker: .photos
        }
    }

    /// What the system's picker shows.
    var filter: PHPickerFilter {
        switch self {
        case .all: .any(of: [.images, .videos])
        case .videos: .videos
        case .photos: .images
        }
    }
}

extension PickedMedia {
    /// Whether the item is a video, as far as the system says.
    var isVideo: Bool {
        switch self {
        case let .library(asset, _): asset.mediaType == .video
        case let .system(item): item.supportedContentTypes.contains { $0.conforms(to: .movie) }
        case let .file(url): UTType(filenameExtension: url.pathExtension)?.conforms(to: .movie) == true
        }
    }
}

/// The places under the library, in fill order: each with its number, the
/// seconds it needs and, once filled, its clip. Linked places have a dot of
/// one color. A tap chooses a place; the next clip tapped goes in it.
struct PlacesBar: View {
    let places: TemplatePlaces
    let thumbnails: PHCachingImageManager
    let next: () -> Void

    static let height: CGFloat = 158
    private static let side: CGFloat = 60

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            row
            HStack(spacing: 12) {
                Text(hint)
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .lineLimit(2)
                Spacer(minLength: 0)
                Button(action: next) {
                    Text("Next")
                        .font(.headline)
                        .padding(.horizontal, 8)
                }
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.capsule)
                .tint(Palette.button)
                .foregroundStyle(places.picked.isEmpty ? Palette.muted : Palette.buttonInk)
                .disabled(places.picked.isEmpty)
            }
            .padding(.horizontal, 16)
        }
        .padding(.vertical, 10)
        .frame(height: Self.height)
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
        .background(Palette.panel)
    }

    private var hint: String {
        let linked = places.places.contains { $0.link != nil }
        let left = places.places.count { $0.item == nil }
        if left == 0 { return "All clips picked" }
        if linked { return "Clips with the same color dot use the same media" }
        return left == 1 ? "1 clip left" : "\(left) clips left"
    }

    private var row: some View {
        ScrollViewReader { scroller in
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: 8) {
                    ForEach(places.places.indices, id: \.self) { index in
                        tile(index).id(index)
                    }
                }
                .padding(.top, 6)
            }
            .contentMargins(.horizontal, 16, for: .scrollContent)
            .scrollIndicators(.hidden)
            .onChange(of: places.current) { _, current in
                guard let current else { return }
                withAnimation(.easeOut(duration: 0.2)) { scroller.scrollTo(current, anchor: .center) }
            }
        }
    }

    private func tile(_ index: Int) -> some View {
        let place = places.places[index]
        let chosen = places.current == index
        return VStack(spacing: 6) {
            ZStack(alignment: .topTrailing) {
                button(place, index, chosen: chosen)
                if place.item != nil { takeOut(index) }
            }
            .accessibilityElement(children: .contain)
            Circle()
                .fill(place.link.map { Self.dot($0) } ?? .clear)
                .frame(width: 6, height: 6)
                .accessibilityHidden(true)
        }
    }

    private func button(_ place: PickPlace, _ index: Int, chosen: Bool) -> some View {
        Button { places.choose(index) } label: {
            Palette.lane
                .overlay { picture(place) }
                .overlay(alignment: .topLeading) {
                    Text("\(index + 1)")
                        .font(.caption2.weight(.semibold).monospacedDigit())
                        .foregroundStyle(place.item == nil ? Palette.muted : .white)
                        .shadow(color: .black.opacity(place.item == nil ? 0 : 0.8), radius: 2)
                        .padding(4)
                }
                .overlay(alignment: place.item == nil ? .center : .bottom) {
                    Text(place.length)
                        .font(.caption.weight(.semibold).monospacedDigit())
                        .foregroundStyle(.white)
                        .shadow(color: .black.opacity(place.item == nil ? 0 : 0.8), radius: 2)
                        .padding(place.item == nil ? 0 : 3)
                }
                .frame(width: Self.side, height: Self.side)
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay {
                    RoundedRectangle(cornerRadius: 8)
                        .strokeBorder(chosen ? .white : .clear, lineWidth: 2)
                }
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label(index))
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    @ViewBuilder
    private func picture(_ place: PickPlace) -> some View {
        switch places.media(in: place) {
        case let .library(asset, _):
            AssetThumbnail(asset: asset, side: Self.side, thumbnails: thumbnails)
                .id(asset.localIdentifier)
        case let media?:
            HugeIcon(media.isVideo ? "video" : "media").foregroundStyle(Palette.muted)
        case nil:
            EmptyView()
        }
    }

    private func takeOut(_ index: Int) -> some View {
        Button { places.takeOut(index) } label: {
            HugeIcon("close", size: 10)
                .foregroundStyle(.black)
                .frame(width: 18, height: 18)
                .background(.white, in: Circle())
                .frame(width: 32, height: 32)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .offset(x: 11, y: -11)
        .accessibilityLabel("Take out clip \(index + 1)")
    }

    private func label(_ index: Int) -> String {
        let place = places.places[index]
        var text = "Clip \(index + 1), \(place.length), \(place.item == nil ? "empty" : "picked")"
        let linked = places.linked(to: index)
        if !linked.isEmpty { text += ", linked with " + linked.map(String.init).formatted(.list(type: .and)) }
        return text
    }

    /// The color of a link's dots; they start again after six.
    static func dot(_ link: UInt32) -> Color {
        let colors: [Color] = [.red, .yellow, .green, .blue, .purple, .orange]
        return colors[Int(link) % colors.count]
    }
}

extension EditorModel {
    /// Put the clips picked for a template in its places, as one undo step.
    /// An item in several places is read once. `then` gets the template's
    /// clip once the picks are in.
    func fillTemplate(_ picks: [PlacePick], then done: @escaping (String) -> Void) {
        beginImport()
        // A project just opened has its timeline read after this.
        afterSent { [self] in
            guard let clip = lanes.first(where: \.main)?.clips.first?.id else { return endImport() }
            fill(clip, picks, then: done)
        }
    }

    /// Read each picked item once and put it in its places. The caller
    /// has said an import began; this says when it ends.
    func fill(
        _ clip: String, _ picks: [PlacePick], then done: @escaping (String) -> Void
    ) {
        Task {
            var read: [String: URL] = [:]
            for pick in picks where read[pick.id] == nil {
                do { read[pick.id] = try await pick.media.load() } catch { show(error) }
            }
            let files = picks.compactMap { pick in
                read[pick.id].map {
                    PlaceFile(place: pick.place, path: $0.path(percentEncoded: false))
                }
            }
            edit { try $0.fillTemplatePlaces(clipId: clip, files: files) } then: { reasons in
                if let first = reasons.first { self.say(first) }
                self.sweepMattes()
            } read: {
                for file in read.values {
                    try? FileManager.default.removeItem(at: file.deletingLastPathComponent())
                }
                self.endImport()
                done(clip)
            }
        }
    }
}
