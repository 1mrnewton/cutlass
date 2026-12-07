import CoreGraphics
import Foundation
import Observation
import SwiftUI

/// The tiles a picker shows playing, drawn live by Rust on the GPU: an
/// effect over its scene, or a transition between two. One clock per
/// picker asks for every tile on screen at once at the preview rate, off
/// the main thread, and a tile shows its newest picture. A tile that has
/// none yet is grey, as a video's was before its first frame.
@MainActor
@Observable
final class LiveTiles {
    /// Steps a second, as the desktop's cards play.
    nonisolated static let rate = 12.0

    private(set) var pictures: [String: CGImage] = [:]
    @ObservationIgnored private var shown: [String] = []
    @ObservationIgnored private var clock: Task<Void, Never>?
    @ObservationIgnored private let started = Date()

    func show(_ id: String) {
        guard !shown.contains(id) else { return }
        shown.append(id)
        if clock == nil { start() }
    }

    func hide(_ id: String) {
        shown.removeAll { $0 == id }
        pictures[id] = nil
    }

    func stop() {
        clock?.cancel()
        clock = nil
    }

    private func start() {
        clock = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, !self.shown.isEmpty else { break }
                let ids = self.shown
                let elapsed = Int64(Date().timeIntervalSince(self.started) * 1_000_000)
                let drawn = await Task.detached(priority: .utility) {
                    Self.pictures(drawTiles(ids: ids, elapsedUs: elapsed))
                }.value
                for (id, picture) in zip(ids, drawn) where self.shown.contains(id) {
                    if let picture { self.pictures[id] = picture }
                }
                try? await Task.sleep(for: .seconds(1 / Self.rate))
            }
            self?.clock = nil
        }
    }

    /// Each tile's RGBA as a picture; none for an empty one.
    nonisolated private static func pictures(_ tiles: [Data]) -> [CGImage?] {
        let side = Int(tileSide())
        let space = CGColorSpace(name: CGColorSpace.sRGB)
        return tiles.map { bytes in
            guard bytes.count == side * side * 4, let space,
                  let provider = CGDataProvider(data: bytes as CFData)
            else { return nil }
            return CGImage(
                width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: side * 4, space: space,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
        }
    }
}

/// One tile of `tiles`, playing while it is on screen.
struct LiveTile: View {
    let id: String
    let tiles: LiveTiles

    var body: some View {
        ZStack {
            Color(white: 0.18)
            if let picture = tiles.pictures[id] {
                Image(decorative: picture, scale: 1)
                    .resizable()
                    .scaledToFill()
            }
        }
        .onAppear { tiles.show(id) }
        .onDisappear { tiles.hide(id) }
    }
}
