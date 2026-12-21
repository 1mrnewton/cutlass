import SwiftUI
import UIKit

extension Palette {
    /// The home screen's base, a dark ink the glow fades into.
    static let ink = Color(red: 0x08 / 255, green: 0x14 / 255, blue: 0x1a / 255)
    /// The top of the base when there is no glow.
    static let inkTop = Color(red: 0x0c / 255, green: 0x26 / 255, blue: 0x30 / 255)
    /// Cards and the tray on the base.
    static let inkCard = Color(red: 0x12 / 255, green: 0x2a / 255, blue: 0x34 / 255)
    /// Small text over the glow, where the usual muted gray is too faint.
    static let onGlow = Color.white.opacity(0.78)
}

/// How far the home screen has scrolled, apart from the screen's own state
/// so a scroll redraws only what follows it.
@Observable
final class HomeScroll {
    /// Points scrolled past the top; negative while pulled down.
    var y: CGFloat = 0
    /// Where the clips' header reaches the top and stays.
    var headerAt: CGFloat = .infinity

    /// 0 while the header still moves, 1 once it stays at the top.
    var pinned: Double {
        guard headerAt.isFinite else { return 0 }
        return min(1, max(0, (y - headerAt + 24) / 24))
    }
}

/// The color behind the top of the home screen, from the last project's
/// picture. It moves up with the content and has faded into the base by
/// `height`, so it never tints the clips.
struct HomeGlow: View {
    let picture: UIImage?
    let height: CGFloat
    let scroll: HomeScroll

    var body: some View {
        ZStack(alignment: .top) {
            Palette.ink
            LinearGradient(colors: [Palette.inkTop, Palette.ink], startPoint: .top, endPoint: .bottom)
                .frame(height: height)
                .offset(y: -max(0, scroll.y))
            if let picture {
                Image(uiImage: picture)
                    .resizable()
                    .interpolation(.high)
                    .frame(height: height + max(0, -scroll.y))
                    .mask {
                        LinearGradient(
                            stops: [
                                .init(color: .black, location: 0),
                                .init(color: .black.opacity(0.85), location: 0.45),
                                .init(color: .clear, location: 1),
                            ], startPoint: .top, endPoint: .bottom)
                    }
                    .offset(y: -max(0, scroll.y))
                    .id(ObjectIdentifier(picture))
                    .transition(.opacity)
            }
        }
        .animation(.easeInOut(duration: 0.8), value: picture.map(ObjectIdentifier.init))
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

nonisolated extension ProjectPictures {
    /// The size the card picture is drawn at for Rust to take the glow from.
    private static let small = (width: 32, height: 18)

    /// The glow of the project at `path`, or nil when its picture gives none.
    static func glow(of path: String) async -> UIImage? {
        guard let card = await picture(of: path)?.cgImage else { return nil }
        return await Task.detached(priority: .utility) { glow(from: card) }.value
    }

    private static func glow(from card: CGImage) -> UIImage? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let info = CGImageAlphaInfo.noneSkipLast.rawValue
        var pixels = [UInt8](repeating: 0, count: small.width * small.height * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(
                data: bytes.baseAddress, width: small.width, height: small.height,
                bitsPerComponent: 8, bytesPerRow: small.width * 4, space: space, bitmapInfo: info)
            else { return false }
            context.interpolationQuality = .medium
            context.draw(card, in: CGRect(x: 0, y: 0, width: small.width, height: small.height))
            return true
        }
        guard drawn,
              let glow = projectGlow(
                  width: UInt32(small.width), height: UInt32(small.height), rgba: Data(pixels)),
              let data = CGDataProvider(data: glow.rgba as CFData),
              let image = CGImage(
                  width: Int(glow.width), height: Int(glow.height), bitsPerComponent: 8,
                  bitsPerPixel: 32, bytesPerRow: Int(glow.width) * 4, space: space,
                  bitmapInfo: CGBitmapInfo(rawValue: info), provider: data, decode: nil,
                  shouldInterpolate: true, intent: .defaultIntent)
        else { return nil }
        return UIImage(cgImage: image)
    }
}
