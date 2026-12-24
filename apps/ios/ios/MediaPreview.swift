import AVFoundation
import Observation
import Photos
import SwiftUI
import UIKit

/// Where each visible tile sits in the browser, and where the grid is, for
/// the previewer to grow out of a tile and shrink back into it. A plain
/// class, so that scrolling does not redraw the browser.
final class TileFrames {
    var frames: [String: CGRect] = [:]
    var grid: CGRect = .zero

    /// Whether the tile `id` is wholly in view.
    func shows(_ id: String) -> Bool {
        guard let frame = frames[id] else { return false }
        return grid.insetBy(dx: -1, dy: -1).contains(frame)
    }
}

/// The browser's items one at a time, filling the browser. The first grows
/// out of its tile as Photos opens a picture; a swipe sideways moves to the
/// item before or after it in the grid, and a drag down shrinks the one
/// shown back into its tile. A video plays at once; a tap pauses or plays
/// it, and the strip under it scrubs and, where the screen takes a part of
/// a video, trims it. A photo zooms with a pinch or a double tap.
struct MediaPreview: View {
    /// The grid's items, in its order.
    let items: PHFetchResult<PHAsset>
    /// The tile's frame on the screen, by id, or nil when it is off it.
    let tile: (String) -> CGRect?
    let number: (String) -> UInt32?
    let used: (String) -> Bool
    /// Whether the screen that opened the browser takes a part of a video.
    let trims: Bool
    let part: (String) -> ClipPart?
    /// Pick the item, or take it out.
    let toggle: (String) -> Void
    /// Keep `start..end` (microseconds) of the video; returns what was kept.
    let setPart: (PHAsset, Int64, Int64) -> ClipPart
    /// Another item is shown now.
    let moved: (PHAsset) -> Void
    let close: () -> Void

    @State private var current: PHAsset
    @State private var index: Int
    @State private var open = false
    @State private var settled = false
    @State private var closing = false
    /// A drag down, which shrinks the item toward its tile.
    @State private var drag: CGSize = .zero
    /// A swipe sideways, which moves to the item before or after.
    @State private var slide: CGFloat = 0
    /// Which way the drag going on was read, once it has moved far enough.
    @State private var axis: Axis?
    /// Screen-sized pictures of the item shown and those beside it, by id.
    @State private var images: [String: UIImage] = [:]
    @State private var requests: [String: PHImageRequestID] = [:]
    @State private var player = PreviewPlayer()
    @State private var zoom: CGFloat = 1
    @State private var zoomBase: CGFloat = 1
    @State private var pan: CGSize = .zero
    @State private var panBase: CGSize = .zero
    @State private var chrome = true
    @State private var start: Double = 0
    @State private var end: Double = 0
    @Environment(\.displayScale) private var scale

    /// The pictures come from here, so those beside the item shown are
    /// ready before a swipe reaches them.
    private static let pictures = PHCachingImageManager()
    private static let gap: CGFloat = 24

    init(
        items: PHFetchResult<PHAsset>, first: PHAsset,
        tile: @escaping (String) -> CGRect?,
        number: @escaping (String) -> UInt32?,
        used: @escaping (String) -> Bool, trims: Bool, part: @escaping (String) -> ClipPart?,
        toggle: @escaping (String) -> Void,
        setPart: @escaping (PHAsset, Int64, Int64) -> ClipPart,
        moved: @escaping (PHAsset) -> Void, close: @escaping () -> Void
    ) {
        self.items = items
        self.tile = tile
        self.number = number
        self.used = used
        self.trims = trims
        self.part = part
        self.toggle = toggle
        self.setPart = setPart
        self.moved = moved
        self.close = close
        _current = State(initialValue: first)
        let at = items.index(of: first)
        _index = State(initialValue: at == NSNotFound ? 0 : at)
    }

    private var id: String { current.localIdentifier }
    private var video: Bool { current.mediaType == .video }
    private var length: Double { max(current.duration, 0.1) }

    var body: some View {
        GeometryReader { geo in
            let origin = geo.frame(in: .global).origin
            let bounds = CGRect(origin: .zero, size: geo.size)
            let full = fit(current, in: bounds)
            let from = tile(id).map { $0.offsetBy(dx: -origin.x, dy: -origin.y) }
                ?? CGRect(x: full.midX - 40, y: full.midY - 40, width: 80, height: 80)
            let rect = open ? full : from
            let pull = max(0, drag.height) / max(geo.size.height, 1)
            let page = geo.size.width + Self.gap
            ZStack {
                Color.black
                    .opacity(open ? 1 - min(1, pull * 2.4) : 0)
                    .ignoresSafeArea()
                if open, !closing {
                    ForEach([-1, 1], id: \.self) { side in
                        if let beside = neighbor(side) {
                            let frame = fit(beside, in: bounds)
                            picture(beside)
                                .frame(width: frame.width, height: frame.height)
                                .clipped()
                                .position(x: frame.midX + CGFloat(side) * page + slide, y: frame.midY)
                                .opacity(drag == .zero ? 1 : 0)
                        }
                    }
                }
                media
                    .frame(width: rect.width, height: rect.height)
                    .clipped()
                    .scaleEffect(1 - min(0.4, pull * 0.8))
                    .offset(x: drag.width + slide, y: drag.height)
                    .position(x: rect.midX, y: rect.midY)
                    .opacity(tile(id) == nil && !open ? 0 : 1)
                if showsChrome {
                    chromeViews
                        .transition(.opacity)
                }
            }
            .contentShape(Rectangle())
            .gesture(dragGesture(size: geo.size, page: page))
            .simultaneousGesture(video ? nil : magnifyGesture)
            .onTapGesture(count: 2) { if !video { doubleTap() } }
            .onTapGesture { singleTap() }
            .animation(.easeOut(duration: 0.15), value: showsChrome)
        }
        .onAppear(perform: appear)
        .onDisappear(perform: disappear)
        .accessibilityAction(.escape) { dismiss() }
        .accessibilityScrollAction { edge in
            switch edge {
            case .leading: step(-1, animated: false)
            case .trailing: step(1, animated: false)
            default: break
            }
        }
    }

    // MARK: Pieces

    private func picture(_ asset: PHAsset) -> some View {
        ZStack {
            Palette.lane
            if let image = images[asset.localIdentifier] {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            }
        }
    }

    private var media: some View {
        ZStack {
            picture(current)
            if video, settled, !closing {
                PlayerLayerView(player: player.player)
                    .id(id)
            }
        }
        .scaleEffect(zoom)
        .offset(pan)
        .accessibilityLabel(video ? "Video" : "Photo")
        .accessibilityValue("\(index + 1) of \(items.count)")
    }

    private var showsChrome: Bool {
        open && settled && !closing && chrome && drag == .zero && slide == 0
    }

    private var chromeViews: some View {
        VStack(spacing: 0) {
            topBar
            Spacer()
            if video { bottomBar }
        }
    }

    private var topBar: some View {
        let number = number(id)
        return HStack(spacing: 10) {
            Button(action: dismiss) {
                HugeIcon("close")
                    .foregroundStyle(Palette.text)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Close")
            Spacer()
            if used(id) {
                Text("Added")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.white.opacity(0.18), in: Capsule())
            }
            Button { toggle(id) } label: {
                Group {
                    if let number {
                        Text("\(number)")
                            .font(.subheadline.weight(.bold).monospacedDigit())
                            .foregroundStyle(Palette.accentInk)
                            .frame(width: 28, height: 28)
                            .background(Palette.accent, in: Circle())
                    } else {
                        Circle()
                            .strokeBorder(.white, lineWidth: 1.8)
                            .background(Circle().fill(.black.opacity(0.25)))
                            .frame(width: 28, height: 28)
                    }
                }
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
            }
            .accessibilityLabel(number == nil ? "Pick" : "Picked, number \(number ?? 0)")
        }
        .padding(.horizontal, 6)
        .background(
            LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea())
    }

    private var bottomBar: some View {
        VStack(spacing: 10) {
            TrimStrip(
                player: player, length: length, trims: trims,
                start: $start, end: $end, done: commitPart)
                .frame(height: 52)
                .id(id)
            HStack(spacing: 14) {
                Button { player.toggle() } label: {
                    HugeIcon(player.playing ? "pause" : "play", size: 22)
                        .foregroundStyle(Palette.text)
                        .frame(width: 40, height: 40)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel(player.playing ? "Pause" : "Play")
                Text(timeText)
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(Palette.text)
                Spacer()
                if trims, isTrimmed {
                    Button("Reset") { resetPart() }
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(Palette.accent)
                }
                Button { player.muted.toggle() } label: {
                    HugeIcon(player.muted ? "volumeOff" : "volume", size: 22)
                        .foregroundStyle(Palette.text)
                        .frame(width: 40, height: 40)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel(player.muted ? "Sound off" : "Sound on")
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 24)
        .padding(.bottom, 8)
        .background(
            LinearGradient(colors: [.clear, .black.opacity(0.6)], startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea())
    }

    private var isTrimmed: Bool { start > 0.001 || end < length - 0.001 }

    /// Where play is, and how long the kept part is when it is trimmed.
    private var timeText: String {
        let now = clock(player.time)
        if trims, isTrimmed {
            return "\(now) · \(String(format: "%.1f", end - start)) s of \(clock(length))"
        }
        return "\(now) / \(clock(length))"
    }

    private func clock(_ seconds: Double) -> String {
        let whole = Int(seconds.rounded(.down))
        return String(format: "%d:%02d", whole / 60, whole % 60)
    }

    // MARK: Gestures

    private func dragGesture(size: CGSize, page: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 12)
            .onChanged { value in
                guard settled, !closing else { return }
                if zoom > 1.01 {
                    pan = CGSize(
                        width: panBase.width + value.translation.width,
                        height: panBase.height + value.translation.height)
                    return
                }
                let moved = value.translation
                if axis == nil {
                    axis = abs(moved.width) > abs(moved.height) ? .horizontal : .vertical
                }
                if axis == .horizontal {
                    // With nothing on that side, the item only gives a little.
                    let side = moved.width < 0 ? 1 : -1
                    slide = neighbor(side) == nil ? moved.width * 0.3 : moved.width
                } else {
                    drag = moved
                }
            }
            .onEnded { value in
                guard settled, !closing else { return }
                defer { axis = nil }
                if zoom > 1.01 {
                    panBase = pan
                    return
                }
                if axis == .horizontal {
                    let moved = value.translation.width
                    let thrown = value.predictedEndTranslation.width
                    let side = moved < 0 ? 1 : -1
                    if neighbor(side) != nil, abs(moved) > page * 0.2 || abs(thrown) > page * 0.5 {
                        turn(side, page: page)
                    } else {
                        withAnimation(.spring(duration: 0.3, bounce: 0.15)) { slide = 0 }
                    }
                    return
                }
                if value.translation.height > 110 || value.predictedEndTranslation.height > size.height * 0.35 {
                    dismiss()
                } else {
                    withAnimation(.spring(duration: 0.3, bounce: 0.15)) { drag = .zero }
                }
            }
    }

    private var magnifyGesture: some Gesture {
        MagnifyGesture()
            .onChanged { value in
                zoom = min(5, max(1, zoomBase * value.magnification))
            }
            .onEnded { _ in
                zoomBase = zoom
                if zoom <= 1.01 { resetZoom() }
            }
    }

    private func doubleTap() {
        withAnimation(.spring(duration: 0.3)) {
            if zoom > 1.01 {
                zoom = 1
                pan = .zero
            } else {
                zoom = 2.5
            }
        }
        zoomBase = zoom
        panBase = pan
    }

    private func resetZoom() {
        withAnimation(.spring(duration: 0.3)) {
            zoom = 1
            pan = .zero
        }
        zoomBase = 1
        panBase = .zero
    }

    private func singleTap() {
        guard settled, !closing else { return }
        if video {
            player.toggle()
        } else {
            chrome.toggle()
        }
    }

    // MARK: Paging

    /// The item `side` places after the one shown (-1 before), if any.
    private func neighbor(_ side: Int) -> PHAsset? {
        let at = index + side
        guard at >= 0, at < items.count else { return nil }
        return items.object(at: at)
    }

    /// Slide the item beside on `side` in, then show it.
    private func turn(_ side: Int, page: CGFloat) {
        player.pause()
        withAnimation(.spring(duration: 0.3, bounce: 0)) {
            slide = -CGFloat(side) * page
        } completion: {
            step(side, animated: true)
        }
    }

    /// Show the item beside on `side`, in place of the one shown.
    private func step(_ side: Int, animated: Bool) {
        guard let next = neighbor(side) else { return }
        var still = Transaction()
        still.disablesAnimations = true
        withTransaction(still) {
            index += side
            current = next
            slide = 0
            zoom = 1
            zoomBase = 1
            pan = .zero
            panBase = .zero
            chrome = true
        }
        show()
        moved(next)
        if !animated { UIAccessibility.post(notification: .pageScrolled, argument: "\(index + 1) of \(items.count)") }
    }

    /// Load the item shown, play it when it is a video, and get the ones
    /// beside it ready.
    private func show() {
        let kept = part(id).map { (Double($0.startUs) / 1e6, Double($0.endUs) / 1e6) } ?? (0, length)
        start = kept.0
        end = min(kept.1, length)
        player.stop()
        if video {
            player.load(current, range: start...end)
            if settled { player.play() }
        }
        let near = [current, neighbor(-1), neighbor(1)].compactMap { $0 }
        let wanted = Set(near.map(\.localIdentifier))
        for (id, request) in requests where !wanted.contains(id) {
            Self.pictures.cancelImageRequest(request)
            requests[id] = nil
        }
        images = images.filter { wanted.contains($0.key) }
        near.forEach(loadPicture)
    }

    // MARK: Opening and closing

    private func appear() {
        show()
        withAnimation(.spring(duration: 0.4, bounce: 0.12)) {
            open = true
        } completion: {
            settled = true
            if video { player.play() }
        }
    }

    private func disappear() {
        player.stop()
        for request in requests.values { Self.pictures.cancelImageRequest(request) }
    }

    /// Shrink back into the tile, starting from the frame on screen.
    private func dismiss() {
        guard !closing else { return }
        player.pause()
        Task {
            if video, settled, let still = await player.still() { images[id] = still }
            closing = true
            withAnimation(.spring(duration: 0.35, bounce: 0.08)) {
                open = false
                drag = .zero
                zoom = 1
                pan = .zero
            } completion: {
                close()
            }
        }
    }

    /// The item's picture at the screen's size: a quick one first, then the
    /// sharp one.
    private func loadPicture(_ asset: PHAsset) {
        let id = asset.localIdentifier
        guard requests[id] == nil else { return }
        let options = PHImageRequestOptions()
        options.deliveryMode = .opportunistic
        options.isNetworkAccessAllowed = true
        let screen = UIScreen.main.bounds.size
        let pixels = CGSize(width: screen.width * scale, height: screen.height * scale)
        requests[id] = Self.pictures.requestImage(
            for: asset, targetSize: pixels, contentMode: .aspectFit, options: options
        ) { picture, _ in
            if let picture { images[id] = picture }
        }
    }

    /// The item's frame filling `bounds` without cropping.
    private func fit(_ asset: PHAsset, in bounds: CGRect) -> CGRect {
        let size = CGSize(width: max(asset.pixelWidth, 1), height: max(asset.pixelHeight, 1))
        return AVMakeRect(aspectRatio: size, insideRect: bounds)
    }

    // MARK: Trim

    private func commitPart() {
        let kept = setPart(current, Int64(start * 1e6), Int64(end * 1e6))
        start = Double(kept.startUs) / 1e6
        end = Double(kept.endUs) / 1e6
        player.range = start...end
        player.seek(start)
    }

    private func resetPart() {
        start = 0
        end = length
        commitPart()
    }
}

/// The frames of the video in a row, with the playhead; dragging it scrubs.
/// Where the screen takes a part, a handle at each end of the kept part
/// trims it, and what is cut is dimmed.
private struct TrimStrip: View {
    let player: PreviewPlayer
    let length: Double
    let trims: Bool
    @Binding var start: Double
    @Binding var end: Double
    /// A handle was let go.
    let done: () -> Void

    @State private var startBase: Double?
    @State private var endBase: Double?
    @State private var wasPlaying = false

    private let handle: CGFloat = 16
    private let shortest = 0.1

    var body: some View {
        GeometryReader { geo in
            let inner = max(geo.size.width - handle * 2, 1)
            let x = { (time: Double) in handle + CGFloat(time / length) * inner }
            ZStack(alignment: .topLeading) {
                frames(inner)
                    .frame(width: inner, height: 44)
                    .clipShape(RoundedRectangle(cornerRadius: 4))
                    .offset(x: handle, y: 4)
                if trims {
                    Color.black.opacity(0.55)
                        .frame(width: max(0, x(start) - handle), height: 44)
                        .offset(x: handle, y: 4)
                    Color.black.opacity(0.55)
                        .frame(width: max(0, handle + inner - x(end)), height: 44)
                        .offset(x: x(end), y: 4)
                    selection(from: x(start), to: x(end))
                }
                Capsule()
                    .fill(.white)
                    .frame(width: 3, height: 52)
                    .shadow(color: .black.opacity(0.5), radius: 2)
                    .offset(x: x(min(max(player.time, 0), length)) - 1.5)
                    .allowsHitTesting(false)
            }
            .contentShape(Rectangle())
            .gesture(scrub(inner: inner))
            .overlay(alignment: .topLeading) {
                if trims {
                    handleArea
                        .offset(x: x(start) - handle - 10)
                        .gesture(trimStart(inner: inner))
                        .modifier(HandleAccess(name: "Start of the kept part", time: start, step: step, move: moveStart))
                    handleArea
                        .offset(x: x(end) - 10)
                        .gesture(trimEnd(inner: inner))
                        .modifier(HandleAccess(name: "End of the kept part", time: end, step: step, move: moveEnd))
                }
            }
        }
    }

    private var handleArea: some View {
        Color.clear
            .frame(width: handle + 20, height: 52)
            .contentShape(Rectangle())
    }

    private func frames(_ width: CGFloat) -> some View {
        let images = player.frames
        return HStack(spacing: 0) {
            ForEach(images.indices, id: \.self) { index in
                Image(uiImage: images[index])
                    .resizable()
                    .scaledToFill()
                    .frame(width: width / CGFloat(max(images.count, 1)), height: 44)
                    .clipped()
            }
        }
        .frame(width: width, height: 44, alignment: .leading)
        .background(Palette.lane)
        // Ten pictures with nothing to say, between the two handles.
        .accessibilityHidden(true)
    }

    private func selection(from left: CGFloat, to right: CGFloat) -> some View {
        let width = right - left + handle * 2
        return ZStack {
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(Palette.accent, lineWidth: 3)
            HStack(spacing: 0) {
                UnevenRoundedRectangle(topLeadingRadius: 6, bottomLeadingRadius: 6)
                    .fill(Palette.accent)
                    .frame(width: handle)
                    .overlay { HugeIcon("chevronLeft", size: 12).foregroundStyle(Palette.accentInk) }
                Spacer(minLength: 0)
                UnevenRoundedRectangle(bottomTrailingRadius: 6, topTrailingRadius: 6)
                    .fill(Palette.accent)
                    .frame(width: handle)
                    .overlay { HugeIcon("chevron", size: 12).foregroundStyle(Palette.accentInk) }
            }
        }
        .frame(width: max(width, handle * 2), height: 52)
        .offset(x: left - handle)
        .allowsHitTesting(false)
    }

    private func time(at x: CGFloat, inner: CGFloat) -> Double {
        Double((x - handle) / inner) * length
    }

    private func scrub(inner: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                if startBase == nil, endBase == nil, !wasPlaying, player.playing {
                    wasPlaying = true
                    player.pause()
                }
                let low = trims ? start : 0
                let high = trims ? end : length
                player.seek(min(max(time(at: value.location.x, inner: inner), low), high))
            }
            .onEnded { _ in
                if wasPlaying { player.play() }
                wasPlaying = false
            }
    }

    /// What a VoiceOver swipe moves a handle by, in seconds: a twentieth of
    /// the video, in tenths, so that a long one is crossed in few swipes.
    private var step: Double { max((length / 2).rounded() / 10, shortest) }

    private func moveStart(_ seconds: Double) {
        player.pause()
        start = min(max(start + seconds, 0), end - shortest)
        done()
    }

    private func moveEnd(_ seconds: Double) {
        player.pause()
        end = max(min(end + seconds, length), start + shortest)
        done()
    }

    private func trimStart(inner: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                if startBase == nil {
                    startBase = start
                    player.pause()
                }
                let moved = Double(value.translation.width / inner) * length
                start = min(max((startBase ?? start) + moved, 0), end - shortest)
                player.seek(start)
            }
            .onEnded { _ in
                startBase = nil
                done()
            }
    }

    private func trimEnd(inner: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                if endBase == nil {
                    endBase = end
                    player.pause()
                }
                let moved = Double(value.translation.width / inner) * length
                end = max(min((endBase ?? end) + moved, length), start + shortest)
                player.seek(end)
            }
            .onEnded { _ in
                endBase = nil
                done()
            }
    }
}

/// A handle of the kept part for VoiceOver, which cannot drag it: it says
/// its time, a swipe up or down moves it later or earlier by `step`, and
/// its actions by a tenth of a second.
private struct HandleAccess: ViewModifier {
    let name: String
    let time: Double
    let step: Double
    /// Move the handle by so many seconds.
    let move: (Double) -> Void

    func body(content: Content) -> some View {
        content
            .accessibilityElement()
            .accessibilityLabel(name)
            .accessibilityValue(StripAccess.seconds(Int64((time * 1_000_000).rounded())))
            .accessibilityHint("Swipe up for later, down for earlier")
            .accessibilityAdjustableAction { move($0 == .increment ? step : -step) }
            .accessibilityAction(named: "0.1 seconds later") { move(0.1) }
            .accessibilityAction(named: "0.1 seconds earlier") { move(-0.1) }
    }
}

/// The previewer's video: plays and loops the kept part, and makes the
/// strip's frames and the still the previewer shrinks back with.
@Observable
final class PreviewPlayer {
    @ObservationIgnored let player = AVPlayer()
    var playing = false
    var muted = false {
        didSet { player.isMuted = muted }
    }
    /// Where play is, in seconds.
    var time: Double = 0
    var frames: [UIImage] = []
    /// The stretch that plays and loops, in seconds.
    var range: ClosedRange<Double> = 0...0

    @ObservationIgnored private var ready = false
    @ObservationIgnored private var observer: Any?
    @ObservationIgnored private var status: NSKeyValueObservation?
    @ObservationIgnored private var request: PHImageRequestID?
    @ObservationIgnored private var asset: AVAsset?
    /// Counts loads, so a video that arrives after another was asked for is dropped.
    @ObservationIgnored private var loading = 0

    func load(_ library: PHAsset, range: ClosedRange<Double>) {
        self.range = range
        time = range.lowerBound
        let options = PHVideoRequestOptions()
        options.isNetworkAccessAllowed = true
        options.deliveryMode = .automatic
        let ticket = loading
        request = PHImageManager.default().requestPlayerItem(forVideo: library, options: options) {
            [weak self] item, _ in
            DispatchQueue.main.async {
                guard let self, self.loading == ticket else { return }
                self.attach(item)
            }
        }
    }

    private func attach(_ item: AVPlayerItem?) {
        guard let item else { return }
        asset = item.asset
        player.actionAtItemEnd = .pause
        player.isMuted = muted
        player.replaceCurrentItem(with: item)
        status = item.observe(\.status, options: [.initial, .new]) { [weak self] item, _ in
            guard item.status == .readyToPlay else { return }
            DispatchQueue.main.async { self?.becameReady() }
        }
        observer = player.addPeriodicTimeObserver(
            forInterval: CMTime(value: 1, timescale: 30), queue: .main
        ) { [weak self] now in
            MainActor.assumeIsolated { self?.tick(now.seconds) }
        }
        let video = item.asset
        let ticket = loading
        Task { await makeFrames(video, ticket: ticket) }
    }

    private func becameReady() {
        guard !ready else { return }
        ready = true
        seek(time)
        if playing { player.play() }
    }

    private func tick(_ now: Double) {
        guard now.isFinite else { return }
        time = now
        if playing, now >= range.upperBound - 0.03 {
            seek(range.lowerBound)
            player.play()
        }
    }

    func play() {
        playing = true
        if time >= range.upperBound - 0.05 || time < range.lowerBound { seek(range.lowerBound) }
        if ready { player.play() }
    }

    func pause() {
        playing = false
        player.pause()
    }

    func toggle() {
        if playing { pause() } else { play() }
    }

    func seek(_ seconds: Double) {
        time = seconds
        guard ready else { return }
        player.seek(
            to: CMTime(seconds: seconds, preferredTimescale: 600),
            toleranceBefore: .zero, toleranceAfter: .zero)
    }

    /// The frame showing now, for the previewer to shrink back with.
    func still() async -> UIImage? {
        guard let asset else { return nil }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        generator.maximumSize = CGSize(width: 1600, height: 1600)
        let at = CMTime(seconds: time, preferredTimescale: 600)
        guard let image = try? await generator.image(at: at).image else { return nil }
        return UIImage(cgImage: image)
    }

    private func makeFrames(_ asset: AVAsset, ticket: Int) async {
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 160, height: 160)
        let tolerance = CMTime(seconds: 0.5, preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = tolerance
        generator.requestedTimeToleranceAfter = tolerance
        let length = (try? await asset.load(.duration).seconds) ?? 0
        guard length > 0 else { return }
        let count = 10
        var made: [UIImage] = []
        for index in 0..<count {
            let at = CMTime(seconds: length * (Double(index) + 0.5) / Double(count), preferredTimescale: 600)
            if let image = try? await generator.image(at: at).image {
                made.append(UIImage(cgImage: image))
            }
        }
        if loading == ticket { frames = made }
    }

    /// Let the video go, ready to load another.
    func stop() {
        playing = false
        player.pause()
        if let observer { player.removeTimeObserver(observer) }
        observer = nil
        status = nil
        if let request { PHImageManager.default().cancelImageRequest(request) }
        request = nil
        player.replaceCurrentItem(with: nil)
        ready = false
        asset = nil
        frames = []
        loading += 1
    }
}

/// The player's picture, filling its frame. It stays hidden until the
/// first frame is ready, so the still under it shows instead of black.
private struct PlayerLayerView: UIViewRepresentable {
    let player: AVPlayer

    func makeUIView(context: Context) -> PlayerView {
        let view = PlayerView()
        view.playerLayer.videoGravity = .resizeAspectFill
        view.playerLayer.player = player
        return view
    }

    func updateUIView(_ view: PlayerView, context: Context) {}

    final class PlayerView: UIView {
        private var ready: NSKeyValueObservation?

        override static var layerClass: AnyClass { AVPlayerLayer.self }

        // swiftlint:disable:next force_cast
        var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }

        override init(frame: CGRect) {
            super.init(frame: frame)
            isUserInteractionEnabled = false
            alpha = 0
            ready = playerLayer.observe(\.isReadyForDisplay, options: [.initial, .new]) {
                [weak self] layer, _ in
                let shown = layer.isReadyForDisplay
                DispatchQueue.main.async { self?.alpha = shown ? 1 : 0 }
            }
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { nil }
    }
}
