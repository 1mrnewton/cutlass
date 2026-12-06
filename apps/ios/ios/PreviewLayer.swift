import SwiftUI
import UIKit

/// The live preview: a view backed by a Metal layer that Rust draws the
/// composited picture into on the GPU, with no copy back to the CPU. It
/// tells the model its size in pixels each time it is laid out, and that
/// it left the screen, so the model attaches and detaches its layer.
struct PreviewLayer: UIViewRepresentable {
    let model: EditorModel
    /// The full screen's preview rather than the editor's.
    var full = false

    func makeUIView(context: Context) -> MetalPreviewView {
        let view = MetalPreviewView()
        let full = self.full
        view.laidOut = { [weak model] layer, pixels in
            model?.previewLaidOut(layer, pixels: pixels, full: full)
        }
        return view
    }

    func updateUIView(_ view: MetalPreviewView, context: Context) {}

    static func dismantleUIView(_ view: MetalPreviewView, coordinator: ()) {
        view.leave()
    }
}

/// A view whose layer is a `CAMetalLayer`. Not opaque, so the black behind
/// it shows until the first picture lands; touches go to the views around.
final class MetalPreviewView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }

    /// Called with the size in pixels on each layout, and nil once the
    /// view left the screen.
    var laidOut: ((CAMetalLayer, CGSize?) -> Void)?
    private var told: CGSize?

    private var metalLayer: CAMetalLayer {
        // The layer class above makes it one.
        layer as! CAMetalLayer
    }

    override init(frame: CGRect) {
        super.init(frame: frame)
        isOpaque = false
        backgroundColor = .clear
        isUserInteractionEnabled = false
        metalLayer.isOpaque = false
        metalLayer.contentsGravity = .resizeAspect
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not from a storyboard") }

    override func layoutSubviews() {
        super.layoutSubviews()
        report()
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window == nil {
            leave()
        } else {
            report()
        }
    }

    /// Tell the size in pixels, if it changed.
    private func report() {
        guard window != nil else { return }
        let scale = traitCollection.displayScale
        metalLayer.contentsScale = scale
        let pixels = CGSize(
            width: (bounds.width * scale).rounded(), height: (bounds.height * scale).rounded())
        guard pixels.width > 0, pixels.height > 0, pixels != told else { return }
        told = pixels
        laidOut?(metalLayer, pixels)
    }

    /// The view left the screen: Rust lets go of its layer.
    func leave() {
        guard told != nil else { return }
        told = nil
        laidOut?(metalLayer, nil)
    }
}
