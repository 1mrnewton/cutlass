import Photos
import SwiftUI
import UniformTypeIdentifiers

/// The editor: preview on top, the transport, the timeline, then the tools.
struct EditorScreen: View {
    let name: String
    let home: () -> Void
    @State private var model: EditorModel
    /// The media browser is open for the main row.
    @State private var pickingMain = false
    @State private var panel: Panel?
    /// The bar shown while nothing is selected.
    @State private var openBar: ToolBar = .root
    /// The bar a tool on the selected clip's bar opened, such as Sound.
    @State private var clipBar: ToolBar?
    @State private var exporting = false
    /// The media browser is open for overlays.
    @State private var pickingOverlay = false
    /// The Files picker for a sound is open.
    @State private var pickingSound = false
    /// The Files picker for captions is open.
    @State private var pickingCaptions = false
    /// The captions choices are showing.
    @State private var choosingCaptions = false
    @State private var choosingSpeechModel = false
    /// The picker for what replaces the selected clip is open.
    @State private var pickingReplace = false
    @State private var pickingReplaceSound = false
    /// The clip Replace was tapped on. A pick from iCloud can take long to
    /// come, and another clip may be selected by then.
    @State private var replacing: String?
    /// The picker for a video whose sound comes in is open.
    @State private var pickingExtract = false
    /// The preview fills the screen.
    @State private var fullScreen = false
    /// The project is being made into a template, or will be once the
    /// export sheet is gone.
    @State private var templating = false
    @State private var templatingNext = false
    /// A template was saved, to say so once its screen is gone.
    @State private var templated = false
    /// The Cover sheet is open.
    @State private var covering = false
    /// The preview's height while the user has dragged the timeline's
    /// grip; nil for the usual 16:10 box.
    @State private var previewHeight: CGFloat? = EditorScreen.keptPreviewHeight
    /// The preview's and the timeline's heights as laid out.
    @State private var previewShown: CGFloat = 0
    @State private var timelineShown: CGFloat = 0
    /// The preview's height when the grip's drag began.
    @State private var resizeFrom: CGFloat?
    @Environment(\.displayScale) private var displayScale
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    /// The phone is on its side, too low for a panel under the timeline.
    private var low: Bool { verticalSizeClass == .compact }

    /// The height last dragged to, kept while the app runs, so the next
    /// project opens with it, as the desktop keeps its split.
    private static var keptPreviewHeight: CGFloat?
    private static let previewMin: CGFloat = 120
    private static let timelineMin: CGFloat = 120

    /// The tool panel open over the tool bar.
    enum Panel: Equatable {
        case volume, speed, effects, ratio, background, graphs, animations
        case crop, opacity, fade, mask
        case filters, adjust, clipEffects
        case stickers, draw, transitions, shapeStyle
        case basic, layers, effectSettings, effectTarget, chromaKey, stabilize, template, templateMark
        case deflicker, reframe
        case removeBg, aiRemove, tracking, retouch
        case captionList, captionPresets, textToSpeech
        case slip, frameless
        case normalize, fillChannel, voiceChanger, reduceNoise, enhanceVoice, isolateVoice
        /// Add text, or change the text clip with this id.
        case text(String?)
    }

    /// Clips picked at home, waiting for the project to open.
    @State private var bringing: [PickedMedia]
    /// The tool tapped on the Tools tab, waiting for its clip or its words.
    @State private var starting: QuickTool?
    /// Clips picked for the template's places, waiting for the project to open.
    @State private var places: [PlacePick]
    /// A project made from a template opens on its result, until the
    /// timeline is opened from there.
    @State private var showsResult: Bool

    init(
        project: ProjectSummary, bringing: [PickedMedia] = [], tool: QuickTool? = nil,
        places: [PlacePick] = [], home: @escaping () -> Void
    ) {
        name = project.name
        _starting = State(initialValue: tool)
        _bringing = State(initialValue: bringing)
        _places = State(initialValue: places)
        _showsResult = State(initialValue: project.asTemplate || !places.isEmpty)
        self.home = home
        _model = State(initialValue: EditorModel.of(project: project.path))
    }

    var body: some View {
        let _ = Built.screen()
        editor
            .onChange(of: model.isOpening, initial: true) { _, opening in
                guard !opening, model.failedOpen == nil else { return }
                if starting?.kind == .textToSpeech {
                    model.say("Type the words to say, then tap the check")
                    panel = .text(nil)
                }
                if !places.isEmpty {
                    let picks = places
                    places = []
                    model.fillTemplate(picks) { _ in }
                }
                guard !bringing.isEmpty else { return }
                let items = bringing
                bringing = []
                // A new cut starts at its beginning with nothing selected.
                importEach(items, inPlace: .main, then: {
                    model.selectedClip = nil
                    startTool()
                }) {
                    model.importFile(at: $0, libraryId: $1)
                }
            }
        #if DEBUG
            .task { if PicksBench.steps != nil { await PicksBench.run(model) } }
            .task {
                if StepBench.project != nil { await StepBench.run(model) }
                if EditBench.project != nil { await EditBench.run(model) }
                if DownloadBench.project != nil { await DownloadBench.run(model) }
                if VoiceBench.on { VoiceBench.run(model, panel: { panel = $0 ? .textToSpeech : nil }, home: home) }
                if SoundBench.project != nil { await SoundBench.run(model) }
                if LeaveBench.project != nil { await LeaveBench.run(model) }
                if Bench.project != nil { await Bench.run(model) }
                if AIBench.steps != nil { await AIBench.run(model) }
                if GapsBench.steps != nil { await GapsBench.run(model) }
                if ExportBench.asked != nil { await ExportBench.run(model) { exporting = true } }
                if ScreenBench.check != nil {
                    await ScreenBench.run(model, ScreenBench.Hands(
                        panel: { panel = $0 }, export: { exporting = $0 },
                        replace: {
                            use(ToolItem(kind: .replace, label: "Replace", ready: true, opens: nil))
                            pickingReplace = false
                            replace(with: $0)
                        },
                        add: { importEach($0, inPlace: .main) { model.importFile(at: $0, libraryId: $1) } },
                        heights: { (previewShown, timelineShown) }))
                }
            }
        #endif
    }

    /// Open the tool picked on the Tools tab on the clip just brought in. A
    /// clip that did not come in has said why already.
    private func startTool() {
        guard let tool = starting else { return }
        starting = nil
        guard let clip = model.lanes.first(where: \.main)?.clips.first else { return }
        model.selectedClip = clip.id
        if tool.kind == .captions {
            model.autoCaptions()
        } else {
            use(ToolItem(kind: tool.kind, label: tool.name, ready: true, opens: nil))
        }
    }

    /// The words are in: go on to the voice when that is what they are for.
    private func closeText() {
        let says = starting?.kind == .textToSpeech
        starting = nil
        panel = says && model.selectedClip != nil ? .textToSpeech : nil
    }

    /// The system's bar over the editor: Home, the project's name, Export.
    private var editor: some View {
        NavigationStack {
            page
                .navigationTitle(name)
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Button {
                            model.pause()
                            home()
                        } label: { HugeIcon("home") }
                            .tint(.white)
                            .accessibilityLabel("Home")
                    }
                    ToolbarItem(placement: .topBarTrailing) { exportButton }
                }
        }
    }

    /// The editor, or why there is none.
    @ViewBuilder private var page: some View {
        if let reason = model.failedOpen {
            ContentUnavailableView {
                Label("This project did not open", systemImage: "exclamationmark.triangle")
            } description: {
                Text(reason)
            } actions: {
                Button("Back to Home", action: home)
                    .buttonStyle(.borderedProminent)
                    .buttonBorderShape(.capsule)
                    .tint(Palette.button)
                    .foregroundStyle(Palette.buttonInk)
            }
        } else {
            workspace
        }
    }

    private var workspace: some View {
        Group {
            if showsResult {
                TemplateResultScreen(model: model) {
                    model.pause()
                    model.edit { try $0.setOnTimeline() }
                    showsResult = false
                }
            } else {
                timeline
            }
        }
        .background(Color(white: 0.06))
        .overlay(alignment: .top) {
            VStack(spacing: 0) {
                SpeechBanner(model: model)
                if panel != .textToSpeech { VoiceBanner(model: model) }
                AIBanner(model: model)
                NoticeCapsule(model: model)
            }
        }
        .animation(.easeOut(duration: 0.2), value: model.speech?.stage)
        .animation(.easeOut(duration: 0.2), value: model.ai?.stage)
        .animation(.easeOut(duration: 0.2), value: model.voiceWork?.stage)
        .modifier(AIModelAlert(model: model))
        .modifier(PicksModelAlert(model: model))
        .confirmationDialog("Captions", isPresented: $choosingCaptions, titleVisibility: .visible) {
            Button("Auto captions") { model.autoCaptions() }
            Button("Speech model: \(model.chosenSpeechModel.short)") { choosingSpeechModel = true }
            Button("Import captions") { pickingCaptions = true }
        } message: {
            Text("Hear the speech in a clip, or bring in an SRT or LRC file.")
        }
        .sheet(isPresented: $choosingSpeechModel) { SpeechModelSheet() }
        .alert(model.speechTitle, isPresented: Binding(
            get: { model.askSpeechModel },
            set: { if !$0 { model.askSpeechModel = false } }
        )) {
            Button(Connection.now.download) { model.acceptSpeechModel() }
            Button("Not now", role: .cancel) { model.declineSpeechModel() }
        } message: {
            Text(Connection.now.asking(model.speechQuestion))
        }
        .mediaBrowser(isPresented: $pickingMain, inProject: model.libraryIdsInUse, trims: true) {
            importEach($0, inPlace: .main) { model.importFile(at: $0, libraryId: $1) }
        }
        .mediaBrowser(isPresented: $pickingOverlay, inProject: model.libraryIdsInUse, trims: true) {
            importEach($0, inPlace: .overlay) { model.addOverlay(at: $0, libraryId: $1) }
        }
        .mediaBrowser(isPresented: $pickingReplace, most: 1, inProject: model.libraryIdsInUse) {
            replace(with: $0)
        }
        .mediaBrowser(isPresented: $pickingExtract, most: 1, kinds: .videos) {
            importEach($0) { url, _ in model.extractSound(at: url) }
        }
        .fileImporter(
            isPresented: $pickingSound, allowedContentTypes: [.audio],
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case let .success(urls): if let url = urls.first { model.importSound(at: url) }
            case let .failure(error): model.show(error)
            }
        }
        .background {
            // One file importer per view, so the others hang off their own.
            Color.clear
                .fileImporter(
                    isPresented: $pickingCaptions, allowedContentTypes: EditorScreen.subtitleTypes,
                    allowsMultipleSelection: false
                ) { result in
                    switch result {
                    case let .success(urls): if let url = urls.first { model.importCaptions(at: url) }
                    case let .failure(error): model.show(error)
                    }
                }
            Color.clear
                .fileImporter(
                    isPresented: $pickingReplaceSound, allowedContentTypes: [.audio],
                    allowsMultipleSelection: false
                ) { result in
                    switch result {
                    case let .success(urls):
                        if let url = urls.first, let clip = replacing { model.replace(clip, with: url) }
                    case let .failure(error): model.show(error)
                    }
                }
        }
        .onChange(of: model.selectedClip) { _, id in
            clipBar = nil
            let stays: [Panel] = [
                .text(nil), .effects, .ratio, .background, .filters, .stickers, .draw, .transitions,
            ]
            if id == nil, let open = panel, !stays.contains(open) { panel = nil }
            if id != nil, panel == .transitions || panel == .slip { panel = nil }
        }
        // The selection is read off the main thread: close Shape style
        // once it says the clip is no shape.
        .onChange(of: model.selectionRead) { _, _ in
            if panel == .shapeStyle, model.selectionShape == nil { panel = nil }
        }
        .onChange(of: panel) { _, open in
            if open != .transitions { model.selectedCut = nil }
        }
        .onDisappear { model.pause() }
        .onChange(of: scenePhase) { _, phase in
            // iOS refuses GPU work in the background: let the layer go.
            if phase == .background {
                model.inBackground(true)
            } else if phase == .active {
                model.inBackground(false)
            }
        }
        .sheet(isPresented: $exporting, onDismiss: {
            templating = templatingNext
            templatingNext = false
        }) {
            // A template is made of the whole project, not of a compound
            // clip opened in it, nor of another template just used.
            let whole = model.compoundDepth == 0 && !showsResult
            ExportSheet(model: model, name: name, makeTemplate: !whole ? nil : {
                templatingNext = true
                exporting = false
            })
        }
        .fullScreenCover(isPresented: $templating, onDismiss: {
            if templated { model.say("Saved to Templates") }
            templated = false
        }) {
            TemplateMakeScreen(model: model, name: name) {
                templating = false
            } saved: {
                templated = true
                templating = false
            }
        }
        .sheet(isPresented: $covering) {
            CoverSheet(model: model) { covering = false }
        }
        .fullScreenCover(isPresented: $fullScreen) {
            FullScreenPreview(model: model) { fullScreen = false }
        }
    }

    /// The preview, the timeline and its tools.
    private var timeline: some View {
        // One layout or the other of the same views, so turning the phone
        // keeps what a panel holds.
        let layout = if low {
            AnyLayout(SideLayout())
        } else if let previewHeight {
            AnyLayout(UprightLayout(picture: previewHeight, stripLeast: Self.timelineMin))
        } else {
            AnyLayout(VStackLayout(spacing: 0))
        }
        return layout {
            preview.editorPart(.preview)
            transport.editorPart(.row)
            CompoundStrip(model: model).editorPart(.row)
            // On its side there is no height to give from one to the other.
            if !low { grip.editorPart(.row) }
            TimelineStrip(
                model: model, addMedia: { pickingMain = true }, openCut: { _ in panel = .transitions },
                openCover: {
                    model.pause()
                    covering = true
                },
                addAudio: {
                    model.selectedClip = nil
                    openBar = .audio
                },
                addText: {
                    model.selectedClip = nil
                    panel = .text(nil)
                })
                .frame(maxHeight: .infinity)
                .background(Color(white: 0.09))
                .onGeometryChange(for: CGFloat.self, of: \.size.height) { timelineShown = $0 }
                .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { Built.laid("strip", $0) }
                .editorPart(.strip)
            bottom
        }
        .environment(\.panelBeside, low)
        .animation(.easeOut(duration: 0.2), value: panel)
        .animation(.easeOut(duration: 0.15), value: model.selectedClip == nil)
        .animation(.easeOut(duration: 0.15), value: openBar)
        .animation(.easeOut(duration: 0.15), value: clipBar)
    }

    /// Export, top right as in the reference phone editor.
    private var exportButton: some View {
        // A movie made now would lack the clips still coming in.
        let ready = model.hasClips && !model.isOpening && !model.isImporting
        return Button {
            model.pause()
            // Words still in a field go into the project before the sheet
            // can start the movie.
            model.keepTyped()
            exporting = true
        } label: {
            Text("Export")
                .fontWeight(.semibold)
                .foregroundStyle(ready ? Palette.buttonInk : Palette.muted)
        }
        .buttonStyle(.borderedProminent)
        .buttonBorderShape(.capsule)
        .tint(Palette.button)
        .disabled(!ready)
    }

    private var preview: some View {
        ZStack {
            // Lighter than the canvas, so the canvas shows its ratio.
            Color(white: 0.06)
            Color.black
                .aspectRatio(model.canvasAspect, contentMode: .fit)
            PreviewLayer(model: model)
                .aspectRatio(model.canvasAspect, contentMode: .fit)
            if panel == .draw {
                DrawOverlay(model: model)
            } else if panel == .mask, model.selectedClip != nil {
                MaskOverlay(model: model)
            } else if model.picks.finger != nil, model.selectedClip != nil,
                      panel == .removeBg || panel == .aiRemove || panel == .tracking {
                PicksOverlay(model: model)
            } else if !model.isPlaying {
                StageOverlay(model: model) { panel = .text($0) }
            }
            WaitSpinner(busy: model.isOpening || model.isImporting)
        }
        .frame(maxWidth: .infinity)
        .modifier(PreviewBox(fills: low || previewHeight != nil))
        // A box larger than the preview stays inside it.
        .clipped()
        .onGeometryChange(for: CGSize.self, of: \.size) { size in
            previewShown = size.height
            model.showPreview(in: size, scale: displayScale)
        }
    }

    /// The grip over the timeline: drag it up for a taller timeline, down
    /// for a larger preview; a double tap puts the usual size back.
    private var grip: some View {
        Capsule()
            .fill(Color(white: resizeFrom == nil ? 0.32 : 0.6))
            .frame(width: 36, height: 4)
            // 20 points of its own for a finger. It reaches nowhere outside
            // them: above, the row's buttons end, and a tap low on Undo was
            // the grip's; under it the strip, drawn later, takes the touch.
            .frame(maxWidth: .infinity, minHeight: 20)
            .background(Color(white: 0.09))
            .contentShape(Rectangle())
            .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { Built.laid("grip", $0) }
            .gesture(
                DragGesture(minimumDistance: 2, coordinateSpace: .global)
                    .onChanged { drag in
                        let from = resizeFrom ?? previewShown
                        if resizeFrom == nil { resizeFrom = from }
                        resizePreview(to: from + drag.translation.height)
                    }
                    .onEnded { _ in
                        resizeFrom = nil
                        Self.keptPreviewHeight = previewHeight
                    })
            .onTapGesture(count: 2) {
                previewHeight = nil
                Self.keptPreviewHeight = nil
            }
            .accessibilityElement()
            .accessibilityLabel("Timeline height")
            .accessibilityHint("Swipe up or down to resize; double tap for the usual size")
            .accessibilityAdjustableAction { direction in
                let step: CGFloat = direction == .increment ? -48 : 48
                resizePreview(to: previewShown + step)
                Self.keptPreviewHeight = previewHeight
            }
    }

    /// Give the preview `height`, kept so neither it nor the timeline gets
    /// smaller than its least; the rest goes to the timeline.
    private func resizePreview(to height: CGFloat) {
        let most = max(Self.previewMin, previewShown + timelineShown - Self.timelineMin)
        previewHeight = min(max(height, Self.previewMin), most)
    }

    /// The clock on the left, play in the middle, undo and redo on the
    /// right. A selected picture or title adds the keyframe button before
    /// undo, and the Graphs button when the playhead is between two of its
    /// keyframes. Both sides have the same width whatever they hold, so play
    /// never moves; four buttons on the right of a small phone get a few
    /// points less than 44 each.
    private var transport: some View {
        HStack(spacing: 0) {
            HStack(spacing: 6) {
                Button { fullScreen = true } label: { HugeIcon("fullScreen", size: 20).fingerSized() }
                    .disabled(!model.hasClips)
                    .accessibilityLabel("Full screen")
                PlayClock(model: model)
            }
            .padding(.leading, 4)
            .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
            Button {
                model.togglePlay()
            } label: {
                HugeIcon(model.isPlaying ? "pause" : "play", size: 24).fingerSized()
            }
            .disabled(!model.hasClips)
            .accessibilityLabel(model.isPlaying ? "Pause" : "Play")
            HStack(spacing: 0) {
                if let keys = model.keys, keys.inSpan {
                    Button { panel = .graphs } label: { HugeIcon("graphs").fingerSized(least: 24) }
                        .accessibilityLabel("Graphs")
                }
                if let keys = model.keys {
                    Button { model.toggleKeyframe() } label: {
                        HugeIcon("keyframe")
                            .overlay(alignment: .topTrailing) {
                                Text(keys.here ? "−" : "+")
                                    .font(.system(size: 11, weight: .bold))
                                    .offset(x: 5, y: -5)
                            }
                            .fingerSized(least: 24)
                    }
                    .accessibilityLabel(keys.here ? "Remove keyframe" : "Add keyframe")
                }
                if model.keys == nil {
                    Button { model.toggleLinkage() } label: {
                        HugeIcon(model.linkage ? "linkage" : "unlink")
                            .foregroundStyle(model.linkage ? Palette.accent : .white)
                            .fingerSized(least: 24)
                    }
                    .accessibilityLabel("Linkage")
                    .accessibilityValue(model.linkage ? "On" : "Off")
                }
                Button { model.undo() } label: { HugeIcon("undo").fingerSized(least: 24) }
                    .accessibilityLabel("Undo")
                    .modifier(ClearUndoMenu(model: model))
                Button { model.redo() } label: { HugeIcon("redo").fingerSized(least: 24) }
                    .accessibilityLabel("Redo")
            }
            .padding(.trailing, 3)
            .frame(minWidth: 0, maxWidth: .infinity, alignment: .trailing)
        }
        .foregroundStyle(.white)
    }

    /// A panel when one is open, the selected clip's bar, else the bar the
    /// root tools opened. Rust lists every bar.
    @ViewBuilder
    private var bottom: some View {
        if panel == .effects {
            EffectsPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .ratio {
            RatioPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .background {
            BackgroundPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .animations {
            AnimationsPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .graphs {
            GraphsPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .filters {
            FiltersPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .adjust, model.adjustSliders != nil {
            AdjustPanel(model: model) { self.panel = nil }
                .id(model.selectedClip)
                .transition(.move(edge: .bottom))
        } else if panel == .clipEffects, let clip = model.selectedClip {
            EffectsPanel(model: model, title: "Effects", pick: { model.addClipEffect($0) }) {
                self.panel = nil
            }
            .id(clip)
            .transition(.move(edge: .bottom))
        } else if panel == .stickers {
            StickersPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .draw {
            DrawPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .shapeStyle, let clip = model.selectedClip,
                  model.selectionShape != nil {
            ShapeStylePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .mask, let clip = model.selectedClip {
            MaskPanel(model: model) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .basic, let clip = model.selectedClip {
            BasicPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .slip, let clip = model.selection {
            SlipPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip.id)
                .transition(.move(edge: .bottom))
        } else if panel == .frameless, let clip = model.selectedClip {
            FramelessPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .layers, let clip = model.selectedClip {
            LayersPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .stabilize, let clip = model.selectedClip {
            StabilizePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .deflicker, let clip = model.selectedClip {
            DeflickerPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .normalize, let clip = model.selectedClip {
            NormalizePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .fillChannel, let clip = model.selectedClip {
            FillChannelPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .voiceChanger, let clip = model.selectedClip {
            VoiceChangerPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .reduceNoise, let clip = model.selectedClip {
            ReduceNoisePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .enhanceVoice, let clip = model.selectedClip {
            EnhanceVoicePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .isolateVoice, let clip = model.selectedClip {
            IsolateVoicePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .reframe, let clip = model.selectedClip {
            ReframePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .removeBg, let clip = model.selectedClip {
            RemoveBgPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .aiRemove, let clip = model.selectedClip {
            AiRemovePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .retouch, let clip = model.selectedClip {
            RetouchPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .tracking, let clip = model.selectedClip {
            TrackingPanel(model: model, item: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .template, let clip = model.selectedClip {
            TemplatePanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .captionList, let clip = model.selectedClip {
            CaptionListPanel(model: model, clip: clip) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .textToSpeech, let clip = model.selectedClip {
            TextToSpeechPanel(model: model, clip: clip) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .captionPresets, let clip = model.selectedClip {
            CaptionPresetsPanel(model: model, clip: clip) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if panel == .templateMark, let clip = model.selectedClip {
            TemplateMarkPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .chromaKey, let clip = model.selectedClip {
            ChromaPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .effectSettings, let clip = model.selectedClip {
            EffectSettingsPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .effectTarget, let clip = model.selectedClip {
            EffectTargetPanel(model: model, clip: clip) { self.panel = nil }
                .id(clip)
                .transition(.move(edge: .bottom))
        } else if panel == .transitions, model.cut != nil {
            TransitionsPanel(model: model) { self.panel = nil }
                .transition(.move(edge: .bottom))
        } else if case let .text(clip) = panel {
            TextPanel(model: model, clip: clip, close: closeText)
                .id(clip ?? "new")
                .transition(.move(edge: .bottom))
        } else if let panel, let clip = model.selection {
            Group {
                switch panel {
                case .volume: VolumePanel(model: model, clip: clip) { self.panel = nil }
                case .speed: SpeedPanel(model: model, clip: clip) { self.panel = nil }
                case .crop: CropPanel(model: model) { self.panel = nil }
                case .opacity: OpacityPanel(model: model) { self.panel = nil }
                case .fade: FadePanel(model: model, clip: clip) { self.panel = nil }
                case .text, .effects, .ratio, .background, .graphs, .animations, .mask,
                     .filters, .adjust, .clipEffects, .stickers, .draw, .transitions, .shapeStyle,
                     .basic, .layers, .effectSettings, .effectTarget, .chromaKey, .stabilize, .template,
                     .templateMark, .captionList, .captionPresets, .textToSpeech, .deflicker,
                     .reframe, .removeBg, .aiRemove, .tracking, .retouch, .slip, .frameless,
                     .normalize, .fillChannel, .voiceChanger, .reduceNoise, .enhanceVoice,
                     .isolateVoice:
                    EmptyView()
                }
            }
            .transition(.move(edge: .bottom))
        } else if let picked = model.picked {
            ToolBarView(
                tools: toolBar(bar: .picked).map { tool in
                    var tool = tool
                    if tool.kind == .deselectAll { tool.label += " (\(picked.count))" }
                    return tool
                },
                back: { model.picked = nil },
                tap: use
            )
            .id("picked")
            .editorPart(.bar)
        } else if model.selectionBar != nil, let bar = clipBar {
            ToolBarView(tools: toolBar(bar: bar), back: { clipBar = nil }, tap: use)
                .id(bar)
                .editorPart(.bar)
        } else if let bar = model.selectionBar {
            let linked = model.selectionLinked
            // AI remove shows on a photo only: filling every frame of a
            // video is too heavy for a phone.
            let photo = model.selectionRead == model.selectedClip && model.clipState?.canAiRemove == true
            ToolBarView(
                tools: toolBar(bar: bar).filter { photo || $0.kind != .aiRemove }.map { tool in
                    var tool = tool
                    if tool.kind == .unlink, linked { tool.label = "Unlink" }
                    return tool
                },
                back: { model.selectedClip = nil }, tap: use
            )
            .id(bar)
            .editorPart(.bar)
        } else {
            ToolBarView(
                tools: toolBar(bar: openBar),
                back: openBar == .root ? nil : { openBar = .root },
                tap: use
            )
            .id(openBar)
            .editorPart(.bar)
        }
    }

    /// Open a bar, act, or say the tool is not ready yet.
    private func use(_ tool: ToolItem) {
        if let bar = tool.opens {
            // A clip's bar opens a bar of its own, and goes back to it.
            if model.selectionBar != nil { clipBar = bar } else { openBar = bar }
            return
        }
        guard tool.ready else {
            model.say("\(tool.label) is coming soon")
            return
        }
        switch tool.kind {
        case .edit: model.editUnderPlayhead()
        case .split: model.split()
        case .volume: panel = .volume
        case .speed: panel = .speed
        case .animations: panel = .animations
        case .delete:
            if model.picked != nil { model.deletePicked() } else { model.deleteClip() }
        case .multiSelect: model.startPicking()
        case .deselectAll: model.picked = nil
        case .compound: model.compoundPicked()
        case .openCompound: model.openCompound()
        case .ungroup: model.ungroupSelected()
        case .slip:
            guard let clip = model.selectedClip else { break }
            model.ask({ try $0.canSlip(clipId: clip) }) { can in
                if (try? can.get()) == true, model.selectedClip == clip {
                    panel = .slip
                } else {
                    model.say("Only a video or sound clip slips")
                }
            }
        case .frameless: panel = .frameless
        case .addText: panel = .text(nil)
        case .editText: panel = .text(model.selectedClip)
        case .videoEffects: panel = .effects
        case .aspectRatio:
            model.selectedClip = nil
            panel = .ratio
        case .background:
            model.selectedClip = nil
            panel = .background
        case .duplicate:
            if model.picked != nil { model.duplicatePicked() } else { model.duplicate() }
        case .crop: panel = .crop
        case .mask:
            model.pause()
            panel = .mask
        case .mirror: model.toggleMirror()
        case .rotate: model.turn()
        case .opacity: panel = .opacity
        case .fade: panel = .fade
        case .reverse: model.toggleReverse()
        case .freeze: model.freeze()
        case .extractAudio:
            // The Audio bar takes a video's sound; a clip gives up its own.
            if model.selectedClip == nil { pickingExtract = true } else { model.extractOrRecoverAudio() }
        case .beats: model.toggleBeat()
        case .splice: model.toMain()
        case .unlink: model.toggleLink()
        case .addOverlay: pickingOverlay = true
        case .importSound: pickingSound = true
        case .filters: panel = .filters
        case .adjust:
            if model.selectedClip == nil { model.addAdjustment() }
            panel = .adjust
        case .effects: panel = .clipEffects
        case .stickers: panel = .stickers
        case .draw:
            model.pause()
            model.selectedClip = nil
            panel = .draw
        case .captions: choosingCaptions = true
        case .shapeStyle: panel = .shapeStyle
        case .basic: panel = .basic
        case .layers: panel = .layers
        case .effectSettings: panel = .effectSettings
        case .effectTarget: panel = .effectTarget
        case .chromaKey: panel = .chromaKey
        case .stabilize: panel = .stabilize
        case .deflicker: panel = .deflicker
        case .autoReframe: panel = .reframe
        case .removeBg:
            model.pause()
            panel = .removeBg
        case .aiRemove:
            model.pause()
            panel = .aiRemove
        case .retouch:
            model.pause()
            panel = .retouch
        case .tracking:
            model.pause()
            panel = .tracking
        case .autoBeats: model.autoBeats()
        case .normalize: panel = .normalize
        case .fillChannel: panel = .fillChannel
        case .voiceChanger: panel = .voiceChanger
        case .reduceNoise: panel = .reduceNoise
        case .enhanceVoice: panel = .enhanceVoice
        case .isolateVoice: panel = .isolateVoice
        case .template: panel = .template
        case .templateMark: panel = .templateMark
        case .captionList: panel = .captionList
        case .captionPresets: panel = .captionPresets
        case .textToSpeech:
            model.pause()
            panel = .textToSpeech
        case .replace:
            replacing = model.selectedClip
            if model.selectionBar == .audioClip { pickingReplaceSound = true } else { pickingReplace = true }
        default: model.say("\(tool.label) is coming soon")
        }
    }

    /// SRT and LRC files, by extension, or any text.
    static let subtitleTypes: [UTType] =
        [UTType(filenameExtension: "srt"), UTType(filenameExtension: "lrc")].compactMap { $0 }
        + [.plainText]

    /// Put the pick in place of the media of the clip Replace was tapped on.
    private func replace(with picked: [PickedMedia]) {
        guard let clip = replacing else { return }
        importEach(picked) { model.replace(clip, with: $0, libraryId: $1) }
    }

    /// Write each picked item to a file and hand it to `use`, in pick
    /// order, then drop the copy once Rust has read it. With `inPlace`, a
    /// library video is instead written straight into the project and
    /// placed there, with no copy, and a library item the project already
    /// has is placed from its file.
    private func importEach(
        _ items: [PickedMedia], inPlace: EditorModel.Placement? = nil,
        then done: @escaping () -> Void = {},
        use: @escaping (URL, String?) -> Void
    ) {
        guard !items.isEmpty else { return }
        model.beginImport()
        Task {
            for item in items {
                if let inPlace, case let .library(asset, part) = item, asset.mediaType == .video {
                    do {
                        try await model.placeLibraryVideo(asset, inPlace, part: part)
                    } catch {
                        model.show(error)
                    }
                    continue
                }
                do {
                    if let inPlace, case let .library(asset, part) = item,
                       try await model.placeAgain(asset, inPlace, part: part) { continue }
                    let file = try await item.load()
                    use(file, item.libraryId)
                    // Rust reads the copy off the main thread: drop it after.
                    model.afterSent { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
                } catch {
                    model.show(error)
                }
            }
            model.afterSent {
                model.endImport()
                done()
            }
        }
    }
}

/// The preview's box: the usual 16:10, or all the room it is given where
/// it `fills`, on its side and at the height the grip set.
private struct PreviewBox: ViewModifier {
    let fills: Bool

    func body(content: Content) -> some View {
        if fills {
            content
        } else {
            content.aspectRatio(16 / 10, contentMode: .fit)
        }
    }
}

/// What the model last said, for a moment, at the top or the foot of what
/// it is laid over. A sheet over the editor needs one of its own.
struct NoticeCapsule: View {
    let model: EditorModel
    var edge = Edge.top

    var body: some View {
        if let notice = model.notice {
            Text(notice.text)
                .font(.footnote.weight(.medium))
                .lineLimit(2)
                .foregroundStyle(.black)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.white, in: Capsule())
                .padding(edge == .top ? .top : .bottom, 8)
                .transition(.move(edge: edge).combined(with: .opacity))
                .task(id: notice.id) {
                    try? await Task.sleep(for: .seconds(2.5))
                    if model.notice == notice { withAnimation { model.clearNotice() } }
                }
        }
    }
}

/// A spinner shown once a wait that is still `busy` has lasted 0.3 s: a
/// project opens in about 0.1 s, and a spinner shown for that long only
/// flashes.
struct WaitSpinner: View {
    let busy: Bool
    @State private var waited = false

    var body: some View {
        ZStack {
            Color.clear
            if busy && waited {
                ProgressView().tint(.white)
            }
        }
        .allowsHitTesting(false)
        .task(id: busy) {
            waited = false
            guard busy else { return }
            try? await Task.sleep(for: .milliseconds(300))
            if !Task.isCancelled { waited = true }
        }
    }
}

/// The playhead's time and the project's length. A view of its own: read
/// in the editor screen, the playhead built the whole screen and its
/// timeline again on every step of play or a scrub.
private struct PlayClock: View {
    let model: EditorModel

    var body: some View {
        let now = clock(timeUs: model.playheadUs)
        let length = clock(timeUs: model.durationUs)
        // On two lines where one would run under Play.
        ViewThatFits(in: .horizontal) {
            Text(now + " / " + length)
            VStack(alignment: .leading, spacing: 0) {
                Text(now)
                Text(length)
            }
            .minimumScaleFactor(0.5)
        }
        .lineLimit(1)
        .font(.footnote.monospacedDigit())
        .foregroundStyle(.white.opacity(0.7))
        // Larger text than this would take the timeline's height: holding
        // the clock shows it large instead, as on the system's own bars.
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(now + " / " + length)
        .accessibilityShowsLargeContentViewer { Text(now + " / " + length) }
    }
}
