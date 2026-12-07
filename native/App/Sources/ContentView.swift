import AVFoundation
import SwiftUI
import UIKit

struct ContentView: View {
    @StateObject private var engine = Engine()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(session: engine.session).ignoresSafeArea()
            Overlay(detections: engine.detections, frame: engine.frameSize).ignoresSafeArea()
            VStack(spacing: 8) {
                HudView(engine: engine)
                Spacer()
                ControlsView(engine: engine)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
        }
        .onAppear { engine.start() }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { engine.stopTest(note: "interrotta: app chiusa o schermo bloccato") }
        }
        .sheet(isPresented: Binding(get: { engine.report != nil }, set: { if !$0 { engine.report = nil } })) {
            ReportView(text: engine.report ?? "")
        }
    }
}

/// The camera picture, filling the screen (the overlay uses the same aspect-fill geometry).
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

/// Boxes and labels over the camera picture.
struct Overlay: View {
    let detections: [Detection]
    let frame: CGSize

    var body: some View {
        Canvas { context, size in
            guard frame.width > 0, frame.height > 0 else { return }
            let scale = max(size.width / frame.width, size.height / frame.height)
            let w = frame.width * scale, h = frame.height * scale
            let ox = (size.width - w) / 2, oy = (size.height - h) / 2
            for d in detections {
                let r = CGRect(x: ox + d.box.minX * w, y: oy + d.box.minY * h,
                               width: d.box.width * w, height: d.box.height * h)
                let color = Palette.color(d.label)
                context.stroke(Path(r), with: .color(color), lineWidth: 2)
                let label = Text("\(Names.italian(d.label)) \(Int(d.confidence * 100))%")
                    .font(.system(size: 12, weight: .bold, design: .monospaced))
                    .foregroundColor(color)
                context.draw(label, at: CGPoint(x: r.minX + 2, y: max(r.minY - 2, 14)), anchor: .bottomLeading)
            }
        }
        .allowsHitTesting(false)
    }
}

struct HudView: View {
    @ObservedObject var engine: Engine

    private var speedLine: String {
        let h = engine.hud
        let capacity = h.detMs > 0 ? 1000 / h.detMs : 0
        return String(format: "%.0f FPS   oggetti %.1f ms (p90 %.1f)   capacità ~%.0f FPS",
                      h.fps, h.detMs, h.detP90, capacity)
    }

    private var phoneLine: String {
        let name = engine.hud.nameMs > 0 ? String(format: "%.1f ms", engine.hud.nameMs) : "—"
        let battery = engine.battery >= 0 ? "\(Int((engine.battery * 100).rounded()))%" : "?"
        return "marca/modello \(name)   \(thermalName(engine.thermal))   batteria \(battery)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(speedLine)
            Text(phoneLine)
            if !engine.carText.isEmpty {
                Text(engine.carText).foregroundColor(Color(red: 0.26, green: 0.84, blue: 1.0))
            }
            Text(engine.status).foregroundColor(.white.opacity(0.7))
        }
        .font(.system(size: 12, weight: .semibold, design: .monospaced))
        .foregroundColor(.white)
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
    }
}

struct ControlsView: View {
    @ObservedObject var engine: Engine

    var body: some View {
        VStack(spacing: 8) {
            Picker("Oggetti", selection: $engine.detector) {
                ForEach(DetectorChoice.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .disabled(engine.testing)
            Picker("Motore", selection: $engine.compute) {
                ForEach(ComputeChoice.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .disabled(engine.testing)
            Toggle("Marca/modello (1 volta al secondo)", isOn: $engine.namesOn)
                .font(.system(size: 13, weight: .medium))
                .disabled(engine.testing)
            Button {
                if engine.testing { engine.stopTest(note: "fermata a mano") } else { engine.startTest() }
            } label: {
                Text(engine.testing ? "FERMA LA PROVA" : "PROVA 5 MINUTI")
                    .font(.system(size: 15, weight: .bold, design: .monospaced))
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(engine.testing ? .red : .blue)
        }
        .padding(10)
        .background(Color.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
    }
}

struct ReportView: View {
    let text: String
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                Text(text)
                    .font(.system(size: 13, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding()
            }
            .navigationTitle("Risultato")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) { Button("Chiudi") { dismiss() } }
                ToolbarItem(placement: .topBarTrailing) { ShareLink(item: text) }
            }
        }
    }
}
