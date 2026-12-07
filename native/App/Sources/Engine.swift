import AVFoundation
import CoreML
import SwiftUI
import UIKit

/// What the top of the screen shows, refreshed twice a second from the analysis queue.
struct Hud {
    var fps: Double = 0
    var detMs: Double = 0
    var detP90: Double = 0
    var nameMs: Double = 0
    var frames = 0          // analysed since the models were loaded
}

/// Camera, analysis and measurements. Frames are analysed one at a time on a serial
/// queue (frames that arrive meanwhile are dropped); screen state lives on the main thread.
final class Engine: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var detections: [Detection] = []
    @Published var frameSize = CGSize(width: 720, height: 1280)
    @Published var hud = Hud()
    @Published var carText = ""
    @Published var status = "Avvio…"
    @Published var thermal = ProcessInfo.processInfo.thermalState
    @Published var battery: Float = -1
    @Published var testing = false
    @Published var report: String?
    @Published var inputSize = ""   // how big the object network sees the frame, e.g. "384×640"
    @Published var detector: DetectorChoice = .small {
        didSet { if detector != oldValue { reload() } }
    }
    @Published var compute: ComputeChoice = .neuralEngine {
        didSet { if compute != oldValue { reload() } }
    }
    @Published var namesOn = true {
        didSet {
            let on = namesOn
            work.async { self.wantNames = on }
        }
    }

    let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let work = DispatchQueue(label: "aiview.analysis", qos: .userInitiated)
    private var started = false
    private var timer: Timer?
    private var run: TestRun?

    // touched only on the analysis queue
    private var objectDetector: ObjectDetector?
    private var namer: CarNamer?
    private var wantNames = true
    private var lastName: CFTimeInterval = 0
    private var frames = 0
    private var windowStart: CFTimeInterval = 0
    private var windowFrames = 0
    private var detTimes: [Double] = []
    private var nameTimes: [Double] = []

    // MARK: start

    func start() {
        guard !started else { return }
        started = true
        UIApplication.shared.isIdleTimerDisabled = true   // the screen stays on during the tests
        UIDevice.current.isBatteryMonitoringEnabled = true
        battery = UIDevice.current.batteryLevel
        let t = Timer(timeInterval: 5, repeats: true) { [weak self] _ in self?.tick() }
        RunLoop.main.add(t, forMode: .common)
        timer = t
        let d = detector, c = compute
        AVCaptureDevice.requestAccess(for: .video) { ok in
            guard ok else {
                self.show("Serve il permesso della fotocamera: Impostazioni › AI VIEW › Fotocamera.")
                return
            }
            self.work.async {
                do {
                    try self.configureCamera()
                } catch {
                    self.show("Fotocamera: \(error.localizedDescription)")
                    return
                }
                self.session.startRunning()
                self.load(d, c)
            }
        }
    }

    private func configureCamera() throws {   // analysis queue
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw AppError.noCamera
        }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw AppError.noCamera }
        session.addInput(input)
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: work)
        guard session.canAddOutput(output) else { throw AppError.noCamera }
        session.addOutput(output)
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90   // upright frames for a phone held vertically
        }
    }

    private func reload() {   // main
        guard started else { return }
        detections = []
        carText = ""
        let d = detector, c = compute
        work.async { self.load(d, c) }
    }

    private func load(_ d: DetectorChoice, _ c: ComputeChoice) {   // analysis queue
        objectDetector = nil
        namer = nil
        show("Carico \(d.title) su \(c.title)… La prima volta il telefono prepara il modello, può volerci un po'.")
        let t0 = CACurrentMediaTime()
        do {
            objectDetector = try ObjectDetector(d, units: c.units)
        } catch {
            show("Modello oggetti non caricato: \(error.localizedDescription)")
            return
        }
        let size = objectDetector?.inputSize ?? "?"
        DispatchQueue.main.async { self.inputSize = size }
        var note = ""
        do {
            namer = try CarNamer(units: c.units)
        } catch {
            note = " · marca/modello non disponibile (\(error.localizedDescription))"
        }
        frames = 0
        windowStart = CACurrentMediaTime()
        windowFrames = 0
        detTimes.removeAll()
        nameTimes.removeAll()
        show(String(format: "%@ %@ su %@: pronto in %.1f s", d.title, size, c.title, CACurrentMediaTime() - t0) + note)
    }

    private func show(_ text: String) {
        DispatchQueue.main.async { self.status = text }
    }

    // MARK: analysis

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let detector = objectDetector, let frame = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let size = CGSize(width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame))
        let t0 = CACurrentMediaTime()
        guard let found = try? detector.detect(frame, minConfidence: 0.35) else { return }
        let t1 = CACurrentMediaTime()
        keepLast(&detTimes, (t1 - t0) * 1000, 90)

        var named: String?
        if wantNames, let namer = namer, t1 - lastName >= 1, let car = biggestCar(found, size) {
            lastName = t1   // make/model once a second, on the biggest car
            named = try? namer.name(frame, box: car.visionBox)
            keepLast(&nameTimes, (CACurrentMediaTime() - t1) * 1000, 30)
        }

        frames += 1
        var snapshot: Hud?
        let now = CACurrentMediaTime()
        if now - windowStart >= 0.5 {
            snapshot = Hud(fps: Double(frames - windowFrames) / (now - windowStart), detMs: median(detTimes),
                           detP90: percentile(detTimes, 0.9), nameMs: median(nameTimes), frames: frames)
            windowStart = now
            windowFrames = frames
        }
        DispatchQueue.main.async {
            self.detections = found
            self.frameSize = size
            if let text = named { self.carText = text }
            if let s = snapshot { self.hud = s }
        }
    }

    private func biggestCar(_ found: [Detection], _ size: CGSize) -> Detection? {
        found.filter { ($0.label == "car" || $0.label == "truck")
            && $0.box.width * size.width >= 32 && $0.box.height * size.height >= 32 }
            .max { $0.box.width * $0.box.height < $1.box.width * $1.box.height }
    }

    // MARK: timed test (main thread)

    func startTest() {
        guard !testing else { return }
        guard hud.fps > 0 else {
            status = "Aspetta che il modello sia pronto."
            return
        }
        report = nil
        run = TestRun(seconds: 300, detector: detector, input: inputSize, compute: compute, names: namesOn,
                      frames: hud.frames, battery: UIDevice.current.batteryLevel,
                      thermal: ProcessInfo.processInfo.thermalState)
        testing = true
        status = "Prova di 5 minuti: inquadra la strada e non toccare il telefono."
    }

    func stopTest(note: String) {
        guard let r = run else { return }
        r.note = note
        finishTest()
    }

    private func finishTest() {
        guard let r = run else { return }
        run = nil
        testing = false
        r.sample(hud: hud, thermal: ProcessInfo.processInfo.thermalState)
        report = r.report(battery: UIDevice.current.batteryLevel)
        status = "Prova finita."
    }

    private func tick() {   // every 5 s
        thermal = ProcessInfo.processInfo.thermalState
        battery = UIDevice.current.batteryLevel
        guard let r = run else { return }
        r.sample(hud: hud, thermal: thermal)
        if r.elapsed >= r.seconds { finishTest() }
    }
}

/// One timed run: a sample every 5 seconds, then a plain-text report to share.
final class TestRun {
    struct Sample {
        let t: Double
        let fps: Double
        let detMs: Double
        let thermal: ProcessInfo.ThermalState
    }

    let seconds: Double
    let detector: DetectorChoice
    let input: String
    let compute: ComputeChoice
    let names: Bool
    var note = ""
    private let t0: CFTimeInterval
    private let battery0: Float
    private let thermal0: ProcessInfo.ThermalState
    private var lastT: CFTimeInterval
    private var lastFrames: Int
    private var samples: [Sample] = []
    private var nameMs: [Double] = []

    init(seconds: Double, detector: DetectorChoice, input: String, compute: ComputeChoice, names: Bool,
         frames: Int, battery: Float, thermal: ProcessInfo.ThermalState) {
        let now = CACurrentMediaTime()
        self.seconds = seconds
        self.detector = detector
        self.input = input
        self.compute = compute
        self.names = names
        t0 = now
        lastT = now
        lastFrames = frames
        battery0 = battery
        thermal0 = thermal
    }

    var elapsed: Double { CACurrentMediaTime() - t0 }

    func sample(hud: Hud, thermal: ProcessInfo.ThermalState) {
        let now = CACurrentMediaTime()
        guard now - lastT >= 1 else { return }
        let fps = Double(max(0, hud.frames - lastFrames)) / (now - lastT)
        samples.append(Sample(t: now - t0, fps: fps, detMs: hud.detMs, thermal: thermal))
        if hud.nameMs > 0 { nameMs.append(hud.nameMs) }
        lastT = now
        lastFrames = hud.frames
    }

    func report(battery: Float) -> String {
        let fps = samples.map(\.fps)
        let det = samples.map(\.detMs).filter { $0 > 0 }
        var lines = [
            "AI VIEW nativo · prova di \(mmss(elapsed))" + (note.isEmpty ? "" : " (\(note))"),
            "Telefono: \(deviceModel()) · iOS \(UIDevice.current.systemVersion)",
            "Oggetti: \(detector.title) \(input) · motore: \(compute.title) · marca/modello: \(names ? "sì" : "no")",
            String(format: "FPS medi: %.1f (la fotocamera ne dà al massimo 30)", avg(fps)),
        ]
        let dm = median(det)
        if dm > 0 {
            lines.append(String(format: "Oggetti: %.1f ms mediana, %.1f ms p90 → capacità circa %.0f FPS",
                                dm, percentile(det, 0.9), 1000 / dm))
        }
        if names, !nameMs.isEmpty {
            lines.append(String(format: "Marca/modello: %.1f ms", median(nameMs)))
        }
        if fps.count >= 4, det.count >= 4 {
            let k = max(1, fps.count / 4), j = max(1, det.count / 4)
            lines.append(String(format: "Inizio → fine: %.1f → %.1f FPS · oggetti %.1f → %.1f ms",
                                avg(fps.prefix(k)), avg(fps.suffix(k)), avg(det.prefix(j)), avg(det.suffix(j))))
        }
        let last = samples.last?.thermal ?? thermal0
        var heat = "Temperatura: \(thermalName(thermal0)) → \(thermalName(last))"
        if let hot = samples.first(where: { $0.thermal.rawValue > thermal0.rawValue }) {
            heat += " (cambia dopo \(mmss(hot.t)))"
        }
        lines.append(heat)
        if battery0 >= 0, battery >= 0 {
            lines.append("Batteria: \(Int((battery0 * 100).rounded()))% → \(Int((battery * 100).rounded()))%")
        }
        lines.append("FPS ogni 5 s: " + fps.map { String(format: "%.1f", $0) }.joined(separator: " "))
        lines.append("Oggetti ms ogni 5 s: " + det.map { String(format: "%.1f", $0) }.joined(separator: " "))
        return lines.joined(separator: "\n")
    }
}
