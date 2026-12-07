import CoreML
import Foundation
import Vision

/// Files the cloud build puts in the app's Models folder.
enum Bundled {
    static func url(_ name: String, _ ext: String) -> URL? {
        Bundle.main.url(forResource: name, withExtension: ext, subdirectory: "Models")
    }
}

enum AppError: LocalizedError {
    case missing(String)
    case badTextBank
    case noCamera

    var errorDescription: String? {
        switch self {
        case .missing(let name): return "\(name) non trovato nell'app"
        case .badTextBank: return "testi di marca/modello non validi"
        case .noCamera: return "fotocamera posteriore non disponibile"
        }
    }
}

/// Which network finds the objects.
enum DetectorChoice: String, CaseIterable, Identifiable {
    case nano = "yolo11n"
    case small = "yolo11s"

    var id: String { rawValue }
    var title: String { self == .nano ? "YOLO nano" : "YOLO small (PC)" }
}

/// Where Core ML runs the networks.
enum ComputeChoice: String, CaseIterable, Identifiable {
    case neuralEngine, gpu, cpu

    var id: String { rawValue }

    var title: String {
        switch self {
        case .neuralEngine: return "Neural Engine"
        case .gpu: return "GPU"
        case .cpu: return "CPU"
        }
    }

    var units: MLComputeUnits {
        switch self {
        case .neuralEngine: return .cpuAndNeuralEngine
        case .gpu: return .cpuAndGPU
        case .cpu: return .cpuOnly
        }
    }
}

struct Detection {
    let label: String       // COCO class name
    let confidence: Float
    let box: CGRect         // 0...1, origin top-left, upright frame
    let visionBox: CGRect   // the same box as Vision gives it (origin bottom-left)
}

private func loadModel(_ name: String, _ units: MLComputeUnits) throws -> MLModel {
    guard let url = Bundled.url(name, "mlmodelc") else { throw AppError.missing(name) }
    let config = MLModelConfiguration()
    config.computeUnits = units
    return try MLModel(contentsOf: url, configuration: config)
}

/// YOLO11 exported by Ultralytics with NMS inside: Vision hands back labelled boxes.
final class ObjectDetector {
    private let request: VNCoreMLRequest
    let inputSize: String   // e.g. "384×640", as the network sees the frame

    init(_ choice: DetectorChoice, units: MLComputeUnits) throws {
        let model = try loadModel(choice.rawValue, units)
        let req = VNCoreMLRequest(model: try VNCoreMLModel(for: model))
        // the network's input has nearly the frame's proportions (384×640 for 720×1280),
        // so stretching it to fit distorts almost nothing and the boxes map back 1:1
        req.imageCropAndScaleOption = .scaleFill
        request = req
        let image = model.modelDescription.inputDescriptionsByName.values.compactMap { $0.imageConstraint }.first
        inputSize = image.map { "\($0.pixelsWide)×\($0.pixelsHigh)" } ?? "?"
    }

    func detect(_ frame: CVPixelBuffer, minConfidence: Float) throws -> [Detection] {
        let handler = VNImageRequestHandler(cvPixelBuffer: frame, orientation: .up, options: [:])
        try handler.perform([request])
        let found = request.results as? [VNRecognizedObjectObservation] ?? []
        return found.compactMap { o in
            guard let top = o.labels.first, top.confidence >= minConfidence else { return nil }
            let b = o.boundingBox
            return Detection(label: top.identifier, confidence: top.confidence,
                             box: CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height),
                             visionBox: b)
        }
    }
}

/// Make/model and colour of a car: the MobileCLIP2-S0 image embedding compared with text
/// embeddings made in the cloud build from the same prompts the PC uses (aiview/attributes.py).
final class CarNamer {
    private struct Group: Decodable {
        let labels: [String]
        let offset: Int
        let makes: [String]?
    }

    private struct Bank: Decodable {
        let dim: Int
        let scale: Float
        let groups: [String: Group]
    }

    private let request: VNCoreMLRequest
    private let bank: Bank
    private let vectors: [Float]

    init(units: MLComputeUnits) throws {
        let req = VNCoreMLRequest(model: try VNCoreMLModel(for: try loadModel("mobileclip2_s0", units)))
        req.imageCropAndScaleOption = .scaleFit   // the whole car, like the PC's square padding
        request = req
        guard let bankURL = Bundled.url("text_bank", "json"), let vectorsURL = Bundled.url("text_bank", "bin") else {
            throw AppError.missing("text_bank")
        }
        bank = try JSONDecoder().decode(Bank.self, from: Data(contentsOf: bankURL))
        let data = try Data(contentsOf: vectorsURL)
        var floats = [Float](repeating: 0, count: data.count / MemoryLayout<Float>.size)
        _ = floats.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        vectors = floats
        let rows = bank.groups.values.map { $0.offset + $0.labels.count }.max() ?? 0
        guard bank.dim > 0, rows > 0, vectors.count >= rows * bank.dim,
              bank.groups["model"] != nil, bank.groups["color"] != nil else { throw AppError.badTextBank }
    }

    /// `box` in Vision coordinates (0...1, origin bottom-left). Returns the text to show.
    func name(_ frame: CVPixelBuffer, box: CGRect) throws -> String? {
        let roi = box.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        guard roi.width > 0.01, roi.height > 0.01 else { return nil }
        request.regionOfInterest = roi
        let handler = VNImageRequestHandler(cvPixelBuffer: frame, orientation: .up, options: [:])
        try handler.perform([request])
        guard let observation = request.results?.first as? VNCoreMLFeatureValueObservation,
              let array = observation.featureValue.multiArrayValue, array.count == bank.dim,
              let models = bank.groups["model"], let colors = bank.groups["color"] else { return nil }
        var v = [Float](repeating: 0, count: bank.dim)
        for i in 0..<bank.dim { v[i] = array[i].floatValue }
        let norm = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
        guard norm > 0 else { return nil }
        for i in 0..<bank.dim { v[i] /= norm }

        let pModel = probabilities(v, models)
        let color = best(colors.labels, probabilities(v, colors)).label
        guard let top = pModel.indices.max(by: { pModel[$0] < pModel[$1] }) else { return nil }
        if pModel[top] >= 0.25 {
            return "\(models.labels[top].uppercased()) \(Int(pModel[top] * 100))% · \(color)"
        }
        if let makes = models.makes, makes.count == pModel.count {
            let make = best(makes, pModel)
            if make.p >= 0.35 {
                return "\(make.label.uppercased()) \(Int(make.p * 100))% · \(color)"
            }
        }
        return color
    }

    private func probabilities(_ v: [Float], _ group: Group) -> [Float] {
        let dim = bank.dim
        let scale = bank.scale
        var logits = [Float](repeating: 0, count: group.labels.count)
        vectors.withUnsafeBufferPointer { t in
            for r in 0..<group.labels.count {
                let base = (group.offset + r) * dim
                var s: Float = 0
                for i in 0..<dim { s += v[i] * t[base + i] }
                logits[r] = scale * s
            }
        }
        let top = logits.max() ?? 0
        var sum: Float = 0
        for r in logits.indices {
            logits[r] = expf(logits[r] - top)
            sum += logits[r]
        }
        return logits.map { $0 / sum }
    }

    /// Label with the highest total probability (several rows can share a label).
    private func best(_ labels: [String], _ p: [Float]) -> (label: String, p: Float) {
        var total: [String: Float] = [:]
        for (label, x) in zip(labels, p) { total[label, default: 0] += x }
        let top = total.max { $0.value < $1.value }
        return (top?.key ?? "", top?.value ?? 0)
    }
}
