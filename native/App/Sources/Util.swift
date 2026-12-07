import Foundation
import SwiftUI

func median(_ values: [Double]) -> Double { percentile(values, 0.5) }

func percentile(_ values: [Double], _ q: Double) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, Int(Double(sorted.count) * q))]
}

func avg<C: Collection>(_ values: C) -> Double where C.Element == Double {
    values.isEmpty ? 0 : values.reduce(0, +) / Double(values.count)
}

func keepLast(_ values: inout [Double], _ v: Double, _ limit: Int) {
    values.append(v)
    if values.count > limit { values.removeFirst(values.count - limit) }
}

func mmss(_ seconds: Double) -> String {
    let s = Int(seconds.rounded())
    return String(format: "%d:%02d", s / 60, s % 60)
}

func thermalName(_ state: ProcessInfo.ThermalState) -> String {
    switch state {
    case .nominal: return "normale"
    case .fair: return "tiepido"
    case .serious: return "caldo, iOS rallenta"
    case .critical: return "critico"
    @unknown default: return "?"
    }
}

/// Hardware model, e.g. "iPhone14,3" for an iPhone 13 Pro Max.
func deviceModel() -> String {
    var info = utsname()
    uname(&info)
    return Mirror(reflecting: info.machine).children.reduce(into: "") { text, element in
        if let c = element.value as? Int8, c != 0 { text.append(Character(UnicodeScalar(UInt8(c)))) }
    }
}

/// Italian names and groups of the COCO classes (from aiview/labels.py, via the cloud build).
enum Names {
    private static let table: [String: [String]] = {
        guard let url = Bundled.url("labels_it", "json"), let data = try? Data(contentsOf: url),
              let table = try? JSONDecoder().decode([String: [String]].self, from: data) else { return [:] }
        return table
    }()

    static func italian(_ coco: String) -> String { table[coco]?.first ?? coco.uppercased() }

    static func group(_ coco: String) -> String {
        guard let entry = table[coco], entry.count > 1 else { return "object" }
        return entry[1]
    }
}

enum Palette {
    static func color(_ coco: String) -> Color {
        switch Names.group(coco) {
        case "vehicle": return Color(red: 0.26, green: 0.84, blue: 1.0)
        case "person": return Color(red: 1.0, green: 0.63, blue: 0.26)
        case "animal": return Color(red: 0.49, green: 1.0, blue: 0.60)
        case "street": return Color(red: 1.0, green: 0.82, blue: 0.40)
        default: return Color(red: 0.77, green: 0.55, blue: 1.0)
        }
    }
}
