import SwiftUI

/// A position on the tagging pad. x = pleasantness, y = energy, both -1...1.
struct PadPoint: Hashable, Sendable, Codable {
    var pleasantness: Double
    var energy: Double
    static let center = PadPoint(pleasantness: 0, energy: 0)
    func distance(to o: PadPoint) -> Double { hypot(pleasantness - o.pleasantness, energy - o.energy) }
    enum Quadrant: Sendable { case highUnpleasant, highPleasant, lowUnpleasant, lowPleasant }
    var quadrant: Quadrant {
        switch (energy >= 0, pleasantness >= 0) {
        case (true, false): .highUnpleasant
        case (true, true): .highPleasant
        case (false, false): .lowUnpleasant
        case (false, true): .lowPleasant
        }
    }
}

/// A colour in OKLab. Blending happens here, never in RGB.
struct OKLab: Hashable, Sendable, Codable {
    var L: Double, a: Double, b: Double

    init(L: Double, a: Double, b: Double) { self.L = L; self.a = a; self.b = b }

    init(hex: UInt32) {
        func lin(_ c: Double) -> Double { c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
        let r = lin(Double((hex >> 16) & 255) / 255), g = lin(Double((hex >> 8) & 255) / 255), bl = lin(Double(hex & 255) / 255)
        let l = cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * bl)
        let m = cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * bl)
        let s = cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * bl)
        L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
        a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
        b = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    }

    func mix(_ o: OKLab, _ t: Double) -> OKLab {
        OKLab(L: L + (o.L - L) * t, a: a + (o.a - a) * t, b: b + (o.b - b) * t)
    }

    /// sRGB components 0...1.
    var rgb: (r: Double, g: Double, b: Double) {
        let l = pow(L + 0.3963377774 * a + 0.2158037573 * b, 3)
        let m = pow(L - 0.1055613458 * a - 0.0638541728 * b, 3)
        let s = pow(L - 0.0894841775 * a - 1.2914855480 * b, 3)
        func enc(_ c: Double) -> Double {
            let v = c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1 / 2.4) - 0.055
            return Swift.min(1, Swift.max(0, v))
        }
        return (enc(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
                enc(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
                enc(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))
    }

    var color: Color { let c = rgb; return Color(.sRGB, red: c.r, green: c.g, blue: c.b) }

    /// "#rrggbb", for storage in a SharedDot.
    var hex: String {
        let c = rgb
        return String(format: "#%02x%02x%02x", Int((c.r * 255).rounded()), Int((c.g * 255).rounded()), Int((c.b * 255).rounded()))
    }

    init?(hexString: String) {
        let s = hexString.hasPrefix("#") ? String(hexString.dropFirst()) : hexString
        guard s.count == 6, let v = UInt32(s, radix: 16) else { return nil }
        self.init(hex: v)
    }
}

/// The one colour function. Design pick "Deep" (SPEC.md, Tier 2).
enum PadColor {
    static let highUnpleasant = OKLab(hex: 0xd9262f)
    static let highPleasant = OKLab(hex: 0xf29d00)
    static let lowUnpleasant = OKLab(hex: 0x2741cf)
    static let lowPleasant = OKLab(hex: 0x0e9466)
    static let neutral = OKLab(hex: 0x8f8a99)

    /// Bilinear blend of the four quadrant colours in OKLab, eased toward the
    /// neutral centre. Matches the prototype's `labAt`.
    static func lab(_ p: PadPoint) -> OKLab {
        let u = (p.pleasantness.clamped() + 1) / 2, v = (p.energy.clamped() + 1) / 2
        let c = lowUnpleasant.mix(lowPleasant, u).mix(highUnpleasant.mix(highPleasant, u), v)
        let r = Swift.min(1, hypot(p.pleasantness, p.energy) * 1.12)
        return neutral.mix(c, r * r * (3 - 2 * r))
    }

    static func color(_ p: PadPoint) -> Color { lab(p).color }

    /// The colour stops of a dot: the thumb position first, then each picked word
    /// whose pad position is far enough (> 0.45) from every stop already taken.
    /// One stop = a flat dot; several = a smooth gradient (never slices).
    /// FIX3 interface; the tag-only behaviour follows in its regression fix.
    static func stops(words: [String]) -> [OKLab] { stops(point: .center, words: words) }

    static func stops(point: PadPoint, words: [String]) -> [OKLab] {
        var pts = [point]
        for w in words {
            guard let wp = Feelings.position(of: w) else { continue }
            if pts.allSatisfy({ $0.distance(to: wp) > 0.45 }) { pts.append(wp) }
        }
        return pts.map(lab)
    }
}
