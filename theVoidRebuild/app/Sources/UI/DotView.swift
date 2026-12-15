import SwiftUI

/// Flat solid circle for one colour stop; smooth OKLab conic + radial wash for multiple stops.
/// Never slices or wedges (SPEC Tier 1 §3, PROTOTYPE.md "Dots").
struct DotView: View, Equatable {
    let stops: [OKLab]
    let seedID: String
    let size: CGFloat

    var body: some View {
        if stops.count <= 1 {
            Circle()
                .fill(stops.first?.color ?? PadColor.neutral.color)
                .frame(width: size, height: size)
        } else {
            MultiStopDotCanvas(stops: stops, seedID: seedID)
                .frame(width: size, height: size)
        }
    }

    static let conicSampleCount = 24

    static func smoothConicOKLabs(for stops: [OKLab]) -> [(oklab: OKLab, location: Double)] {
        let count = stops.count
        var result: [(OKLab, Double)] = []
        result.reserveCapacity(conicSampleCount + 1)
        for k in 0...conicSampleCount {
            let frac = Double(k) / Double(conicSampleCount)
            let scaled = frac * Double(count)
            let idx0 = Int(floor(scaled)) % count
            let idx1 = (idx0 + 1) % count
            let t = scaled - floor(scaled)
            let smooth = t * t * (3 - 2 * t)
            result.append((stops[idx0].mix(stops[idx1], smooth), frac))
        }
        return result
    }

    static func averageOKLab(_ stops: [OKLab]) -> OKLab {
        let inv = 1.0 / Double(max(1, stops.count))
        var l = 0.0, a = 0.0, b = 0.0
        for s in stops {
            l += s.L
            a += s.a
            b += s.b
        }
        return OKLab(L: l * inv, a: a * inv, b: b * inv)
    }

    /// Deterministic starting angle in degrees from FNV-1a hash of the dot id.
    static func angleDegrees(for id: String) -> Double {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in id.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return Double(hash % 360)
    }
}

private struct MultiStopDotCanvas: View, Equatable {
    let stops: [OKLab]
    let seedID: String

    var body: some View {
        Canvas(opaque: false, colorMode: .nonLinear, rendersAsynchronously: false) { context, size in
            let rect = CGRect(origin: .zero, size: size)
            let circle = Path(ellipseIn: rect)
            let center = CGPoint(x: rect.midX, y: rect.midY)
            let radius = min(rect.width, rect.height) / 2

            let conicStops = DotView.smoothConicOKLabs(for: stops).map {
                Gradient.Stop(color: $0.oklab.color, location: $0.location)
            }
            let startAngle = Angle.degrees(DotView.angleDegrees(for: seedID))

            context.clip(to: circle)
            context.fill(
                circle,
                with: .conicGradient(
                    Gradient(stops: conicStops),
                    center: center,
                    angle: startAngle
                )
            )

            // Radial wash of the average OKLab colour (90% at centre fading to 0% at 64% radius)
            // so adjacent stops blend organically and never read as slices.
            let avg = DotView.averageOKLab(stops).color
            context.fill(
                circle,
                with: .radialGradient(
                    Gradient(stops: [
                        .init(color: avg.opacity(0.90), location: 0),
                        .init(color: avg.opacity(0), location: 1)
                    ]),
                    center: center,
                    startRadius: 0,
                    endRadius: radius * 0.64
                )
            )
        }
    }
}
