import CoreGraphics
import SwiftUI

/// Pre-rendered 56×56 OKLab pad bitmap computed once from `PadColor.lab`.
/// Scaled smoothly with `.interpolation(.high)` for both the main tagging pad and detail mini-pad.
enum PadBitmap {
    static let side = 56

    static let cgImage: CGImage = {
        let n = side
        var bytes = [UInt8](repeating: 255, count: n * n * 4)
        let denom = Double(n - 1)
        for row in 0..<n {
            // Top = high energy (+1), bottom = low energy (-1)
            let energy = 1.0 - (Double(row) / denom) * 2.0
            for col in 0..<n {
                // Left = unpleasant (-1), right = pleasant (+1)
                let pleasantness = (Double(col) / denom) * 2.0 - 1.0
                let rgb = PadColor.lab(PadPoint(pleasantness: pleasantness, energy: energy)).rgb
                let offset = (row * n + col) * 4
                bytes[offset] = UInt8((rgb.r * 255).rounded())
                bytes[offset + 1] = UInt8((rgb.g * 255).rounded())
                bytes[offset + 2] = UInt8((rgb.b * 255).rounded())
                bytes[offset + 3] = 255
            }
        }
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        return CGImage(
            width: n,
            height: n,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: n * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )!
    }()
}

struct PadBackgroundView: View {
    let cornerRadius: CGFloat

    var body: some View {
        ZStack {
            Image(decorative: PadBitmap.cgImage, scale: 1)
                .resizable()
                .interpolation(.high)

            // Faint white @22% cross lines through the centre, inset 12%
            Canvas { context, size in
                let insetX = size.width * 0.12
                let insetY = size.height * 0.12
                var path = Path()
                path.move(to: CGPoint(x: insetX, y: size.height / 2))
                path.addLine(to: CGPoint(x: size.width - insetX, y: size.height / 2))
                path.move(to: CGPoint(x: size.width / 2, y: insetY))
                path.addLine(to: CGPoint(x: size.width / 2, y: size.height - insetY))
                context.stroke(path, with: .color(.white.opacity(0.22)), lineWidth: 1)
            }
            .allowsHitTesting(false)
        }
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
    }
}
