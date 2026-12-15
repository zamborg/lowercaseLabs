import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// CPU-only image work. Every source reaches this same save path. No original
/// metadata dictionaries are copied into the newly encoded images.
enum PhotoImageProcessor {
    static let thumbnailPixels = 96 // Includes the outward inset; still covers a 28pt base circle @3x.
    static let thumbnailCanvasScale: CGFloat = 1 + 0.46 * 0.22
    static func prepare(_ pair: CapturedPhotoPair) throws -> CheckInPhotos {
        let back = try decoded(pair.backData, maxPixels: 2048)
        let front = try decoded(pair.frontData, maxPixels: 2048)
        return CheckInPhotos(backData: try encoded(back, type: .jpeg), frontData: try encoded(front, type: .jpeg),
                             thumbnailData: try encoded(composite(back: back, front: front), type: .png))
    }
    static func decoded(_ data: Data, maxPixels: Int) throws -> CGImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: maxPixels,
                kCGImageSourceShouldCacheImmediately: true] as CFDictionary) else { throw PhotoCaptureError.invalidImage }
        return image
    }
    static func encoded(_ image: CGImage, type: UTType) throws -> Data {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil) else { throw PhotoCaptureError.invalidImage }
        let properties: CFDictionary? = type == .jpeg ? [kCGImageDestinationLossyCompressionQuality: 0.88] as CFDictionary : nil
        CGImageDestinationAddImage(destination, image, properties)
        guard CGImageDestinationFinalize(destination) else { throw PhotoCaptureError.invalidImage }
        // ImageIO synthesizes an EXIF block even with nil properties. Remove
        // encoder-generated metadata too, after orientation is baked into pixels.
        return try strippedMetadata(data as Data, type: type)
    }

    private static func strippedMetadata(_ data: Data, type: UTType) throws -> Data {
        let bytes = [UInt8](data)
        if type == .jpeg {
            guard bytes.count >= 4, bytes[0] == 0xff, bytes[1] == 0xd8 else { throw PhotoCaptureError.invalidImage }
            var result = Data(bytes[0..<2]), offset = 2
            while offset < bytes.count {
                let start = offset
                guard bytes[offset] == 0xff else { throw PhotoCaptureError.invalidImage }
                while offset < bytes.count, bytes[offset] == 0xff { offset += 1 }
                guard offset < bytes.count else { throw PhotoCaptureError.invalidImage }
                let marker = bytes[offset]; offset += 1
                // Our freshly encoded JPEG has its metadata before the first scan.
                if marker == 0xda || marker == 0xd9 { result.append(contentsOf: bytes[start...]); return result }
                guard offset + 2 <= bytes.count else { throw PhotoCaptureError.invalidImage }
                let length = Int(bytes[offset]) * 256 + Int(bytes[offset + 1])
                guard length >= 2, offset + length <= bytes.count else { throw PhotoCaptureError.invalidImage }
                if marker != 0xe1 && marker != 0xed && marker != 0xfe {
                    result.append(contentsOf: bytes[start..<(offset + length)])
                }
                offset += length
            }
        } else if type == .png {
            guard bytes.starts(with: [137, 80, 78, 71, 13, 10, 26, 10]) else { throw PhotoCaptureError.invalidImage }
            var result = Data(bytes[0..<8]), offset = 8
            let metadata: Set<String> = ["eXIf", "tEXt", "zTXt", "iTXt", "tIME"]
            while offset + 12 <= bytes.count {
                let length = bytes[offset..<(offset + 4)].reduce(0) { $0 * 256 + Int($1) }
                let end = offset + length + 12
                guard end <= bytes.count else { throw PhotoCaptureError.invalidImage }
                let kind = String(decoding: bytes[(offset + 4)..<(offset + 8)], as: UTF8.self)
                if !metadata.contains(kind) { result.append(contentsOf: bytes[offset..<end]) }
                if kind == "IEND", end == bytes.count { return result }
                offset = end
            }
        }
        throw PhotoCaptureError.invalidImage
    }
    private static func composite(back: CGImage, front: CGImage) throws -> CGImage {
        let side = CGFloat(thumbnailPixels)
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: thumbnailPixels, height: thumbnailPixels,
                bitsPerComponent: 8, bytesPerRow: 0, space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw PhotoCaptureError.invalidImage }
        context.interpolationQuality = .high
        // .dot.ph: a full back circle, front diameter 46%, translated outward
        // by 22% of its own diameter at bottom-right. Include the entire overflow.
        let diameter = side / thumbnailCanvasScale
        let frontDiameter = diameter * 0.46
        let big = CGRect(x: 0, y: side - diameter, width: diameter, height: diameter)
        let small = CGRect(x: side - frontDiameter, y: 0, width: frontDiameter, height: frontDiameter)
        draw(back, in: big, context: context)
        // A transparent ring takes the actual light/dark screen's background colour.
        context.saveGState(); context.setBlendMode(.clear)
        let ring = diameter * (1.5 / 28) // Prototype's 1.5pt separator at the largest 28pt dot.
        context.fillEllipse(in: small.insetBy(dx: -ring, dy: -ring)); context.restoreGState()
        draw(front, in: small, context: context)
        guard let image = context.makeImage() else { throw PhotoCaptureError.invalidImage }
        return image
    }
    private static func draw(_ image: CGImage, in rect: CGRect, context: CGContext) {
        context.saveGState()
        context.addEllipse(in: rect); context.clip()
        let scale = max(rect.width / CGFloat(image.width), rect.height / CGFloat(image.height))
        let width = CGFloat(image.width) * scale, height = CGFloat(image.height) * scale
        context.draw(image, in: CGRect(x: rect.midX - width / 2, y: rect.midY - height / 2, width: width, height: height))
        context.restoreGState()
    }
}
