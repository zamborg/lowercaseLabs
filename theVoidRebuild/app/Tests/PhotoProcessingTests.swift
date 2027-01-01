import AVFoundation
import CloudKit
import ImageIO
import SwiftData
import UniformTypeIdentifiers
import UIKit
import XCTest
@testable import TheVoid

final class PhotoProcessingTests: XCTestCase {
    func testBothImagesAndThumbnailStripMetadataAndNormalizeOrientation() async throws {
        let pair = try PhotoTestImages.pair()
        XCTAssertNotNil(try PhotoTestImages.properties(pair.backData)[kCGImagePropertyGPSDictionary])
        let prepared = try await CheckInPhotos.prepare(pair)
        for data in [prepared.backData, prepared.frontData, prepared.thumbnailData] {
            let properties = try PhotoTestImages.properties(data)
            for key in [kCGImagePropertyGPSDictionary, kCGImagePropertyExifDictionary, kCGImagePropertyExifAuxDictionary, kCGImagePropertyIPTCDictionary, kCGImagePropertyTIFFDictionary] {
                XCTAssertNil(properties[key], "Private source metadata must never survive save: \(key)")
            }
        }
        let back = try PhotoTestImages.properties(prepared.backData)
        XCTAssertEqual(back[kCGImagePropertyPixelWidth] as? Int, 120)
        XCTAssertEqual(back[kCGImagePropertyPixelHeight] as? Int, 80)
        let thumbnail = try PhotoTestImages.properties(prepared.thumbnailData)
        XCTAssertEqual(thumbnail[kCGImagePropertyPixelWidth] as? Int, 96)
        XCTAssertEqual(thumbnail[kCGImagePropertyPixelHeight] as? Int, 96)
        print("PHOTO_EVIDENCE synthetic live-size sample thumbnail_bytes=\(prepared.thumbnailData.count)")
    }

    func testPhotoDotGeometryUsesBottomRightFrontCircleAndTransparentRing() async throws {
        // Red back / blue front makes the prototype geometry observable in pixels.
        let photos = try await CheckInPhotos.prepare(PhotoTestImages.pair())
        let front = try PhotoTestImages.pixel(photos.thumbnailData, x: 76, y: 76)
        let oldInset = try PhotoTestImages.pixel(photos.thumbnailData, x: 20, y: 20)
        let ring = try PhotoTestImages.pixel(photos.thumbnailData, x: 76, y: 54)
        XCTAssertGreaterThan(front.blue, front.red * 2, "The bottom-right inset centre must be the front photo")
        XCTAssertEqual(front.alpha, 255)
        XCTAssertGreaterThan(oldInset.red, oldInset.blue * 2, "The capture-screen top-left inset must not be used for the dot")
        XCTAssertEqual(ring.alpha, 0, "The separating ring must reveal either light or dark background")
    }
    @MainActor func testLiveCaptureBoundaryUsesTheSamePreparedDiskSaveAndPrivateProjection() async throws {
        // Substitute only hardware samples, never the prepare/save/thumbnail pipeline.
        let source = InjectedPhotoSource(pair: try PhotoTestImages.pair())
        let controller = PhotoCaptureController(source: source)
        await controller.start(); await controller.capture()
        let photos = try await CheckInPhotos.prepare(XCTUnwrap(controller.photo))
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "LivePhoto.store")
        let id = UUID()
        do {
            let store = EngineStore.make(inMemory: false, url: url)
            let entry = CheckIn(id: id, words: ["calm", "angry"], isShared: true)
            entry.attachPhotos(photos)
            store.mainContext.insert(entry)
            try store.mainContext.save()
        }
        let store = EngineStore.make(inMemory: false, url: url)
        let entry = try XCTUnwrap(store.mainContext.fetch(FetchDescriptor<CheckIn>()).first)
        XCTAssertTrue(entry.hasPhotos)
        XCTAssertEqual(entry.backPhotoData, photos.backData)
        XCTAssertEqual(entry.frontPhotoData, photos.frontData)
        let image = try XCTUnwrap(PhotoThumbnailCache.shared.image(id: id, data: entry.photoThumbnailData))
        XCTAssertEqual(image.size, CGSize(width: 96, height: 96))
        let dot = try XCTUnwrap(SharedDotPayload.shared(entry))
        XCTAssertEqual(Set(Mirror(reflecting: dot).children.compactMap(\.label)), ["id", "hour", "colors"])
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(dot)) as? [String: Any])
        XCTAssertEqual(Set(json.keys), ["id", "hour", "colors"])
        let record = SharedRecords.dot(id: dot.id, ownerID: "peer", hour: dot.hour, colors: dot.colors)
        XCTAssertEqual(Set(record.allKeys()), ["id", "ownerId", "createdAt", "colors"])
        XCTAssertEqual(dot.colors, PadColor.stops(words: entry.words).map(\.hex))
        for data in [try XCTUnwrap(entry.backPhotoData), try XCTUnwrap(entry.frontPhotoData), try XCTUnwrap(entry.photoThumbnailData)] {
            XCTAssertNil(try PhotoTestImages.properties(data)[kCGImagePropertyGPSDictionary])
        }
    }
    @MainActor func testInvalidPairCannotReplaceExistingPhotos() async {
        let entry = CheckIn()
        let original = CheckInPhotos(backData: Data([1]), frontData: Data([2]), thumbnailData: Data([3]))
        entry.attachPhotos(original)
        do {
            entry.attachPhotos(try await CheckInPhotos.prepare(CapturedPhotoPair(backData: Data(), frontData: Data([9]))))
            XCTFail("Invalid input must fail before the existing photo can change")
        } catch { }
        XCTAssertEqual(entry.backPhotoData, original.backData)
        XCTAssertEqual(entry.frontPhotoData, original.frontData)
        XCTAssertEqual(entry.photoThumbnailData, original.thumbnailData)
    }
    @MainActor func testThumbnailIsDecodedOnceAndInvalidatesWhenTheSameIDChanges() async throws {
        let photos = try await CheckInPhotos.prepare(PhotoTestImages.pair())
        let other = try await CheckInPhotos.prepare(PhotoTestImages.pair(swapped: true))
        let cache = PhotoThumbnailCache()
        let id = UUID()
        let first = try XCTUnwrap(cache.image(id: id, data: photos.thumbnailData))
        XCTAssertTrue(first === cache.image(id: id, data: photos.thumbnailData))
        let changed = try XCTUnwrap(cache.image(id: id, data: other.thumbnailData))
        XCTAssertFalse(first === changed)
        XCTAssertTrue(changed === cache.image(id: id, data: other.thumbnailData))
        cache.remove(id: id)
        XCTAssertFalse(changed === cache.image(id: id, data: other.thumbnailData))
        XCTAssertNil(cache.image(id: UUID(), data: nil))
    }
    func testFixtureUsesTheIdenticalProcessorAndReportsActualPNGBytes() async throws {
        let back = try XCTUnwrap(Bundle.main.url(forResource: "photo-back", withExtension: "jpg"))
        let front = try XCTUnwrap(Bundle.main.url(forResource: "photo-front", withExtension: "jpg"))
        let photos = try await CheckInPhotos.prepare(CapturedPhotoPair(backData: Data(contentsOf: back), frontData: Data(contentsOf: front)))
        XCTAssertEqual(try PhotoTestImages.properties(photos.thumbnailData)[kCGImagePropertyPixelWidth] as? Int, 96)
        print("PHOTO_EVIDENCE fixture thumbnail_96px_png_bytes=\(photos.thumbnailData.count) back_jpeg_bytes=\(photos.backData.count) front_jpeg_bytes=\(photos.frontData.count)")
    }
}

enum PhotoTestImages {
    static func pair(swapped: Bool = false) throws -> CapturedPhotoPair {
        let a = try jpeg(red: 0.85, blue: 0.1), b = try jpeg(red: 0.1, blue: 0.85)
        return CapturedPhotoPair(backData: swapped ? b : a, frontData: swapped ? a : b)
    }
    static func jpeg(red: CGFloat, blue: CGFloat) throws -> Data {
        let ctx = try XCTUnwrap(CGContext(data: nil, width: 80, height: 120, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(red: red, green: 0.3, blue: blue, alpha: 1); ctx.fill(CGRect(x: 0, y: 0, width: 80, height: 120))
        let data = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), [kCGImagePropertyOrientation: 6,
            kCGImagePropertyGPSDictionary: [kCGImagePropertyGPSLatitude: 12.3, kCGImagePropertyGPSLongitude: 34.5],
            kCGImagePropertyExifDictionary: [kCGImagePropertyExifUserComment: "private camera comment"],
            kCGImagePropertyTIFFDictionary: [kCGImagePropertyTIFFArtist: "private author"]] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return data as Data
    }
    static func pixel(_ data: Data, x: Int, y: Int) throws -> (red: Int, blue: Int, alpha: Int) {
        let source = try XCTUnwrap(CGImageSourceCreateWithData(data as CFData, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let context = try XCTUnwrap(CGContext(data: nil, width: image.width, height: image.height,
            bitsPerComponent: 8, bytesPerRow: image.width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue))
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        let bytes = try XCTUnwrap(context.data).assumingMemoryBound(to: UInt8.self)
        let offset = y * context.bytesPerRow + x * 4
        return (Int(bytes[offset]), Int(bytes[offset + 2]), Int(bytes[offset + 3]))
    }
    static func properties(_ data: Data) throws -> [CFString: Any] {
        let source = try XCTUnwrap(CGImageSourceCreateWithData(data as CFData, nil))
        return try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
    }
}

@MainActor final class InjectedPhotoSource: PhotoCaptureSource {
    let requiresCameraPermission: Bool
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var fixturePreviewPair: CapturedPhotoPair? { nil }
    let pair: CapturedPhotoPair
    var zoom: PhotoZoom?
    private(set) var zoomChanges: [(factor: CGFloat, animated: Bool)] = []
    private(set) var zoomChangeCountAtCapture: Int?
    var starts = 0, captures = 0, stops = 0
    var startDelay: Duration = .zero
    var captureDelay: Duration = .zero
    init(pair: CapturedPhotoPair, requiresCameraPermission: Bool = false) { self.pair = pair; self.requiresCameraPermission = requiresCameraPermission }
    func start() async throws { starts += 1; try await Task.sleep(for: startDelay) }
    func setZoom(_ factor: CGFloat, animated: Bool) async { zoomChanges.append((factor, animated)) }
    func capture() async throws -> CapturedPhotoPair {
        zoomChangeCountAtCapture = zoomChanges.count
        captures += 1
        try await Task.sleep(for: captureDelay)
        return pair
    }
    func stop() async { stops += 1 }
}
