import Foundation
import UIKit

struct CapturedPhotoPair: Sendable, Equatable {
    let backData: Data
    let frontData: Data
}

/// A private, metadata-free pair plus the precomposed 96px two-circle thumbnail.
/// Prepare once when saving; pass this value to CheckIn.attachPhotos(_:).
struct CheckInPhotos: Sendable, Equatable {
    let backData: Data
    let frontData: Data
    let thumbnailData: Data
    static func prepare(_ pair: CapturedPhotoPair) async throws -> CheckInPhotos {
        try await Task.detached(priority: .utility) { try PhotoImageProcessor.prepare(pair) }.value
    }
}

@MainActor final class PhotoThumbnailCache {
    static let shared = PhotoThumbnailCache()
    /// Render the PNG at dotSize * canvasScale, top-leading inside a dotSize frame;
    /// its back circle then stays dotSize while the front circle extends outward.
    static let canvasScale = PhotoImageProcessor.thumbnailCanvasScale
    private final class Entry {
        let data: Data
        let image: UIImage
        init(data: Data, image: UIImage) { self.data = data; self.image = image }
    }
    private let images = NSCache<NSUUID, Entry>()
    init() { images.countLimit = 2000; images.totalCostLimit = 24 * 1024 * 1024 }
    /// Only thumbnail bytes enter this API; full photo data cannot be decoded here.
    func image(id: UUID, data: Data?) -> UIImage? {
        guard let data, !data.isEmpty else { remove(id: id); return nil }
        let key = id as NSUUID
        if let hit = images.object(forKey: key), hit.data == data { return hit.image }
        guard let cgImage = try? PhotoImageProcessor.decoded(data, maxPixels: PhotoImageProcessor.thumbnailPixels) else { return nil }
        let image = UIImage(cgImage: cgImage)
        images.setObject(Entry(data: data, image: image), forKey: key, cost: cgImage.bytesPerRow * cgImage.height)
        return image
    }
    func remove(id: UUID) { images.removeObject(forKey: id as NSUUID) }
}

extension CheckIn {
    func attachPhotos(_ photos: CheckInPhotos) {
        backPhotoData = photos.backData
        frontPhotoData = photos.frontData
        photoThumbnailData = photos.thumbnailData
    }

}
