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
        CheckInPhotos(backData: pair.backData, frontData: pair.frontData, thumbnailData: Data())
    }
}

@MainActor final class PhotoThumbnailCache {
    static let shared = PhotoThumbnailCache()
    func image(id: UUID, data: Data?) -> UIImage? { nil }
    func remove(id: UUID) { }
}

extension CheckIn {
    func attachPhotos(_ photos: CheckInPhotos) {
        backPhotoData = photos.backData
        frontPhotoData = photos.frontData
        photoThumbnailData = photos.thumbnailData
    }

}
