import SwiftData
import XCTest
@testable import TheVoid

final class PhotoSeedTests: XCTestCase {
    @MainActor func test2000SeedContains500PreparedPhotosWithoutChangingTagGradients() throws {
        let store = EngineStore.make(inMemory: true)
        try EngineFixtures.seed(count: 2000, into: store.mainContext)
        let entries = try store.mainContext.fetch(FetchDescriptor<CheckIn>())
        XCTAssertEqual(entries.count, 2000)
        let photos = entries.filter(\.hasPhotos)
        XCTAssertEqual(photos.count, 500, "Mixed timeline perf must actually contain prepared photo dots")
        XCTAssertEqual(entries.filter { $0.dotColors.count > 1 }.count, 800)
        let first = try XCTUnwrap(photos.first)
        XCTAssertFalse(try XCTUnwrap(first.backPhotoData).isEmpty)
        XCTAssertFalse(try XCTUnwrap(first.frontPhotoData).isEmpty)
        XCTAssertFalse(try XCTUnwrap(first.photoThumbnailData).isEmpty)
        let image = try XCTUnwrap(PhotoThumbnailCache.shared.image(id: first.id, data: first.photoThumbnailData))
        XCTAssertEqual(image.size.width, 96)
        XCTAssertEqual(image.size.height, 96)
    }
    func testPhotoFixtureLaunchCannotUseRealStoreOrCloudKit() {
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-photoFixtures"]).isolated)
    }
}
