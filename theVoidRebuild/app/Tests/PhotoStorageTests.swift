import CoreData
import SwiftData
import XCTest
@testable import TheVoid

final class PhotoStorageTests: XCTestCase {
    @MainActor func testPhotoFieldsAreOptionalBinaryWithExternalFullImages() throws {
        let model = try XCTUnwrap(NSManagedObjectModel.makeManagedObjectModel(for: [CheckIn.self]))
        let fields = try XCTUnwrap(model.entities.first).attributesByName
        for name in ["backPhotoData", "frontPhotoData", "photoThumbnailData"] {
            let field = try XCTUnwrap(fields[name], "Missing persistent photo field \(name)")
            XCTAssertEqual(field.attributeType, .binaryDataAttributeType)
            XCTAssertTrue(field.isOptional)
            XCTAssertEqual(field.allowsExternalBinaryDataStorage, name != "photoThumbnailData")
        }
    }
    @MainActor func testPhotoPairAndThumbnailSurviveStoreReopen() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "Photos.store")
        let id = UUID()
        let photos = CheckInPhotos(backData: Data(repeating: 31, count: 180_000), frontData: Data(repeating: 72, count: 170_000), thumbnailData: Data([1, 2, 3]))
        do {
            let store = EngineStore.make(inMemory: false, url: url)
            let entry = CheckIn(id: id, text: "A private photo", words: ["calm"])
            entry.attachPhotos(photos)
            store.mainContext.insert(entry)
            try store.mainContext.save()
        }
        do {
            let store = EngineStore.make(inMemory: false, url: url)
            let entry = try XCTUnwrap(store.mainContext.fetch(FetchDescriptor<CheckIn>()).first)
            XCTAssertEqual(entry.id, id)
            XCTAssertEqual(entry.backPhotoData, photos.backData)
            XCTAssertEqual(entry.frontPhotoData, photos.frontData)
            XCTAssertEqual(entry.photoThumbnailData, photos.thumbnailData)
            XCTAssertTrue(entry.hasPhotos)
            XCTAssertEqual(entry.text, "A private photo")
            store.mainContext.delete(entry)
            try store.mainContext.save()
        }
        let store = EngineStore.make(inMemory: false, url: url)
        XCTAssertEqual(try store.mainContext.fetchCount(FetchDescriptor<CheckIn>()), 0)
    }
}
