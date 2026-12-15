import XCTest
import CoreData
import SwiftData
@testable import TheVoid

final class SchemaTests: XCTestCase {
    @MainActor func testSwiftDataCloudKitShapeMatchesDerivedDevelopmentSchema() throws {
        let model = try XCTUnwrap(NSManagedObjectModel.makeManagedObjectModel(for: [CheckIn.self]))
        XCTAssertEqual(model.entities.compactMap(\.name), ["CheckIn"])
        let entity = try XCTUnwrap(model.entities.first)
        XCTAssertTrue(entity.relationshipsByName.isEmpty)
        let types = entity.attributesByName.mapValues { $0.attributeType.rawValue }
        XCTAssertEqual(types, ["createdAt": 900, "energy": 500, "id": 1100, "isShared": 800,
                               "mlSuggested": 800, "pleasantness": 500, "text": 700, "words": 1800,
                               "backPhotoData": 1000, "frontPhotoData": 1000, "photoThumbnailData": 1000])
        XCTAssertEqual(entity.attributesByName["words"]?.valueTransformerName, "NSSecureUnarchiveFromData")
        print("SCHEMA_EVIDENCE CheckIn Core Data attribute raw types: \(types)")
    }
}
