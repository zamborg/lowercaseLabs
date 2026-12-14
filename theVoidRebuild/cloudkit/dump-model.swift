import Foundation
import SwiftData
import CoreData

@main struct DumpCheckInModel {
    @MainActor static func main() throws {
        guard let model = NSManagedObjectModel.makeManagedObjectModel(for: [CheckIn.self]) else {
            throw NSError(domain: "VoidSchema", code: 1, userInfo: [NSLocalizedDescriptionKey: "SwiftData did not produce a managed object model"])
        }
        var entities: [[String: Any]] = []
        for entity in model.entities.sorted(by: { ($0.name ?? "") < ($1.name ?? "") }) {
            let attributes = entity.attributesByName.values.sorted { $0.name < $1.name }.map { attribute -> [String: Any] in
                ["name": attribute.name, "type": attribute.attributeType.rawValue,
                 "class": attribute.attributeValueClassName ?? "", "optional": attribute.isOptional,
                 "transient": attribute.isTransient, "transformer": attribute.valueTransformerName ?? "",
                 "externalBinary": attribute.allowsExternalBinaryDataStorage]
            }
            entities.append(["name": entity.name ?? "", "class": entity.managedObjectClassName ?? "",
                             "attributes": attributes, "relationships": entity.relationshipsByName.keys.sorted()])
        }
        let data = try JSONSerialization.data(withJSONObject: entities, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    }
}
