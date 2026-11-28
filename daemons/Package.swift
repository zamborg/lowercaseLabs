// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Daemons",
    platforms: [.macOS(.v13)],
    targets: [
        .target(name: "DaemonsCore", path: "Sources/DaemonsCore"),
        .executableTarget(
            name: "Daemons",
            dependencies: ["DaemonsCore"],
            path: "Sources/Daemons"
        ),
        .testTarget(
            name: "DaemonsTests",
            dependencies: ["DaemonsCore"],
            path: "Tests/DaemonsTests"
        ),
    ]
)
