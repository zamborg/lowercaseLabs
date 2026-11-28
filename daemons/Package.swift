// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Daemons",
    platforms: [.macOS(.v13)],
    targets: [.executableTarget(name: "Daemons", path: "Sources")]
)
