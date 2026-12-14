import CloudKit
import SwiftData
import SwiftUI
import UIKit

@main
struct TheVoidApp: App {
    @UIApplicationDelegateAdaptor(VoidAppDelegate.self) private var appDelegate
    @State private var engine = Engine()
    @Environment(\.scenePhase) private var scenePhase

    private let forcedScheme: ColorScheme? = {
        let args = ProcessInfo.processInfo.arguments
        if let idx = args.firstIndex(of: "-appearance"), idx + 1 < args.count {
            switch args[idx + 1].lowercased() {
            case "dark": return .dark
            case "light": return .light
            default: return nil
            }
        }
        return nil
    }()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(engine)
                .preferredColorScheme(forcedScheme)
                .onAppear {
                    VoidAppBridge.shared.attach(engine: engine)
                }
                .onOpenURL { engine.handle(url: $0) }
                .onChange(of: scenePhase) { _, phase in
                    if phase == .active {
                        Task { await engine.refreshFriends() }
                    }
                }
        }
        .modelContainer(engine.container)
    }
}

/// Bridges UIKit AppDelegate / SceneDelegate callbacks (remote notifications, CKShare acceptance)
/// to the active `Engine` without doing any heavy work during app launch.
@MainActor
final class VoidAppBridge {
    static let shared = VoidAppBridge()
    private(set) weak var engine: Engine?
    private var pendingShareURLs: [URL] = []

    func attach(engine: Engine) {
        self.engine = engine
        if !pendingShareURLs.isEmpty {
            let urls = pendingShareURLs
            pendingShareURLs.removeAll()
            for url in urls {
                engine.handle(url: url)
            }
        }
    }

    func handleRemoteNotification() async {
        await engine?.refreshFriends()
    }

    func handleShareMetadata(_ metadata: CKShare.Metadata) {
        // Routes CKShare URL immediately; will also route directly to `engine.acceptShare(_:)`
        // once Sol lands the CloudKit acceptance signature on Engine.
        if let url = metadata.share.url {
            if let engine {
                engine.handle(url: url)
            } else {
                pendingShareURLs.append(url)
            }
        }
    }
}

final class VoidAppDelegate: NSObject, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        configurationForConnecting connectingSceneSession: UISceneSession,
        options: UIScene.ConnectionOptions
    ) -> UISceneConfiguration {
        let config = UISceneConfiguration(name: nil, sessionRole: connectingSceneSession.role)
        config.delegateClass = VoidSceneDelegate.self
        return config
    }

    func application(
        _ application: UIApplication,
        didReceiveRemoteNotification userInfo: [AnyHashable: Any]
    ) async -> UIBackgroundFetchResult {
        await VoidAppBridge.shared.handleRemoteNotification()
        return .newData
    }
}

final class VoidSceneDelegate: NSObject, UIWindowSceneDelegate {
    func windowScene(
        _ windowScene: UIWindowScene,
        userDidAcceptCloudKitShareWith cloudKitShareMetadata: CKShare.Metadata
    ) {
        VoidAppBridge.shared.handleShareMetadata(cloudKitShareMetadata)
    }
}
