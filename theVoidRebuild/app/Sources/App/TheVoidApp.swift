import SwiftData
import SwiftUI

@main
struct TheVoidApp: App {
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
