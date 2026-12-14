import SwiftUI
import SwiftData

@main
struct TheVoidApp: App {
    @State private var engine = Engine()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(engine)
                .onOpenURL { engine.handle(url: $0) }
        }
        .modelContainer(engine.container)
    }
}
