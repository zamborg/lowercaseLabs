import AppKit
import DaemonsCore

private final class ActionItem: NSMenuItem {
    private let handler: () -> Void

    init(_ title: String, key: String = "", handler: @escaping () -> Void) {
        self.handler = handler
        super.init(title: title, action: #selector(invoke), keyEquivalent: key)
        target = self
    }

    required init(coder: NSCoder) { fatalError("Action items are created programmatically.") }

    @objc private func invoke() { handler() }
}

private final class MenuController: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private let services = Services()
    private let queue = DispatchQueue(label: "dev.lowercaselabs.daemons.services")
    private let statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private let menu = NSMenu()
    private var current: Snapshot?
    private var busy = false
    private var performing = false
    private var timer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem.menu = menu
        menu.delegate = self
        render()
        if CommandLine.arguments.contains("--start-at-login") {
            perform { try self.services.startLoginServices() }
        } else {
            refresh()
        }
        timer = Timer.scheduledTimer(withTimeInterval: 8, repeats: true) { [weak self] _ in
            self?.refresh()
        }
    }

    func menuWillOpen(_ menu: NSMenu) { refresh() }

    private func update(_ snapshot: Snapshot) {
        if current != snapshot {
            current = snapshot
            render()
        }
    }

    private func refresh() {
        guard !busy, !performing else { return }
        busy = true
        queue.async {
            let snapshot = self.services.snapshot()
            DispatchQueue.main.async {
                self.busy = false
                self.update(snapshot)
            }
        }
    }

    private func perform(_ action: @escaping () throws -> Void) {
        guard !performing else { return }
        performing = true
        queue.async {
            var problem: String?
            do { try action() } catch { problem = error.localizedDescription }
            let snapshot = self.services.snapshot()
            DispatchQueue.main.async {
                self.performing = false
                self.update(snapshot)
                if let problem { self.alert(problem) }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { self.refresh() }
            }
        }
    }

    private func alert(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "Daemons"
        alert.informativeText = message
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }

    private func label(_ title: String) -> NSMenuItem {
        NSMenuItem(title: title, action: nil, keyEquivalent: "")
    }

    private func render() {
        let rows = current?.services ?? []
        let problems = current?.problems ?? []
        let needsAttention = !problems.isEmpty ||
            rows.contains { $0.problem != nil || $0.status.hasPrefix("Failed") }
        let icon = needsAttention ? "exclamationmark.circle" : "bolt.horizontal.circle"
        let tooltip = needsAttention ? "Daemons — needs attention" : "Daemons"
        statusItem.button?.image = NSImage(systemSymbolName: icon, accessibilityDescription: tooltip)
        statusItem.button?.toolTip = tooltip

        menu.removeAllItems()
        for problem in problems { menu.addItem(label(problem)) }

        menu.addItem(label("CLI Services"))
        if current == nil {
            menu.addItem(label("Checking services…"))
        } else if rows.isEmpty {
            menu.addItem(label("No services configured"))
        }
        for row in rows { menu.addItem(serviceItem(row)) }

        menu.addItem(.separator())
        menu.addItem(label("Mounted Volumes"))
        let volumes = current?.volumes ?? []
        if volumes.isEmpty { menu.addItem(label("No additional volumes")) }
        for volume in volumes { menu.addItem(volumeItem(volume)) }

        menu.addItem(.separator())
        menu.addItem(ActionItem("Open Service Definitions", key: ",") {
            NSWorkspace.shared.open(self.services.root)
        })
        menu.addItem(ActionItem("Refresh", key: "r") { self.refresh() })
        menu.addItem(ActionItem("Quit Daemons", key: "q") { NSApp.terminate(nil) })
    }

    private func serviceItem(_ row: ServiceRow) -> NSMenuItem {
        let item = label("\(row.name) — \(row.status)")
        let symbol: String
        if row.problem != nil || row.status.hasPrefix("Failed") {
            symbol = "exclamationmark.circle"
        } else {
            symbol = row.pid != nil ? "circle.fill" : "circle"
        }
        item.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        let submenu = NSMenu()
        if let pid = row.pid { submenu.addItem(label("PID \(pid)")) }
        if let problem = row.problem { submenu.addItem(label(problem)) }
        if row.canStart {
            submenu.addItem(ActionItem("Start") { self.perform { try self.services.start(id: row.id) } })
        }
        if row.canRestart {
            submenu.addItem(ActionItem("Restart") { self.perform { try self.services.restart(id: row.id) } })
        }
        if row.canStop {
            submenu.addItem(ActionItem("Stop") { self.perform { try self.services.stop(id: row.id) } })
            if row.isExternal {
                submenu.addItem(label("Stop unloads until the next login or Start"))
            }
        }
        if let startAtLogin = row.startAtLogin {
            let toggle = ActionItem("Start at Login") {
                self.perform { try self.services.toggleLogin(id: row.id) }
            }
            toggle.state = startAtLogin ? .on : .off
            submenu.addItem(toggle)
        } else if let loginLabel = row.loginStatusLabel {
            submenu.addItem(label(loginLabel))
        }
        if let url = row.definitionURL {
            submenu.addItem(ActionItem("Reveal Definition in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([url])
            })
        }
        if let plistURL = row.plistURL {
            submenu.addItem(ActionItem("Reveal LaunchAgent Plist") {
                NSWorkspace.shared.activateFileViewerSelecting([plistURL])
            })
        }
        submenu.addItem(ActionItem("Show Logs in Finder") {
            let urls = row.logURLs.filter { FileManager.default.fileExists(atPath: $0.path) }
            if urls.isEmpty {
                if row.isExternal && row.logURLs.isEmpty {
                    self.alert("No log paths are configured in the LaunchAgent plist for \(row.name).")
                } else {
                    self.alert("There are no logs for \(row.name) yet.")
                }
            } else {
                NSWorkspace.shared.activateFileViewerSelecting(urls)
            }
        })
        item.submenu = submenu
        return item
    }

    private func volumeItem(_ volume: MountedVolume) -> NSMenuItem {
        let item = label(volume.name)
        item.image = NSImage(systemSymbolName: "externaldrive", accessibilityDescription: nil)
        item.toolTip = volume.url.path
        let submenu = NSMenu()
        submenu.addItem(ActionItem("Open in Finder") { NSWorkspace.shared.open(volume.url) })
        submenu.addItem(ActionItem(volume.ejectable ? "Eject" : "Unmount") {
            let options: FileManager.UnmountOptions = volume.ejectable ? .allPartitionsAndEjectDisk : []
            FileManager.default.unmountVolume(at: volume.url, options: options) { error in
                DispatchQueue.main.async {
                    if let error { self.alert(error.localizedDescription) }
                    self.refresh()
                }
            }
        })
        item.submenu = submenu
        return item
    }
}

if CommandLine.arguments.dropFirst().first == "--quit-menu", CommandLine.arguments.count == 3 {
    let identifier = "dev.lowercaselabs.daemons"
    let path = CommandLine.arguments[2]
    let apps = NSRunningApplication.runningApplications(withBundleIdentifier: identifier).filter {
        $0.processIdentifier != getpid() && $0.bundleURL?.path == path
    }
    for app in apps { _ = app.terminate() }
    for _ in 0..<30 {
        if apps.allSatisfy(\.isTerminated) { exit(EXIT_SUCCESS) }
        RunLoop.current.run(until: Date().addingTimeInterval(0.1))
    }
    fputs("Quit Daemons from the menu bar and rerun the installer.\n", stderr)
    exit(EXIT_FAILURE)
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
private let controller = MenuController()
app.delegate = controller
app.run()
