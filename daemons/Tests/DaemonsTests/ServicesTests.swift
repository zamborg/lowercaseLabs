import Foundation
import XCTest
@testable import DaemonsCore

final class ServicesTests: XCTestCase {
    private var tempDir: URL!
    private var homeDir: URL!
    private var rootDir: URL!
    private var agentsDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("daemons-tests-\(UUID().uuidString)", isDirectory: true)
        homeDir = tempDir.appendingPathComponent("home", isDirectory: true)
        rootDir = homeDir.appendingPathComponent(".daemons", isDirectory: true)
        agentsDir = homeDir
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("LaunchAgents", isDirectory: true)
        try FileManager.default.createDirectory(at: rootDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: agentsDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    @discardableResult
    private func writeDefinition(id: String, json: [String: Any]) throws -> URL {
        let url = rootDir.appendingPathComponent("\(id).json")
        let data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted])
        try data.write(to: url)
        return url
    }

    @discardableResult
    private func writeExternalPlist(label: String, properties: [String: Any]) throws -> URL {
        let url = agentsDir.appendingPathComponent("\(label).plist")
        let data = try PropertyListSerialization.data(fromPropertyList: properties, format: .xml, options: 0)
        try data.write(to: url)
        return url
    }

    private func makeServices(
        uid: uid_t = 501,
        launchctl: @escaping LaunchctlRunner = { _ in "" }
    ) -> Services {
        Services(
            home: homeDir,
            root: rootDir,
            launchAgents: agentsDir,
            uid: uid,
            launchctl: launchctl
        )
    }

    // MARK: - Decoding & validation

    func testValidationRejectsBothCommandAndLabel() throws {
        let svc = makeServices()
        let url = try writeDefinition(id: "both", json: [
            "name": "Both",
            "command": ["/bin/sleep", "1"],
            "launchdLabel": "com.example.agent",
        ])
        XCTAssertThrowsError(try svc.load(url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("not both"))
        }
    }

    func testValidationRejectsNeitherCommandNorLabel() throws {
        let svc = makeServices()
        let url = try writeDefinition(id: "neither", json: ["name": "Neither"])
        XCTAssertThrowsError(try svc.load(url)) { error in
            XCTAssertTrue(error.localizedDescription.contains("command or launchdLabel"))
        }
    }

    func testValidationRejectsBadLabelsAndOwnPrefix() throws {
        let svc = makeServices()
        for bad in ["", "com.example/bad", "../evil", ".leading-dot", "has space", String(repeating: "a", count: 129)] {
            let url = try writeDefinition(id: "bad-label", json: ["launchdLabel": bad])
            XCTAssertThrowsError(try svc.load(url), "Expected failure for label '\(bad)'")
        }
        for own in ["dev.lowercaselabs.daemons", "dev.lowercaselabs.daemons.service.foo", "dev.lowercaselabs.daemons.menu"] {
            let url = try writeDefinition(id: "own-prefix", json: ["launchdLabel": own])
            XCTAssertThrowsError(try svc.load(url)) { error in
                XCTAssertTrue(error.localizedDescription.contains("dev.lowercaselabs.daemons."))
            }
        }
    }

    func testValidationRejectsForbiddenFieldsForExternalDefinitions() throws {
        let svc = makeServices()
        let forbiddenCases: [(String, Any)] = [
            ("workingDirectory", "/tmp"),
            ("environment", ["FOO": "1"]),
            ("startAtLogin", true),
            ("restartOnFailure", true),
        ]
        for (key, value) in forbiddenCases {
            let url = try writeDefinition(id: "forbid", json: [
                "name": "External",
                "launchdLabel": "com.example.agent",
                key: value,
            ])
            XCTAssertThrowsError(try svc.load(url), "Expected failure when \(key) is present") { error in
                XCTAssertTrue(error.localizedDescription.contains(key))
            }
        }
    }

    func testValidationAcceptsValidExternalDefinitions() throws {
        let svc = makeServices()
        let url = try writeDefinition(id: "ext", json: [
            "name": "Example Agent",
            "launchdLabel": "com.example.agent",
            "readOnly": true,
        ])
        let def = try svc.load(url)
        XCTAssertEqual(def.name, "Example Agent")
        XCTAssertEqual(def.launchdLabel, "com.example.agent")
        XCTAssertEqual(def.readOnly, true)
        XCTAssertTrue(def.isExternal)
    }

    // MARK: - launchctl list parsing

    func testParseLaunchctlListMixedOwnAndExternalLabels() {
        let svc = makeServices()
        let output = """
        PID\tStatus\tLabel
        1234\t0\tdev.lowercaselabs.daemons.service.web
        -\t78\tdev.lowercaselabs.daemons.service.broken
        5678\t0\tcom.example.agent
        -\t0\tcom.example.idle
        -\t1\tcom.example.failed
        9999\t0\tcom.apple.unrelated
        """
        let parsed = svc.parseLaunchctlList(
            output,
            externalLabels: ["com.example.agent", "com.example.idle", "com.example.failed"]
        )
        XCTAssertEqual(parsed.own["web"], LaunchdJob(pid: 1234, exitStatus: 0))
        XCTAssertEqual(parsed.own["broken"], LaunchdJob(pid: nil, exitStatus: 78))
        XCTAssertEqual(parsed.own.count, 2)

        XCTAssertEqual(parsed.external["com.example.agent"], LaunchdJob(pid: 5678, exitStatus: 0))
        XCTAssertEqual(parsed.external["com.example.idle"], LaunchdJob(pid: nil, exitStatus: 0))
        XCTAssertEqual(parsed.external["com.example.failed"], LaunchdJob(pid: nil, exitStatus: 1))
        XCTAssertNil(parsed.external["com.apple.unrelated"])
    }

    // MARK: - Reading external plist (log paths, RunAtLoad, symlink & missing checks)

    func testReadExternalPlistExtractsLogsAndRunAtLoadWithoutModifyingFile() throws {
        let svc = makeServices()
        let plistURL = try writeExternalPlist(label: "com.example.agent", properties: [
            "Label": "com.example.agent",
            "RunAtLoad": true,
            "StandardOutPath": "~/Library/Logs/example.out.log",
            "StandardErrorPath": "/var/tmp/example.err.log",
        ])
        let beforeBytes = try Data(contentsOf: plistURL)

        let info = try svc.readExternalPlist(label: "com.example.agent")
        XCTAssertEqual(info.plistURL, plistURL)
        XCTAssertTrue(info.runAtLoad)
        XCTAssertEqual(info.logURLs, [
            URL(fileURLWithPath: homeDir.path + "/Library/Logs/example.out.log"),
            URL(fileURLWithPath: "/var/tmp/example.err.log"),
        ])
        XCTAssertEqual(try Data(contentsOf: plistURL), beforeBytes)
    }

    func testMissingOrSymlinkExternalPlistShowsNeedsAttention() throws {
        let svc = makeServices(launchctl: { _ in "PID\tStatus\tLabel\n" })
        try writeDefinition(id: "missing", json: ["name": "Missing", "launchdLabel": "com.example.missing"])

        let realPlist = tempDir.appendingPathComponent("real.plist")
        try PropertyListSerialization.data(
            fromPropertyList: ["Label": "com.example.link"], format: .xml, options: 0
        ).write(to: realPlist)
        try FileManager.default.createSymbolicLink(
            at: agentsDir.appendingPathComponent("com.example.link.plist"),
            withDestinationURL: realPlist
        )
        try writeDefinition(id: "symlink", json: ["name": "Symlink", "launchdLabel": "com.example.link"])

        let snap = svc.snapshot()
        let byID = Dictionary(uniqueKeysWithValues: snap.services.map { ($0.id, $0) })

        XCTAssertEqual(byID["missing"]?.status, "Needs attention")
        XCTAssertNotNil(byID["missing"]?.problem)
        XCTAssertNil(byID["missing"]?.plistURL)
        XCTAssertEqual(byID["missing"]?.canStart, false)

        XCTAssertEqual(byID["symlink"]?.status, "Needs attention")
        XCTAssertTrue(byID["symlink"]?.problem?.contains("symlink") == true)
        XCTAssertNil(byID["symlink"]?.plistURL)
        XCTAssertEqual(byID["symlink"]?.canStart, false)
    }

    // MARK: - Snapshot statuses, readOnly, and deleted external definitions

    func testSnapshotStatusesReadOnlyAndRemovedExternalDefinition() throws {
        try writeExternalPlist(label: "com.example.running", properties: [
            "Label": "com.example.running",
            "RunAtLoad": true,
            "StandardOutPath": "/tmp/run.out.log",
        ])
        try writeExternalPlist(label: "com.example.unloaded", properties: [
            "Label": "com.example.unloaded",
            "RunAtLoad": false,
        ])
        try writeExternalPlist(label: "com.example.stopped", properties: [
            "Label": "com.example.stopped",
        ])
        try writeExternalPlist(label: "com.example.failed", properties: [
            "Label": "com.example.failed",
        ])
        try writeExternalPlist(label: "com.example.readonly", properties: [
            "Label": "com.example.readonly",
            "RunAtLoad": true,
            "StandardOutPath": "/tmp/ro.out.log",
        ])

        try writeDefinition(id: "a-run", json: ["name": "A Run", "launchdLabel": "com.example.running"])
        try writeDefinition(id: "b-unloaded", json: ["name": "B Unloaded", "launchdLabel": "com.example.unloaded"])
        try writeDefinition(id: "c-stopped", json: ["name": "C Stopped", "launchdLabel": "com.example.stopped"])
        try writeDefinition(id: "d-failed", json: ["name": "D Failed", "launchdLabel": "com.example.failed"])
        try writeDefinition(id: "e-ro", json: ["name": "E ReadOnly", "launchdLabel": "com.example.readonly", "readOnly": true])

        let listOutput = """
        PID\tStatus\tLabel
        4200\t0\tcom.example.running
        -\t0\tcom.example.stopped
        -\t2\tcom.example.failed
        4201\t0\tcom.example.readonly
        4202\t0\tcom.example.deleted_external
        4203\t0\tdev.lowercaselabs.daemons.service.orphan_own
        """
        let svc = makeServices(launchctl: { _ in listOutput })
        let snap = svc.snapshot()
        let byID = Dictionary(uniqueKeysWithValues: snap.services.map { ($0.id, $0) })

        XCTAssertEqual(byID["a-run"]?.status, "Running")
        XCTAssertEqual(byID["a-run"]?.pid, 4200)
        XCTAssertEqual(byID["a-run"]?.canStart, false)
        XCTAssertEqual(byID["a-run"]?.canRestart, true)
        XCTAssertEqual(byID["a-run"]?.canStop, true)
        XCTAssertEqual(byID["a-run"]?.loginStatusLabel, "Starts at login (set in plist)")
        XCTAssertNil(byID["a-run"]?.startAtLogin)

        XCTAssertEqual(byID["b-unloaded"]?.status, "Not loaded")
        XCTAssertEqual(byID["b-unloaded"]?.loaded, false)
        XCTAssertEqual(byID["b-unloaded"]?.canStart, true)
        XCTAssertEqual(byID["b-unloaded"]?.canRestart, false)
        XCTAssertEqual(byID["b-unloaded"]?.canStop, false)
        XCTAssertEqual(byID["b-unloaded"]?.loginStatusLabel, "Doesn't start at login")

        XCTAssertEqual(byID["c-stopped"]?.status, "Stopped")
        XCTAssertEqual(byID["c-stopped"]?.loaded, true)
        XCTAssertEqual(byID["c-stopped"]?.canStart, true)
        XCTAssertEqual(byID["c-stopped"]?.canStop, true)

        XCTAssertEqual(byID["d-failed"]?.status, "Failed (2)")
        XCTAssertEqual(byID["d-failed"]?.canStart, true)
        XCTAssertEqual(byID["d-failed"]?.canStop, true)

        // readOnly hides Start, Restart, Stop while keeping status and logs
        XCTAssertEqual(byID["e-ro"]?.status, "Running")
        XCTAssertEqual(byID["e-ro"]?.readOnly, true)
        XCTAssertEqual(byID["e-ro"]?.canStart, false)
        XCTAssertEqual(byID["e-ro"]?.canRestart, false)
        XCTAssertEqual(byID["e-ro"]?.canStop, false)
        XCTAssertEqual(byID["e-ro"]?.logURLs, [URL(fileURLWithPath: "/tmp/ro.out.log")])

        // Own removed job still appears with "The service definition was removed."
        XCTAssertEqual(byID["orphan_own"]?.problem, "The service definition was removed.")
        // External job whose definition is absent does NOT appear at all
        XCTAssertFalse(snap.services.contains { $0.externalLabel == "com.example.deleted_external" })
    }

    // MARK: - Action argv for every state & readOnly enforcement

    func testExternalActionsUseExactLaunchctlArgv() throws {
        let plistURL = try writeExternalPlist(label: "com.example.agent", properties: [
            "Label": "com.example.agent",
            "RunAtLoad": true,
        ])
        try writeDefinition(id: "agent", json: ["name": "Agent", "launchdLabel": "com.example.agent"])

        var calls: [[String]] = []
        var listOutput = "PID\tStatus\tLabel\n"

        let svc = makeServices(uid: 501, launchctl: { args in
            calls.append(args)
            if args == ["list"] { return listOutput }
            return ""
        })

        // 1. Not loaded -> Start => bootstrap gui/501 <plist>
        try svc.start(id: "agent")
        XCTAssertEqual(calls.last, ["bootstrap", "gui/501", plistURL.path])

        // 2. Loaded, not running -> Start => kickstart gui/501/<label>
        listOutput = "PID\tStatus\tLabel\n-\t0\tcom.example.agent\n"
        try svc.start(id: "agent")
        XCTAssertEqual(calls.last, ["kickstart", "gui/501/com.example.agent"])

        // 3. Running -> Restart => kickstart -k gui/501/<label>
        listOutput = "PID\tStatus\tLabel\n888\t0\tcom.example.agent\n"
        try svc.restart(id: "agent")
        XCTAssertEqual(calls.last, ["kickstart", "-k", "gui/501/com.example.agent"])

        // 4. Loaded -> Stop => bootout gui/501/<label>
        try svc.stop(id: "agent")
        XCTAssertEqual(calls.last, ["bootout", "gui/501/com.example.agent"])

        // 5. toggleLogin is refused for external jobs
        XCTAssertThrowsError(try svc.toggleLogin(id: "agent"))
    }

    func testReadOnlyBlocksAllMutatingActions() throws {
        try writeExternalPlist(label: "com.example.ro", properties: ["Label": "com.example.ro"])
        try writeDefinition(id: "ro", json: ["launchdLabel": "com.example.ro", "readOnly": true])

        var calls: [[String]] = []
        let svc = makeServices(launchctl: { args in
            calls.append(args)
            return ""
        })

        XCTAssertThrowsError(try svc.start(id: "ro"))
        XCTAssertThrowsError(try svc.restart(id: "ro"))
        XCTAssertThrowsError(try svc.stop(id: "ro"))
        XCTAssertTrue(calls.isEmpty)
    }

    func testStartLoginServicesIgnoresExternalJobs() throws {
        try writeExternalPlist(label: "com.example.agent", properties: [
            "Label": "com.example.agent",
            "RunAtLoad": true,
        ])
        try writeDefinition(id: "agent", json: ["launchdLabel": "com.example.agent"])

        var calls: [[String]] = []
        let svc = makeServices(launchctl: { args in
            calls.append(args)
            return "PID\tStatus\tLabel\n"
        })
        try svc.startLoginServices()
        // Only `launchctl list` was called; never `bootstrap` for the external job
        XCTAssertEqual(calls, [["list"]])
    }
}
