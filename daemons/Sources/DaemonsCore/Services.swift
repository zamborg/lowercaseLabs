import Foundation

public struct DaemonsError: LocalizedError, Equatable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

public struct ServiceDefinition: Decodable, Equatable {
    public var name: String?
    public var command: [String]?
    public var launchdLabel: String?
    public var readOnly: Bool?
    public var workingDirectory: String?
    public var environment: [String: String]?
    public var startAtLogin: Bool?
    public var restartOnFailure: Bool?

    public init(
        name: String? = nil,
        command: [String]? = nil,
        launchdLabel: String? = nil,
        readOnly: Bool? = nil,
        workingDirectory: String? = nil,
        environment: [String: String]? = nil,
        startAtLogin: Bool? = nil,
        restartOnFailure: Bool? = nil
    ) {
        self.name = name
        self.command = command
        self.launchdLabel = launchdLabel
        self.readOnly = readOnly
        self.workingDirectory = workingDirectory
        self.environment = environment
        self.startAtLogin = startAtLogin
        self.restartOnFailure = restartOnFailure
    }

    public var isExternal: Bool { launchdLabel != nil }
}

public struct ExternalPlistInfo: Equatable {
    public let plistURL: URL
    public let runAtLoad: Bool
    public let logURLs: [URL]

    public init(plistURL: URL, runAtLoad: Bool, logURLs: [URL]) {
        self.plistURL = plistURL
        self.runAtLoad = runAtLoad
        self.logURLs = logURLs
    }
}

public struct ServiceRow: Equatable {
    public let id: String
    public let name: String
    public let definitionURL: URL?
    public let externalLabel: String?
    public let plistURL: URL?
    public let readOnly: Bool
    public let startAtLogin: Bool?
    public let externalRunAtLoad: Bool?
    public let logURLs: [URL]
    public let pid: Int?
    public let loaded: Bool
    public let status: String
    public let problem: String?

    public var isExternal: Bool { externalLabel != nil }

    public var canStart: Bool {
        if readOnly { return false }
        if isExternal { return plistURL != nil && pid == nil }
        return startAtLogin != nil && pid == nil
    }

    public var canRestart: Bool {
        if readOnly { return false }
        if isExternal { return plistURL != nil && pid != nil }
        return startAtLogin != nil && pid != nil
    }

    public var canStop: Bool {
        if readOnly { return false }
        return loaded
    }

    public var loginStatusLabel: String? {
        guard isExternal, let runAtLoad = externalRunAtLoad else { return nil }
        return runAtLoad ? "Starts at login (set in plist)" : "Doesn't start at login"
    }
}

public struct MountedVolume: Equatable {
    public let url: URL
    public let name: String
    public let ejectable: Bool

    public init(url: URL, name: String, ejectable: Bool) {
        self.url = url
        self.name = name
        self.ejectable = ejectable
    }
}

public struct Snapshot: Equatable {
    public var services: [ServiceRow] = []
    public var volumes: [MountedVolume] = []
    public var problems: [String] = []

    public init(
        services: [ServiceRow] = [],
        volumes: [MountedVolume] = [],
        problems: [String] = []
    ) {
        self.services = services
        self.volumes = volumes
        self.problems = problems
    }
}

public struct LaunchdJob: Equatable {
    public let pid: Int?
    public let exitStatus: Int

    public init(pid: Int?, exitStatus: Int) {
        self.pid = pid
        self.exitStatus = exitStatus
    }
}

public struct ParsedLaunchctlList: Equatable {
    public let own: [String: LaunchdJob]
    public let external: [String: LaunchdJob]

    public init(own: [String: LaunchdJob], external: [String: LaunchdJob]) {
        self.own = own
        self.external = external
    }
}

public typealias LaunchctlRunner = ([String]) throws -> String

public final class Services {
    public static let ownLabelNamespace = "dev.lowercaselabs.daemons."

    public let root: URL
    public let logs: URL
    public let launchAgents: URL
    private let home: URL
    private let jobs: URL
    private let labelPrefix: String
    private let domain: String
    private let launchctlRunner: LaunchctlRunner
    private var loginErrors: [String: String] = [:]

    public init(
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        root: URL? = nil,
        launchAgents: URL? = nil,
        labelPrefix: String = "dev.lowercaselabs.daemons.service.",
        uid: uid_t = getuid(),
        launchctl: LaunchctlRunner? = nil
    ) {
        self.home = home
        self.root = root ?? home.appendingPathComponent(".daemons", isDirectory: true)
        self.launchAgents = launchAgents ?? home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("LaunchAgents", isDirectory: true)
        self.labelPrefix = labelPrefix
        self.domain = "gui/\(uid)"
        self.launchctlRunner = launchctl ?? Services.defaultLaunchctl
        logs = self.root.appendingPathComponent("logs", isDirectory: true)
        jobs = self.root.appendingPathComponent(".jobs", isDirectory: true)
    }

    public static func defaultLaunchctl(_ arguments: [String]) throws -> String {
        let process = Process()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        process.arguments = arguments
        process.standardOutput = output
        process.standardError = output
        try process.run()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let message = String(decoding: data, as: UTF8.self)
        guard process.terminationStatus == 0 else {
            let detail = message.split(whereSeparator: \.isNewline).first.map(String.init)
            throw DaemonsError(detail ?? "launchctl exited with status \(process.terminationStatus).")
        }
        return message
    }

    public func prepare() throws {
        for directory in [root, logs, jobs] {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let values = try directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
            guard values.isDirectory == true, values.isSymbolicLink != true else {
                throw DaemonsError("Expected a local folder at \(directory.path).")
            }
        }
    }

    public func validID(_ id: String) -> Bool {
        id.range(of: #"\A[a-z0-9][a-z0-9_-]{0,62}\z"#, options: .regularExpression) != nil
    }

    public func validLaunchdLabel(_ label: String) -> Bool {
        label.range(of: #"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\z"#, options: .regularExpression) != nil
    }

    private func definitionURL(id: String) throws -> URL {
        guard validID(id) else { throw DaemonsError("Invalid service ID.") }
        return root.appendingPathComponent(id + ".json")
    }

    private func definitions() throws -> [URL] {
        try prepare()
        return try FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ).filter { $0.pathExtension == "json" }
    }

    public func validateDefinition(_ definition: ServiceDefinition) throws -> ServiceDefinition {
        if definition.command != nil && definition.launchdLabel != nil {
            throw DaemonsError("Specify either command or launchdLabel, not both.")
        }
        if let label = definition.launchdLabel {
            guard validLaunchdLabel(label) else {
                throw DaemonsError("launchdLabel must be a reverse-DNS label (letters, digits, '.', '_', or '-').")
            }
            if label == "dev.lowercaselabs.daemons" ||
                label.hasPrefix(Services.ownLabelNamespace) ||
                label.hasPrefix(labelPrefix) {
                throw DaemonsError("launchdLabel cannot start with Daemons’ own prefix (\(Services.ownLabelNamespace)).")
            }
            var forbidden: [String] = []
            if definition.workingDirectory != nil { forbidden.append("workingDirectory") }
            if definition.environment != nil { forbidden.append("environment") }
            if definition.startAtLogin != nil { forbidden.append("startAtLogin") }
            if definition.restartOnFailure != nil { forbidden.append("restartOnFailure") }
            if !forbidden.isEmpty {
                let fields = forbidden.joined(separator: ", ")
                throw DaemonsError("\(fields) cannot be set when using launchdLabel (those belong to the LaunchAgent plist).")
            }
            return definition
        }
        guard let command = definition.command else {
            throw DaemonsError("Missing JSON field: specify either command or launchdLabel.")
        }
        guard let executable = command.first,
              expandedPath(executable).hasPrefix("/"),
              !command.contains(where: { $0.contains("\0") }) else {
            throw DaemonsError("command must begin with an absolute executable path or a ~/ path.")
        }
        if let directory = definition.workingDirectory,
           !expandedPath(directory).hasPrefix("/") || directory.contains("\0") {
            throw DaemonsError("workingDirectory must be an absolute path or a ~/ path.")
        }
        return definition
    }

    public func load(_ url: URL) throws -> ServiceDefinition {
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true else {
            throw DaemonsError("Use a regular JSON file for this service.")
        }
        guard validID(url.deletingPathExtension().lastPathComponent) else {
            throw DaemonsError("Use lowercase letters, numbers, hyphens, or underscores in the file name. Start with a letter or number.")
        }
        let definition: ServiceDefinition
        do {
            definition = try JSONDecoder().decode(ServiceDefinition.self, from: Data(contentsOf: url))
        } catch DecodingError.keyNotFound(let key, _) {
            throw DaemonsError("Missing JSON field: \(key.stringValue).")
        } catch DecodingError.typeMismatch(_, let context) {
            throw DaemonsError("Check the value of \(context.codingPath.first?.stringValue ?? "the service definition").")
        } catch is DecodingError {
            throw DaemonsError("Check the JSON syntax in the service definition.")
        }
        return try validateDefinition(definition)
    }

    public func externalPlistURL(label: String) -> URL {
        launchAgents.appendingPathComponent(label + ".plist")
    }

    public func readExternalPlist(label: String) throws -> ExternalPlistInfo {
        let plistURL = externalPlistURL(label: label)
        var isDir: ObjCBool = false
        let exists = FileManager.default.fileExists(atPath: plistURL.path, isDirectory: &isDir)
        let values = try? plistURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        if values?.isSymbolicLink == true {
            throw DaemonsError("LaunchAgent plist at ~/Library/LaunchAgents/\(label).plist must be a regular file, not a symlink.")
        }
        guard exists, !isDir.boolValue, values?.isRegularFile == true else {
            throw DaemonsError("LaunchAgent plist not found at ~/Library/LaunchAgents/\(label).plist.")
        }
        let data: Data
        do {
            data = try Data(contentsOf: plistURL)
        } catch {
            throw DaemonsError("Couldn’t read LaunchAgent plist for \(label).")
        }
        guard let plist = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any] else {
            throw DaemonsError("LaunchAgent plist for \(label) is not a valid property list.")
        }
        let runAtLoad = (plist["RunAtLoad"] as? Bool) ?? false
        var logURLs: [URL] = []
        for key in ["StandardOutPath", "StandardErrorPath"] {
            if let raw = plist[key] as? String, !raw.isEmpty {
                let url = URL(fileURLWithPath: expandedPath(raw))
                if !logURLs.contains(url) {
                    logURLs.append(url)
                }
            }
        }
        return ExternalPlistInfo(plistURL: plistURL, runAtLoad: runAtLoad, logURLs: logURLs)
    }

    private func expandedPath(_ path: String) -> String {
        if path == "~" { return home.path }
        if path.hasPrefix("~/") { return home.path + String(path.dropFirst()) }
        return path
    }

    private func launchctl(_ arguments: [String]) throws -> String {
        try launchctlRunner(arguments)
    }

    public func parseLaunchctlList(_ output: String, externalLabels: Set<String> = []) -> ParsedLaunchctlList {
        var own: [String: LaunchdJob] = [:]
        var external: [String: LaunchdJob] = [:]
        for line in output.split(whereSeparator: \.isNewline) {
            let fields = line.split(maxSplits: 2, omittingEmptySubsequences: true, whereSeparator: \.isWhitespace)
            guard fields.count == 3, let exit = Int(fields[1]) else { continue }
            let label = String(fields[2])
            let job = LaunchdJob(pid: Int(fields[0]), exitStatus: exit)
            if label.hasPrefix(labelPrefix) {
                let id = String(label.dropFirst(labelPrefix.count))
                if validID(id) {
                    own[id] = job
                }
            } else if externalLabels.contains(label) {
                external[label] = job
            }
        }
        return ParsedLaunchctlList(own: own, external: external)
    }

    private func loadedJobs(externalLabels: Set<String> = []) throws -> ParsedLaunchctlList {
        let output = try launchctl(["list"])
        return parseLaunchctlList(output, externalLabels: externalLabels)
    }

    private func mountedVolumes() -> [MountedVolume] {
        let keys: Set<URLResourceKey> = [.volumeNameKey, .volumeIsEjectableKey]
        let urls = FileManager.default.mountedVolumeURLs(
            includingResourceValuesForKeys: Array(keys), options: .skipHiddenVolumes
        ) ?? []
        return urls.filter { $0.path != "/" }.map { url in
            let values = try? url.resourceValues(forKeys: keys)
            return MountedVolume(url: url, name: values?.volumeName ?? url.lastPathComponent,
                                 ejectable: values?.volumeIsEjectable == true)
        }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    public func snapshot() -> Snapshot {
        var snapshot = Snapshot()
        let urls: [URL]
        do { urls = try definitions() } catch {
            urls = []
            snapshot.problems.append(error.localizedDescription)
        }

        // Load definitions first so we know which exact external labels to match in `launchctl list`.
        var decoded: [(id: String, url: URL, definition: ServiceDefinition?, error: String?)] = []
        var externalLabels: Set<String> = []
        for url in urls {
            let id = url.deletingPathExtension().lastPathComponent
            do {
                let def = try load(url)
                if let label = def.launchdLabel {
                    externalLabels.insert(label)
                }
                decoded.append((id: id, url: url, definition: def, error: nil))
            } catch {
                decoded.append((id: id, url: url, definition: nil, error: error.localizedDescription))
            }
        }

        let loaded: ParsedLaunchctlList?
        do { loaded = try loadedJobs(externalLabels: externalLabels) } catch {
            loaded = nil
            snapshot.problems.append("Couldn’t read service status. \(error.localizedDescription)")
        }

        var remainingOwn = loaded?.own ?? [:]
        for item in decoded {
            if let def = item.definition, let label = def.launchdLabel {
                let job = loaded?.external[label]
                let plistInfo: ExternalPlistInfo?
                let plistProblem: String?
                do {
                    plistInfo = try readExternalPlist(label: label)
                    plistProblem = nil
                } catch {
                    plistInfo = nil
                    plistProblem = error.localizedDescription
                }
                snapshot.services.append(
                    externalRow(
                        id: item.id,
                        url: item.url,
                        definition: def,
                        label: label,
                        plistInfo: plistInfo,
                        job: job,
                        statusAvailable: loaded != nil,
                        problem: plistProblem
                    )
                )
            } else {
                let job = remainingOwn.removeValue(forKey: item.id)
                snapshot.services.append(
                    managedRow(
                        id: item.id,
                        url: item.url,
                        definition: item.definition,
                        job: job,
                        statusAvailable: loaded != nil,
                        problem: item.error
                    )
                )
            }
        }
        // Only Daemons' own jobs show "The service definition was removed."
        for (id, job) in remainingOwn {
            snapshot.services.append(
                managedRow(
                    id: id,
                    url: nil,
                    definition: nil,
                    job: job,
                    statusAvailable: true,
                    problem: "The service definition was removed."
                )
            )
        }
        snapshot.services.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        snapshot.volumes = mountedVolumes()
        return snapshot
    }

    private func managedRow(
        id: String,
        url: URL?,
        definition: ServiceDefinition?,
        job: LaunchdJob?,
        statusAvailable: Bool,
        problem: String? = nil
    ) -> ServiceRow {
        let problem = problem ?? loginErrors[id]
        let status: String
        if job?.pid != nil { status = "Running" }
        else if let exit = job?.exitStatus, exit != 0 { status = "Failed (\(exit))" }
        else if problem != nil { status = "Needs attention" }
        else if !statusAvailable { status = "Unknown" }
        else { status = "Stopped" }
        return ServiceRow(
            id: id,
            name: definition?.name.flatMap { $0.isEmpty ? nil : $0 } ?? id,
            definitionURL: url,
            externalLabel: nil,
            plistURL: nil,
            readOnly: false,
            startAtLogin: definition.map { $0.startAtLogin ?? false },
            externalRunAtLoad: nil,
            logURLs: [logURL(id: id, stream: "out"), logURL(id: id, stream: "err")],
            pid: job?.pid,
            loaded: job != nil,
            status: status,
            problem: problem
        )
    }

    private func externalRow(
        id: String,
        url: URL,
        definition: ServiceDefinition,
        label: String,
        plistInfo: ExternalPlistInfo?,
        job: LaunchdJob?,
        statusAvailable: Bool,
        problem: String?
    ) -> ServiceRow {
        let status: String
        if job?.pid != nil { status = "Running" }
        else if let exit = job?.exitStatus, exit != 0 { status = "Failed (\(exit))" }
        else if problem != nil { status = "Needs attention" }
        else if !statusAvailable { status = "Unknown" }
        else if job == nil { status = "Not loaded" }
        else { status = "Stopped" }
        return ServiceRow(
            id: id,
            name: definition.name.flatMap { $0.isEmpty ? nil : $0 } ?? id,
            definitionURL: url,
            externalLabel: label,
            plistURL: plistInfo?.plistURL,
            readOnly: definition.readOnly == true,
            startAtLogin: nil,
            externalRunAtLoad: plistInfo?.runAtLoad,
            logURLs: plistInfo?.logURLs ?? [],
            pid: job?.pid,
            loaded: job != nil,
            status: status,
            problem: problem
        )
    }

    public func logURL(id: String, stream: String) -> URL {
        logs.appendingPathComponent("\(id).\(stream).log")
    }

    private func prepareJob(id: String, definition: ServiceDefinition) throws -> URL {
        try prepare()
        guard let command = definition.command, let first = command.first else {
            throw DaemonsError("Missing command in service definition.")
        }
        let label = labelPrefix + id
        let plist = jobs.appendingPathComponent(label + ".plist")
        let executable = expandedPath(first)
        guard FileManager.default.isExecutableFile(atPath: executable) else {
            throw DaemonsError("The executable in command is missing or cannot be run.")
        }
        let workingDirectory = expandedPath(definition.workingDirectory ?? home.path)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: workingDirectory, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw DaemonsError("The working directory doesn’t exist.")
        }
        var environment = definition.environment ?? [:]
        environment["PATH"] = environment["PATH"] ??
            "\(home.path)/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        var properties: [String: Any] = [
            "Label": label,
            "ProgramArguments": [executable] + Array(command.dropFirst()),
            "WorkingDirectory": workingDirectory,
            "EnvironmentVariables": environment,
            "RunAtLoad": true,
            "LimitLoadToSessionType": "Aqua",
            "StandardOutPath": logURL(id: id, stream: "out").path,
            "StandardErrorPath": logURL(id: id, stream: "err").path
        ]
        if definition.restartOnFailure == true {
            properties["KeepAlive"] = ["SuccessfulExit": false]
        }
        let data = try PropertyListSerialization.data(fromPropertyList: properties, format: .xml, options: 0)
        try data.write(to: plist, options: .atomic)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: plist.path)
        return plist
    }

    private func bootstrap(id: String, plist: URL) throws {
        _ = try launchctl(["bootstrap", domain, plist.path])
        loginErrors[id] = nil
    }

    public func start(id: String) throws {
        let definition = try load(definitionURL(id: id))
        if let label = definition.launchdLabel {
            guard definition.readOnly != true else {
                throw DaemonsError("This LaunchAgent is configured as read-only.")
            }
            let plistInfo = try readExternalPlist(label: label)
            let job = try loadedJobs(externalLabels: [label]).external[label]
            if job?.pid != nil { return }
            if job == nil {
                _ = try launchctl(["bootstrap", domain, plistInfo.plistURL.path])
            } else {
                _ = try launchctl(["kickstart", "\(domain)/\(label)"])
            }
            return
        }
        let job = try loadedJobs().own[id]
        if job?.pid != nil { return }
        let plist = try prepareJob(id: id, definition: definition)
        if job != nil { try stop(id: id) }
        try bootstrap(id: id, plist: plist)
    }

    public func stop(id: String) throws {
        guard validID(id) else { throw DaemonsError("Invalid service ID.") }
        let url = try definitionURL(id: id)
        if FileManager.default.fileExists(atPath: url.path),
           let definition = try? load(url),
           let label = definition.launchdLabel {
            guard definition.readOnly != true else {
                throw DaemonsError("This LaunchAgent is configured as read-only.")
            }
            if try loadedJobs(externalLabels: [label]).external[label] != nil {
                _ = try launchctl(["bootout", "\(domain)/\(label)"])
            }
            return
        }
        if try loadedJobs().own[id] != nil {
            _ = try launchctl(["bootout", domain + "/" + labelPrefix + id])
        }
        loginErrors[id] = nil
    }

    public func restart(id: String) throws {
        let definition = try load(definitionURL(id: id))
        if let label = definition.launchdLabel {
            guard definition.readOnly != true else {
                throw DaemonsError("This LaunchAgent is configured as read-only.")
            }
            let plistInfo = try readExternalPlist(label: label)
            let job = try loadedJobs(externalLabels: [label]).external[label]
            if job == nil {
                _ = try launchctl(["bootstrap", domain, plistInfo.plistURL.path])
            } else {
                _ = try launchctl(["kickstart", "-k", "\(domain)/\(label)"])
            }
            return
        }
        let plist = try prepareJob(id: id, definition: definition)
        try stop(id: id)
        try bootstrap(id: id, plist: plist)
    }

    public func startLoginServices() throws {
        let loaded = try loadedJobs().own
        for url in try definitions() {
            let id = url.deletingPathExtension().lastPathComponent
            guard let definition = try? load(url),
                  !definition.isExternal,
                  definition.startAtLogin == true, loaded[id] == nil else { continue }
            do {
                try bootstrap(id: id, plist: prepareJob(id: id, definition: definition))
            } catch {
                loginErrors[id] = error.localizedDescription
            }
        }
    }

    public func toggleLogin(id: String) throws {
        let url = try definitionURL(id: id)
        let definition = try load(url)
        guard !definition.isExternal else {
            throw DaemonsError("Start at Login for an external LaunchAgent is controlled by its plist.")
        }
        guard var json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw DaemonsError("The service definition must be a JSON object.")
        }
        json["startAtLogin"] = !(definition.startAtLogin ?? false)
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        var data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        data.append(0x0A)
        try data.write(to: url, options: .atomic)
        if let permissions = attributes[.posixPermissions] {
            try FileManager.default.setAttributes([.posixPermissions: permissions], ofItemAtPath: url.path)
        }
    }
}
