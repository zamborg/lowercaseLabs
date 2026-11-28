import AppKit
import Foundation

struct DaemonsError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct ServiceDefinition: Decodable {
    var name: String?
    var command: [String]
    var workingDirectory: String?
    var environment: [String: String]?
    var startAtLogin: Bool?
    var restartOnFailure: Bool?
}

struct ServiceRow: Equatable {
    let id: String
    let name: String
    let definitionURL: URL?
    let startAtLogin: Bool?
    let pid: Int?
    let loaded: Bool
    let status: String
    let problem: String?
}

struct MountedVolume: Equatable {
    let url: URL
    let name: String
    let ejectable: Bool
}

struct Snapshot: Equatable {
    var services: [ServiceRow] = []
    var volumes: [MountedVolume] = []
    var problems: [String] = []
}

final class Services {
    let root: URL
    let logs: URL
    private let home: URL
    private let jobs: URL
    private let labelPrefix: String
    private let domain = "gui/\(getuid())"
    private var loginErrors: [String: String] = [:]

    init(home: URL = FileManager.default.homeDirectoryForCurrentUser,
         root: URL? = nil, labelPrefix: String = "dev.lowercaselabs.daemons.service.") {
        self.home = home
        self.root = root ?? home.appendingPathComponent(".daemons", isDirectory: true)
        self.labelPrefix = labelPrefix
        logs = self.root.appendingPathComponent("logs", isDirectory: true)
        jobs = self.root.appendingPathComponent(".jobs", isDirectory: true)
    }

    func prepare() throws {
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

    private func validID(_ id: String) -> Bool {
        id.range(of: #"\A[a-z0-9][a-z0-9_-]{0,62}\z"#, options: .regularExpression) != nil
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

    private func load(_ url: URL) throws -> ServiceDefinition {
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
        guard let executable = definition.command.first,
              expandedPath(executable).hasPrefix("/"),
              !definition.command.contains(where: { $0.contains("\0") }) else {
            throw DaemonsError("command must begin with an absolute executable path or a ~/ path.")
        }
        if let directory = definition.workingDirectory,
           !expandedPath(directory).hasPrefix("/") || directory.contains("\0") {
            throw DaemonsError("workingDirectory must be an absolute path or a ~/ path.")
        }
        return definition
    }

    private func expandedPath(_ path: String) -> String {
        if path == "~" { return home.path }
        if path.hasPrefix("~/") { return home.path + String(path.dropFirst()) }
        return path
    }

    private func launchctl(_ arguments: [String]) throws -> String {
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

    private struct Job {
        let pid: Int?
        let exitStatus: Int
    }

    private func loadedJobs() throws -> [String: Job] {
        let output = try launchctl(["list"])
        var result: [String: Job] = [:]
        for line in output.split(whereSeparator: \.isNewline) {
            let fields = line.split(whereSeparator: \.isWhitespace)
            guard fields.count == 3, fields[2].hasPrefix(labelPrefix), let exit = Int(fields[1]) else { continue }
            let id = String(fields[2].dropFirst(labelPrefix.count))
            guard validID(id) else { continue }
            result[id] = Job(pid: Int(fields[0]), exitStatus: exit)
        }
        return result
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

    func snapshot() -> Snapshot {
        var snapshot = Snapshot()
        let urls: [URL]
        let loaded: [String: Job]?
        do { urls = try definitions() } catch {
            urls = []
            snapshot.problems.append(error.localizedDescription)
        }
        do { loaded = try loadedJobs() } catch {
            loaded = nil
            snapshot.problems.append("Couldn’t read service status. \(error.localizedDescription)")
        }

        var remaining = loaded ?? [:]
        for url in urls {
            let id = url.deletingPathExtension().lastPathComponent
            let job = remaining.removeValue(forKey: id)
            do {
                let definition = try load(url)
                snapshot.services.append(row(id: id, url: url, definition: definition,
                                             job: job, statusAvailable: loaded != nil))
            } catch {
                snapshot.services.append(row(id: id, url: url, definition: nil,
                                             job: job, statusAvailable: loaded != nil,
                                             problem: error.localizedDescription))
            }
        }
        for (id, job) in remaining {
            snapshot.services.append(row(id: id, url: nil, definition: nil, job: job,
                                         statusAvailable: true, problem: "The service definition was removed."))
        }
        snapshot.services.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        snapshot.volumes = mountedVolumes()
        return snapshot
    }

    private func row(id: String, url: URL?, definition: ServiceDefinition?, job: Job?,
                     statusAvailable: Bool, problem: String? = nil) -> ServiceRow {
        let problem = problem ?? loginErrors[id]
        let status: String
        if job?.pid != nil { status = "Running" }
        else if let exit = job?.exitStatus, exit != 0 { status = "Failed (\(exit))" }
        else if problem != nil { status = "Needs attention" }
        else if !statusAvailable { status = "Unknown" }
        else { status = "Stopped" }
        return ServiceRow(id: id, name: definition?.name.flatMap { $0.isEmpty ? nil : $0 } ?? id,
                          definitionURL: url, startAtLogin: definition.map { $0.startAtLogin ?? false },
                          pid: job?.pid, loaded: job != nil, status: status, problem: problem)
    }

    func logURL(id: String, stream: String) -> URL {
        logs.appendingPathComponent("\(id).\(stream).log")
    }

    private func prepareJob(id: String, definition: ServiceDefinition) throws -> URL {
        try prepare()
        let label = labelPrefix + id
        let plist = jobs.appendingPathComponent(label + ".plist")
        let executable = expandedPath(definition.command[0])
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
            "ProgramArguments": [executable] + Array(definition.command.dropFirst()),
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

    func start(id: String) throws {
        let definition = try load(definitionURL(id: id))
        let job = try loadedJobs()[id]
        if job?.pid != nil { return }
        let plist = try prepareJob(id: id, definition: definition)
        if job != nil { try stop(id: id) }
        try bootstrap(id: id, plist: plist)
    }

    func stop(id: String) throws {
        guard validID(id) else { throw DaemonsError("Invalid service ID.") }
        if try loadedJobs()[id] != nil {
            _ = try launchctl(["bootout", domain + "/" + labelPrefix + id])
        }
        loginErrors[id] = nil
    }

    func restart(id: String) throws {
        let definition = try load(definitionURL(id: id))
        let plist = try prepareJob(id: id, definition: definition)
        try stop(id: id)
        try bootstrap(id: id, plist: plist)
    }

    func startLoginServices() throws {
        let loaded = try loadedJobs()
        for url in try definitions() {
            let id = url.deletingPathExtension().lastPathComponent
            guard let definition = try? load(url),
                  definition.startAtLogin == true, loaded[id] == nil else { continue }
            do {
                try bootstrap(id: id, plist: prepareJob(id: id, definition: definition))
            } catch {
                loginErrors[id] = error.localizedDescription
            }
        }
    }

    func toggleLogin(id: String) throws {
        let url = try definitionURL(id: id)
        let definition = try load(url)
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
