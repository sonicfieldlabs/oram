import CryptoKit
import Darwin
import Foundation

/// Owns the lifecycle of the ORAM daemon the app launches.
///
/// - The app passes its own PID (`--parent-pid`), so the daemon exits if the
///   app crashes or is force-quit.
/// - On quit, `stop(client:)` asks the daemon to shut down and terminates the
///   process if it does not exit in time. Daemons the app did not launch (for
///   example `oram daemon` started in a terminal) are left running.
/// - On launch, a running daemon whose version differs from the app's bundled
///   engine is replaced, so an app update also updates the engine.
final class DaemonManager: @unchecked Sendable {
    private let lock = NSLock()
    private var launchedProcess: Process?

    struct LaunchOutcome {
        let status: String
        let health: Health?
    }

    struct LaunchCommand {
        let executableURL: URL
        let arguments: [String]
    }

    func launchIfNeeded(client: DaemonClient) async -> String {
        await launchWithHealth(client: client).status
    }

    func launchWithHealth(client: DaemonClient) async -> LaunchOutcome {
        guard let root = findPythonProject() else {
            return LaunchOutcome(status: "daemon not running", health: nil)
        }
        let expectedVersion = Self.projectVersion(root: root)

        if (try? await client.loadMetadata()) != nil, let health = try? await client.health() {
            if expectedVersion == nil || health.version == expectedVersion {
                return LaunchOutcome(status: "connected", health: health)
            }
            await replaceMismatchedDaemon(client: client)
        }

        let support = Self.supportDirectory()
        let venvDir = support.appendingPathComponent("venv", isDirectory: true)
        let stamp = Self.expectedStamp(root: root)
        let env = daemonEnvironment()
        let fallback = fallbackLaunchCommand(root: root)

        return await launchWithDirectFallback(
            root: root,
            venvDir: venvDir,
            stamp: stamp,
            environment: env,
            fallbackCommand: fallback,
            logHandleProvider: { self.daemonLogHandle() },
            client: client
        )
    }

    func launchWithDirectFallback(
        root: URL,
        venvDir: URL,
        stamp: String?,
        environment: [String: String],
        fallbackCommand: LaunchCommand,
        logHandleProvider: () -> FileHandle = { FileHandle.nullDevice },
        waitTimeoutMs: UInt64 = 9_000,
        client: DaemonClient
    ) async -> LaunchOutcome {
        if let direct = Self.directExecutable(venvDir: venvDir, expectedStamp: stamp) {
            let directCommand = LaunchCommand(
                executableURL: direct,
                arguments: directDaemonArguments()
            )
            let directOutcome = await runAndAwaitHealth(
                command: directCommand,
                root: root,
                environment: environment,
                logHandle: logHandleProvider(),
                waitTimeoutMs: waitTimeoutMs,
                client: client
            )
            if directOutcome.health != nil || directOutcome.status == Self.startingStatus {
                return directOutcome
            }
            // Direct `.venv/bin/oram` failed to spawn or exited before becoming healthy:
            // invalidate `.oram-stamp` and immediately retry via `uv run --locked --no-editable`.
            Self.invalidateStamp(venvDir: venvDir)
        }

        let fallbackOutcome = await runAndAwaitHealth(
            command: fallbackCommand,
            root: root,
            environment: environment,
            logHandle: logHandleProvider(),
            waitTimeoutMs: waitTimeoutMs,
            client: client
        )
        if fallbackOutcome.health != nil {
            Self.writeStamp(stamp, venvDir: venvDir)
        }
        return fallbackOutcome
    }

    private func runAndAwaitHealth(
        command: LaunchCommand,
        root: URL,
        environment: [String: String],
        logHandle: FileHandle,
        waitTimeoutMs: UInt64,
        client: DaemonClient
    ) async -> LaunchOutcome {
        let process = Process()
        process.executableURL = command.executableURL
        process.arguments = command.arguments
        process.currentDirectoryURL = root
        process.environment = environment
        process.standardOutput = logHandle
        process.standardError = logHandle

        do {
            try process.run()
        } catch {
            return LaunchOutcome(status: "daemon launch failed", health: nil)
        }
        setLaunchedProcess(process)

        // Tighter initial backoff (50 -> 100 -> 250 ms) and immediate exit check
        // so a fast crash never stalls startup for 9 seconds.
        let initialBackoffMs: [UInt64] = [50, 50, 100, 100, 150, 200]
        var elapsedMs: UInt64 = 0
        var attempt = 0
        while elapsedMs < waitTimeoutMs {
            if !process.isRunning {
                return LaunchOutcome(status: "daemon exited — see ORAM/daemon.log", health: nil)
            }
            let waitMs = attempt < initialBackoffMs.count ? initialBackoffMs[attempt] : 250
            attempt += 1
            try? await Task.sleep(nanoseconds: waitMs * 1_000_000)
            elapsedMs += waitMs
            if !process.isRunning {
                return LaunchOutcome(status: "daemon exited — see ORAM/daemon.log", health: nil)
            }
            if (try? await client.loadMetadata()) != nil, let health = try? await client.health() {
                return LaunchOutcome(status: "connected", health: health)
            }
        }

        if process.isRunning {
            // the first launch downloads Python and ORAM's packages with uv
            return LaunchOutcome(status: Self.startingStatus, health: nil)
        }
        return LaunchOutcome(status: "daemon exited — see ORAM/daemon.log", health: nil)
    }

    private func fallbackLaunchCommand(root: URL) -> LaunchCommand {
        let uv = bundledUV()
        return LaunchCommand(
            executableURL: uv ?? URL(fileURLWithPath: "/usr/bin/env"),
            arguments: uv == nil
                ? ["uv"] + daemonArguments(root: root)
                : daemonArguments(root: root)
        )
    }

    /// Stop the daemon this app launched. Called from the app's quit path.
    func stop(client: DaemonClient) async {
        guard let process = takeLaunchedProcess(), process.isRunning else {
            return
        }
        // graceful: stops audio, closes the input stream, removes the
        // discovery file
        try? await client.requestShutdown()
        if await Self.waitForExit(process, seconds: 4) {
            return
        }
        process.terminate()
        if await Self.waitForExit(process, seconds: 2) {
            return
        }
        kill(process.processIdentifier, SIGKILL)
    }

    private func replaceMismatchedDaemon(client: DaemonClient) async {
        let stalePID = await client.metadata?.pid ?? 0
        try? await client.requestShutdown()
        if await Self.waitUntilOffline(client: client, seconds: 5) {
            return
        }
        // daemons older than the shutdown endpoint: ask the process directly
        if stalePID > 0 {
            kill(pid_t(stalePID), SIGTERM)
            _ = await Self.waitUntilOffline(client: client, seconds: 3)
        }
    }

    static let startingStatus = "starting engine (the first launch can take a few minutes)"

    /// True while a daemon this app launched is still running but not yet
    /// answering — the AppStore keeps "starting" instead of "offline".
    var launchedDaemonIsRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return launchedProcess?.isRunning ?? false
    }

    private func setLaunchedProcess(_ process: Process) {
        lock.lock()
        launchedProcess = process
        lock.unlock()
    }

    private func takeLaunchedProcess() -> Process? {
        lock.lock()
        defer { lock.unlock() }
        let process = launchedProcess
        launchedProcess = nil
        return process
    }

    private static func waitForExit(_ process: Process, seconds: Double) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while process.isRunning && Date() < deadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        return !process.isRunning
    }

    private static func waitUntilOffline(client: DaemonClient, seconds: Double) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if (try? await client.health()) == nil {
                return true
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        return false
    }

    /// The `[project]` version of the bundled Python engine — what a daemon
    /// launched from this app reports on /health.
    static func projectVersion(root: URL) -> String? {
        guard let text = try? String(contentsOf: root.appendingPathComponent("pyproject.toml"), encoding: .utf8) else {
            return nil
        }
        var inProject = false
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("[") {
                inProject = line == "[project]"
                continue
            }
            guard inProject, line.hasPrefix("version") else { continue }
            let parts = line.split(separator: "=", maxSplits: 1)
            guard parts.count == 2, parts[0].trimmingCharacters(in: .whitespaces) == "version" else { continue }
            return parts[1].trimmingCharacters(in: CharacterSet(charactersIn: " \"'"))
        }
        return nil
    }

    private func findPythonProject() -> URL? {
        if let resourceURL = Bundle.main.resourceURL {
            let bundled = resourceURL.appendingPathComponent("oram-python")
            if FileManager.default.fileExists(atPath: bundled.appendingPathComponent("pyproject.toml").path) {
                return bundled
            }
        }

        var url = Bundle.main.bundleURL
        for _ in 0..<8 {
            let candidate = url.appendingPathComponent("pyproject.toml")
            if FileManager.default.fileExists(atPath: candidate.path) {
                return url
            }
            url.deleteLastPathComponent()
        }
        return nil
    }

    private func bundledUV() -> URL? {
        guard let resourceURL = Bundle.main.resourceURL else {
            return nil
        }
        let url = resourceURL.appendingPathComponent("bin/uv")
        return FileManager.default.isExecutableFile(atPath: url.path) ? url : nil
    }

    static func supportDirectory() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ORAM", isDirectory: true)
    }

    static func buildIdentity(bundle: Bundle = .main) -> String {
        var parts: [String] = []
        if let bundleVersion = bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
           !bundleVersion.isEmpty {
            parts.append("bv:\(bundleVersion)")
        }
        if let shortVersion = bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
           !shortVersion.isEmpty {
            parts.append("sv:\(shortVersion)")
        }
        if let execURL = bundle.executableURL,
           let attrs = try? FileManager.default.attributesOfItem(atPath: execURL.path) {
            let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
            let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            parts.append(String(format: "exe:%lld:%.6f", size, mtime))
        }
        return parts.joined(separator: "|")
    }

    private static func updateHasher(_ hasher: inout SHA256, label: String, data: Data) {
        hasher.update(data: Data(label.utf8))
        hasher.update(data: Data([0]))
        hasher.update(data: data)
        hasher.update(data: Data([0]))
    }

    private static func gitHeadFingerprint(root: URL) -> Data? {
        let dotGit = root.appendingPathComponent(".git")
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dotGit.path, isDirectory: &isDir) else { return nil }
        let gitDir: URL
        if isDir.boolValue {
            gitDir = dotGit
        } else if let text = try? String(contentsOf: dotGit, encoding: .utf8),
                  text.hasPrefix("gitdir:") {
            let rel = text.dropFirst("gitdir:".count).trimmingCharacters(in: .whitespacesAndNewlines)
            gitDir = URL(fileURLWithPath: rel, relativeTo: root).standardizedFileURL
        } else {
            return nil
        }
        let headURL = gitDir.appendingPathComponent("HEAD")
        guard let headText = try? String(contentsOf: headURL, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines) else {
            return nil
        }
        if headText.hasPrefix("ref:") {
            let refPath = headText.dropFirst("ref:".count).trimmingCharacters(in: .whitespacesAndNewlines)
            let refURL = gitDir.appendingPathComponent(refPath)
            if let commit = try? String(contentsOf: refURL, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines) {
                return Data("\(headText)\n\(commit)".utf8)
            }
        }
        return Data(headText.utf8)
    }

    static func expectedStamp(root: URL, buildIdentity: String? = nil) -> String? {
        let fm = FileManager.default
        let version = projectVersion(root: root) ?? "dev"
        let pyprojectURL = root.appendingPathComponent("pyproject.toml")
        let lockURL = root.appendingPathComponent("uv.lock")
        let pyprojectData = try? Data(contentsOf: pyprojectURL)
        let lockData = try? Data(contentsOf: lockURL)
        guard pyprojectData != nil || lockData != nil else { return nil }

        var hasher = SHA256()
        if let pyprojectData {
            updateHasher(&hasher, label: "pyproject.toml", data: pyprojectData)
        }
        if let lockData {
            updateHasher(&hasher, label: "uv.lock", data: lockData)
        }
        let identity = buildIdentity ?? Self.buildIdentity()
        if !identity.isEmpty {
            updateHasher(&hasher, label: "build", data: Data(identity.utf8))
        }
        if let gitHead = gitHeadFingerprint(root: root) {
            updateHasher(&hasher, label: "git-head", data: gitHead)
        }

        let srcURL = root.appendingPathComponent("src", isDirectory: true)
            .resolvingSymlinksInPath()
            .standardizedFileURL
        var isSrcDir: ObjCBool = false
        if fm.fileExists(atPath: srcURL.path, isDirectory: &isSrcDir), isSrcDir.boolValue,
           let enumerator = fm.enumerator(
               at: srcURL,
               includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
               options: [.skipsHiddenFiles]
           ) {
            var sourceFiles: [(String, URL)] = []
            let prefix = srcURL.path.hasSuffix("/") ? srcURL.path : srcURL.path + "/"
            for case let fileURL as URL in enumerator {
                let name = fileURL.lastPathComponent
                let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey])
                if values?.isDirectory == true {
                    if name == "__pycache__" {
                        enumerator.skipDescendants()
                    }
                    continue
                }
                guard values?.isRegularFile == true else { continue }
                if name.hasSuffix(".pyc") || name.hasSuffix(".pyo") { continue }
                let resolvedPath = fileURL.resolvingSymlinksInPath().standardizedFileURL.path
                let relPath = resolvedPath.hasPrefix(prefix)
                    ? String(resolvedPath.dropFirst(prefix.count))
                    : resolvedPath
                sourceFiles.append((relPath, fileURL))
            }
            sourceFiles.sort { $0.0 < $1.0 }
            for (relPath, fileURL) in sourceFiles {
                if let fileData = try? Data(contentsOf: fileURL) {
                    updateHasher(&hasher, label: "src:\(relPath)", data: fileData)
                }
            }
        }

        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return "\(version):\(digest)"
    }

    static func directExecutable(venvDir: URL, expectedStamp: String?) -> URL? {
        guard let expectedStamp else { return nil }
        let stampURL = venvDir.appendingPathComponent(".oram-stamp")
        let oramBin = venvDir.appendingPathComponent("bin/oram")
        guard FileManager.default.isExecutableFile(atPath: oramBin.path),
              let recorded = try? String(contentsOf: stampURL, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines),
              recorded == expectedStamp else {
            return nil
        }
        return oramBin
    }

    static func invalidateStamp(venvDir: URL) {
        let stampURL = venvDir.appendingPathComponent(".oram-stamp")
        try? FileManager.default.removeItem(at: stampURL)
    }

    static func writeStamp(_ stamp: String?, venvDir: URL) {
        guard let stamp else { return }
        let oramBin = venvDir.appendingPathComponent("bin/oram")
        guard FileManager.default.isExecutableFile(atPath: oramBin.path) else { return }
        let stampURL = venvDir.appendingPathComponent(".oram-stamp")
        try? Data(stamp.utf8).write(to: stampURL, options: .atomic)
    }

    private func directDaemonArguments() -> [String] {
        [
            "daemon",
            "--host",
            "127.0.0.1",
            "--port",
            "auto",
            "--parent-pid",
            String(ProcessInfo.processInfo.processIdentifier)
        ]
    }

    private func daemonArguments(root: URL) -> [String] {
        [
            "run",
            "--locked",
            "--no-editable",
            "--reinstall-package",
            "oram",
            "--project",
            root.path,
            "oram",
            "daemon",
            "--host",
            "127.0.0.1",
            "--port",
            "auto",
            "--parent-pid",
            String(ProcessInfo.processInfo.processIdentifier)
        ]
    }

    private func daemonEnvironment() -> [String: String] {
        var environment = ProcessInfo.processInfo.environment
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ORAM", isDirectory: true)
        let cache = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ORAM", isDirectory: true)
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        // The locked Mac dependencies ship wheels for 3.12. Choosing the
        // latest interpreter can trigger compiler builds on first launch.
        if bundledUV() != nil && environment["UV_PYTHON"] == nil {
            environment["UV_PYTHON"] = "3.12"
        }
        environment["UV_PROJECT_ENVIRONMENT"] = support.appendingPathComponent("venv").path
        environment["UV_CACHE_DIR"] = cache.appendingPathComponent("uv").path
        environment["UV_PYTHON_INSTALL_DIR"] = support.appendingPathComponent("python").path
        environment["ORAM_DISABLE_DOTENV"] = "1"
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        return environment
    }

    private func daemonLogHandle() -> FileHandle {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ORAM", isDirectory: true)
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        let logURL = support.appendingPathComponent("daemon.log")
        Self.rotateLog(at: logURL)
        if !FileManager.default.fileExists(atPath: logURL.path) {
            // createFile replaces an existing file, so only call it for a new log:
            // the previous launch's output is what explains a crash
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }
        if let handle = try? FileHandle(forWritingTo: logURL) {
            _ = try? handle.seekToEnd()
            if let marker = "\n--- ORAM daemon launch \(Date()) ---\n".data(using: .utf8) {
                try? handle.write(contentsOf: marker)
            }
            return handle
        }
        return FileHandle.nullDevice
    }

    /// Keep the log bounded: past the limit it becomes `daemon.log.1`
    /// (replacing the older backup) and a fresh log starts.
    static let logRotationBytes = 5 * 1024 * 1024

    static func rotateLog(at url: URL, limit: Int = logRotationBytes) {
        let manager = FileManager.default
        guard let size = (try? manager.attributesOfItem(atPath: url.path))?[.size] as? NSNumber,
              size.intValue > limit else { return }
        let backup = url.appendingPathExtension("1")
        try? manager.removeItem(at: backup)
        try? manager.moveItem(at: url, to: backup)
    }


}
