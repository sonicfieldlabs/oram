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

    func launchIfNeeded(client: DaemonClient) async -> String {
        guard let root = findPythonProject() else {
            return "daemon not running"
        }
        let expectedVersion = Self.projectVersion(root: root)

        if (try? await client.loadMetadata()) != nil, let health = try? await client.health() {
            if expectedVersion == nil || health.version == expectedVersion {
                return "connected"
            }
            await replaceMismatchedDaemon(client: client)
        }

        let process = Process()
        let uv = bundledUV()
        process.executableURL = uv ?? URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = uv == nil
            ? ["uv"] + daemonArguments(root: root)
            : daemonArguments(root: root)
        process.currentDirectoryURL = root
        process.environment = daemonEnvironment()
        let logHandle = daemonLogHandle()
        process.standardOutput = logHandle
        process.standardError = logHandle

        do {
            try process.run()
        } catch {
            return "daemon launch failed"
        }
        setLaunchedProcess(process)

        for _ in 0..<30 {
            try? await Task.sleep(nanoseconds: 300_000_000)
            if (try? await client.loadMetadata()) != nil, (try? await client.health()) != nil {
                return "connected"
            }
        }

        if process.isRunning {
            // the first launch downloads Python and ORAM's packages with uv
            return Self.startingStatus
        }
        return "daemon exited — see ORAM/daemon.log"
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

    private func daemonArguments(root: URL) -> [String] {
        [
            "run",
            "--locked",
            "--no-editable",
            "--extra",
            "web",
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
