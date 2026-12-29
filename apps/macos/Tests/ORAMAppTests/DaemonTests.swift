import Foundation
import Testing
@testable import ORAMApp

private struct TransportCase: Decodable {
    let text: String
    let action: String
}

private func contract() throws -> [TransportCase] {
    var root = URL(fileURLWithPath: #filePath)
    for _ in 0..<5 { root.deleteLastPathComponent() }
    let data = try Data(contentsOf: root.appendingPathComponent("tests/fixtures/transport.json"))
    return try JSONDecoder().decode([TransportCase].self, from: data)
}

private final class FakeDaemon: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        do {
            guard let url = request.url, url.path == "/command", request.httpMethod == "POST",
                  request.value(forHTTPHeaderField: "Idempotency-Key") != nil,
                  request.value(forHTTPHeaderField: "Authorization") == "Bearer test" else {
                throw URLError(.badURL)
            }
            var body = request.httpBody ?? Data()
            if let stream = request.httpBodyStream {
                stream.open()
                defer { stream.close() }
                var bytes = [UInt8](repeating: 0, count: 1024)
                while stream.hasBytesAvailable {
                    let count = stream.read(&bytes, maxLength: bytes.count)
                    guard count > 0 else { break }
                    body.append(contentsOf: bytes.prefix(count))
                }
            }
            let payload = try JSONDecoder().decode([String: String].self, from: body)
            let match = try contract().first { $0.text == payload["text"] }
            let ok = match != nil && payload["provider"] == "local"
            let data = try JSONSerialization.data(withJSONObject: ["status": ok ? "ok" : "error",
                                                                     "message": match?.action ?? "invalid command"])
            let reply = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
            client?.urlProtocol(self, didReceive: reply, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch { client?.urlProtocol(self, didFailWithError: error) }
    }
}

@Test @MainActor func commandContract() async throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let metadata = """
    {"pid":1,"host":"127.0.0.1","port":12345,"started_at":"","version":"test",
     "auth_token_configured":true,"metadata_path":"","auth":{"enabled":true,"token":"test"}}
    """
    try Data(metadata.utf8).write(to: file)
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [FakeDaemon.self]
    let client = DaemonClient(session: URLSession(configuration: config), discoveryFile: file)
    _ = try client.loadMetadata()
    for item in try contract() {
        try await client.sendCommand(item.text, provider: "local", model: "auto")
    }
    do {
        try await client.sendCommand("invalid", provider: "local", model: "auto")
        Issue.record("Accepted a refused command")
    } catch DaemonError.refused(let message) {
        #expect(message == "invalid command")
    }
}

@Test func eventAndLayerState() throws {
    let data = """
    {"version":"test","mode":"record","scene":"","sample_rate":48000,"block_size":512,
     "session_dir":"","library_dir":"","selected_layer":4,"audio_running":true,"input_available":false,
     "recording":false,"gateway":"","engine_count":0,"layers":[],"log":["error","error"],
     "log_events":[{"id":"a","message":"error"},{"id":"b","message":"error"}]}
    """
    let state = try JSONDecoder().decode(EngineState.self, from: Data(data.utf8))
    #expect(state.selectedLayer == 4)
    #expect(state.inputAvailable == false)
    #expect(state.logEvents?.map(\.id) == ["a", "b"])
}

private final class RecordingDaemon: URLProtocol, @unchecked Sendable {
    struct Entry {
        let path: String
        let method: String
        let timeout: TimeInterval
        let body: [String: Any]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var byPort: [Int: [Entry]] = [:]

    static func reset(port: Int) {
        lock.lock()
        byPort[port] = []
        lock.unlock()
    }

    static func recorded(port: Int) -> [Entry] {
        lock.lock()
        defer { lock.unlock() }
        return byPort[port] ?? []
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        var bodyData = request.httpBody ?? Data()
        if let stream = request.httpBodyStream {
            stream.open()
            defer { stream.close() }
            var bytes = [UInt8](repeating: 0, count: 1024)
            while stream.hasBytesAvailable {
                let count = stream.read(&bytes, maxLength: bytes.count)
                guard count > 0 else { break }
                bodyData.append(contentsOf: bytes.prefix(count))
            }
        }
        let parsed = (try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any]) ?? [:]
        let port = url.port ?? 0
        Self.lock.lock()
        Self.byPort[port, default: []].append(Entry(path: url.path, method: request.httpMethod ?? "GET",
                                                    timeout: request.timeoutInterval, body: parsed))
        Self.lock.unlock()

        let payload: [String: Any]
        if url.path == "/health" {
            payload = ["status": "ok", "version": "0.4.3", "audio_running": true]
        } else if url.path == "/sessions" {
            payload = ["sessions": []]
        } else {
            payload = ["status": "ok", "message": "ok"]
        }
        let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
        let reply = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: reply, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }
}

@Test @MainActor func generateFromLayerIncludesProviderAndTimeoutsAreTight() async throws {
    let port = 12346
    RecordingDaemon.reset(port: port)
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let metadata = """
    {"pid":1,"host":"127.0.0.1","port":\(port),"started_at":"","version":"0.4.3",
     "auth_token_configured":true,"metadata_path":"","auth":{"enabled":true,"token":"tok"}}
    """
    try Data(metadata.utf8).write(to: file)
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [RecordingDaemon.self]
    let client = DaemonClient(session: URLSession(configuration: config), discoveryFile: file)
    _ = try client.loadMetadata()

    let health = try await client.health()
    #expect(health.version == "0.4.3")
    let healthReq = RecordingDaemon.recorded(port: port).last
    #expect(healthReq?.path == "/health")
    #expect(healthReq?.timeout == DaemonClient.healthTimeout)

    try await client.generateFromLayer(2, engine: "elevenlabs-sfx", provider: "elevenlabs")
    let genReq = RecordingDaemon.recorded(port: port).last
    #expect(genReq?.path == "/layer/generate")
    #expect(genReq?.body["provider"] as? String == "elevenlabs")
    #expect(genReq?.body["engine"] as? String == "elevenlabs-sfx")
    #expect(genReq?.body["target"] as? Int == 2)
}

@Test @MainActor func storeFastPathsTransportAndSkipsSessionsOnNonSessionCommands() async throws {
    let port = 12347
    RecordingDaemon.reset(port: port)
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let metadata = """
    {"pid":1,"host":"127.0.0.1","port":\(port),"started_at":"","version":"0.4.3",
     "auth_token_configured":true,"metadata_path":"","auth":{"enabled":true,"token":"tok"}}
    """
    try Data(metadata.utf8).write(to: file)
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [RecordingDaemon.self]
    let client = DaemonClient(session: URLSession(configuration: config), discoveryFile: file)
    _ = try client.loadMetadata()
    let store = AppStore(client: client)

    // Verify shared transport contract fast-paths
    for item in try contract() {
        let expected: AppStore.TransportFastPath = item.action == "kill_audio" ? .silence : .stop
        #expect(AppStore.transportFastPath(item.text) == expected)
    }

    _ = await store.sendCommand("stop recording")
    #expect(RecordingDaemon.recorded(port: port).contains { $0.path == "/record/stop" })

    _ = await store.sendCommand("silence all")
    #expect(RecordingDaemon.recorded(port: port).contains { $0.path == "/silence" })

    RecordingDaemon.reset(port: port)
    _ = await store.sendCommand("select layer 2")
    #expect(!RecordingDaemon.recorded(port: port).contains { $0.path == "/sessions" })

    RecordingDaemon.reset(port: port)
    _ = await store.sendCommand("save session")
    #expect(RecordingDaemon.recorded(port: port).contains { $0.path == "/sessions" })
}

@Test @MainActor func structuralEquatableIgnoresMetersAndPlayhead() throws {
    let base = """
    {"version":"test","mode":"record","scene":"","sample_rate":48000,"block_size":512,
     "session_dir":"","library_dir":"","selected_layer":1,"audio_running":true,"input_available":true,
     "recording":false,"input_level":0.1,"output_level":0.2,"recording_seconds":1.0,"master_recording_seconds":2.0,
     "gateway":"","engine_count":1,"layers":[
       {"id":"l1","slot":1,"name":"Layer 1","state":"active","source_type":"recorded","duration":2.0,
        "muted":false,"solo":false,"volume":1.0,"pan":0.0,"is_generated":false,"waveform":[0.1],
        "waveform_revision":3,"playhead_pct":12.5}
     ],"log":[]}
    """
    let heartbeat = base
        .replacingOccurrences(of: "\"input_level\":0.1", with: "\"input_level\":0.9")
        .replacingOccurrences(of: "\"output_level\":0.2", with: "\"output_level\":0.8")
        .replacingOccurrences(of: "\"recording_seconds\":1.0", with: "\"recording_seconds\":5.0")
        .replacingOccurrences(of: "\"playhead_pct\":12.5", with: "\"playhead_pct\":88.0")
    let structuralChange = base.replacingOccurrences(of: "\"muted\":false", with: "\"muted\":true")

    let a = try JSONDecoder().decode(EngineState.self, from: Data(base.utf8))
    let b = try JSONDecoder().decode(EngineState.self, from: Data(heartbeat.utf8))
    let c = try JSONDecoder().decode(EngineState.self, from: Data(structuralChange.utf8))
    #expect(a == b)
    #expect(a != c)

    let store = AppStore()
    store.apply(state: a)
    #expect(store.meters.inputLevel == 0.1)
    #expect(store.meters.playheads[1] == 12.5)
    store.apply(state: b)
    // Meters updated while structural state skipped redundant mutation
    #expect(store.meters.inputLevel == 0.9)
    #expect(store.meters.playheads[1] == 88.0)
    #expect(store.state?.inputLevel == 0.1)
}

@Test func daemonStampMatchesAndDetectsLockChanges() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    let venv = root.appendingPathComponent("venv", isDirectory: true)
    let bin = venv.appendingPathComponent("bin", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)

    try "[project]\nversion = \"0.4.3\"\n".write(to: root.appendingPathComponent("pyproject.toml"), atomically: true, encoding: .utf8)
    try "lock-v1".write(to: root.appendingPathComponent("uv.lock"), atomically: true, encoding: .utf8)

    let oramBin = bin.appendingPathComponent("oram")
    try "#!/bin/sh\nexit 0\n".write(to: oramBin, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: oramBin.path)

    let stamp1 = DaemonManager.expectedStamp(root: root)
    #expect(stamp1 != nil)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp1) == nil)

    DaemonManager.writeStamp(stamp1, venvDir: venv)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp1) == oramBin)

    try "lock-v2".write(to: root.appendingPathComponent("uv.lock"), atomically: true, encoding: .utf8)
    let stamp2 = DaemonManager.expectedStamp(root: root)
    #expect(stamp2 != stamp1)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp2) == nil)
}

@Test func daemonStampInvalidatesOnSourceAndBuildIdentityChanges() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    let srcDir = root.appendingPathComponent("src/oram", isDirectory: true)
    let venv = root.appendingPathComponent("venv", isDirectory: true)
    let bin = venv.appendingPathComponent("bin", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)

    try "[project]\nversion = \"0.4.3\"\n".write(to: root.appendingPathComponent("pyproject.toml"), atomically: true, encoding: .utf8)
    try "lock-v1".write(to: root.appendingPathComponent("uv.lock"), atomically: true, encoding: .utf8)
    let pyFile = srcDir.appendingPathComponent("cli.py")
    try "VERSION_IMPL = 1\n".write(to: pyFile, atomically: true, encoding: .utf8)

    let oramBin = bin.appendingPathComponent("oram")
    try "#!/bin/sh\nexit 0\n".write(to: oramBin, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: oramBin.path)

    let stamp1 = DaemonManager.expectedStamp(root: root, buildIdentity: "bv:100|exe:1024:1.0")
    #expect(stamp1 != nil)
    DaemonManager.writeStamp(stamp1, venvDir: venv)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp1) == oramBin)

    // Mutate Python source with identical pyproject.toml version and uv.lock
    try "VERSION_IMPL = 2\n".write(to: pyFile, atomically: true, encoding: .utf8)
    let stamp2 = DaemonManager.expectedStamp(root: root, buildIdentity: "bv:100|exe:1024:1.0")
    #expect(stamp2 != stamp1)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp2) == nil)

    // Re-stamp after source change, then mutate build identity with identical files
    DaemonManager.writeStamp(stamp2, venvDir: venv)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp2) == oramBin)

    let stamp3 = DaemonManager.expectedStamp(root: root, buildIdentity: "bv:101|exe:2048:2.0")
    #expect(stamp3 != stamp2)
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp3) == nil)
}

@Test @MainActor func directLaunchFailureInvalidatesStampAndFallsBackToUV() async throws {
    let port = 12348
    RecordingDaemon.reset(port: port)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    let venv = root.appendingPathComponent("venv", isDirectory: true)
    let bin = venv.appendingPathComponent("bin", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)

    try "[project]\nversion = \"0.4.3\"\n".write(to: root.appendingPathComponent("pyproject.toml"), atomically: true, encoding: .utf8)
    try "lock-v1".write(to: root.appendingPathComponent("uv.lock"), atomically: true, encoding: .utf8)

    // Broken direct executable that exits immediately before becoming healthy
    let oramBin = bin.appendingPathComponent("oram")
    let directMarker = root.appendingPathComponent("direct-ran")
    try "#!/bin/sh\necho ran > \"\(directMarker.path)\"\nexit 1\n".write(to: oramBin, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: oramBin.path)

    let stamp = DaemonManager.expectedStamp(root: root, buildIdentity: "bv:100")
    DaemonManager.writeStamp(stamp, venvDir: venv)
    let stampURL = venv.appendingPathComponent(".oram-stamp")
    #expect(FileManager.default.fileExists(atPath: stampURL.path))

    let discoveryFile = root.appendingPathComponent("oram-daemon.json")
    let fallbackMarker = root.appendingPathComponent("fallback-ran")
    let stampAbsentMarker = root.appendingPathComponent("stamp-absent-before-fallback")
    let fakeUV = root.appendingPathComponent("fake-uv.sh")
    let fakeUVScript = """
    #!/bin/sh
    echo fallback > "\(fallbackMarker.path)"
    if [ ! -f "\(stampURL.path)" ]; then
      echo absent > "\(stampAbsentMarker.path)"
    fi
    cat > "\(discoveryFile.path)" <<'EOF'
    {"pid":1,"host":"127.0.0.1","port":\(port),"started_at":"","version":"0.4.3","auth_token_configured":true,"metadata_path":"","auth":{"enabled":true,"token":"tok"}}
    EOF
    sleep 5
    """
    try fakeUVScript.write(to: fakeUV, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeUV.path)

    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [RecordingDaemon.self]
    let client = DaemonClient(session: URLSession(configuration: config), discoveryFile: discoveryFile)

    let manager = DaemonManager()
    let outcome = await manager.launchWithDirectFallback(
        root: root,
        venvDir: venv,
        stamp: stamp,
        environment: ProcessInfo.processInfo.environment,
        fallbackCommand: DaemonManager.LaunchCommand(executableURL: fakeUV, arguments: []),
        waitTimeoutMs: 3_000,
        client: client
    )
    await manager.stop(client: client)

    #expect(outcome.status == "connected")
    #expect(outcome.health?.version == "0.4.3")
    #expect(FileManager.default.fileExists(atPath: directMarker.path))
    #expect(FileManager.default.fileExists(atPath: fallbackMarker.path))
    #expect(FileManager.default.fileExists(atPath: stampAbsentMarker.path))
    // Once fallback succeeds, .oram-stamp is re-written
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp) == oramBin)

    // Also verify spawn failure (broken shebang) invalidates stamp and does not re-write when fallback fails
    try "#!/nonexistent/oram-interpreter\n".write(to: oramBin, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: oramBin.path)
    let failingFallback = root.appendingPathComponent("failing-uv.sh")
    try "#!/bin/sh\nexit 1\n".write(to: failingFallback, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: failingFallback.path)
    try? FileManager.default.removeItem(at: discoveryFile)

    let failOutcome = await manager.launchWithDirectFallback(
        root: root,
        venvDir: venv,
        stamp: stamp,
        environment: ProcessInfo.processInfo.environment,
        fallbackCommand: DaemonManager.LaunchCommand(executableURL: failingFallback, arguments: []),
        waitTimeoutMs: 1_000,
        client: client
    )
    #expect(failOutcome.health == nil)
    #expect(!FileManager.default.fileExists(atPath: stampURL.path))
    #expect(DaemonManager.directExecutable(venvDir: venv, expectedStamp: stamp) == nil)
}
