import Foundation

// Hold the first reply until an unrelated request has already completed.
private final class Fixture: URLProtocol, @unchecked Sendable {
    static let lock = NSLock()
    static var pending: Fixture?
    static var blocked: Bool { lock.withLock { pending != nil } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        let url = request.url!
        let token = url.port == 8123 ? "old" : "new"
        precondition(request.value(forHTTPHeaderField: "Authorization") == "Bearer \(token)")
        if url.path.hasSuffix("/delete") || url.path.hasPrefix("/waveform") || url.query?.contains("q=slow") == true {
            Self.lock.withLock { Self.pending = self }
        } else {
            precondition(url.port == 8124)
            reply(#"{"sounds":[],"total":7}"#)
        }
    }

    static func release(_ body: String) {
        let task = lock.withLock { let task = pending!; pending = nil; return task }
        task.reply(body)
    }

    private func reply(_ body: String) {
        let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
        client!.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client!.urlProtocol(self, didLoad: Data(body.utf8))
        client!.urlProtocolDidFinishLoading(self)
    }

    static func wait() async throws {
        for _ in 0..<500 {
            if blocked { return }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        fatalError("Missing fixture request")
    }
}

@main
struct DaemonReconnectTests {
    @MainActor static func main() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [Fixture.self]
        let client = DaemonClient(session: URLSession(configuration: config), discoveryFile: url)
        let store = AppStore(client: client)

        @MainActor func connect(_ port: Int, _ token: String) throws {
            let metadata = """
            {"pid":1,"host":"127.0.0.1","port":\(port),"started_at":"","version":"1","auth_token_configured":true,
             "metadata_path":"","auth":{"enabled":true,"token":"\(token)"}}
            """
            try Data(metadata.utf8).write(to: url)
            _ = try client.loadMetadata()
        }
        try connect(8123, "old")
        let old = Task { try await client.sounds(query: "slow") }
        try await Fixture.wait()
        try connect(8124, "new")
        Fixture.release(#"{"sounds":[],"total":9}"#)
        do { _ = try await old.value; fatalError("Old daemon response accepted") } catch is CancellationError {}
        let search = Task { await store.searchSounds("slow") }
        try await Fixture.wait()
        await store.searchSounds("fast")
        Fixture.release(#"{"sounds":[],"total":9}"#)
        await search.value
        precondition(store.soundsQuery == "fast" && store.soundsTotal == 7)

        let deleting = Task { await store.deleteSound(soundID: "old") }
        try await Fixture.wait()
        await store.searchSounds("other")
        Fixture.release(#"{"status":"ok"}"#)
        await deleting.value
        precondition(store.soundsQuery == "other" && store.soundsTotal == 7)

        func state(_ revision: Int) throws -> EngineState {
            let data = """
            {"mode":"record","scene":"","version":"1","session_dir":"","library_dir":"","selected_layer":1,
             "audio_running":true,"recording":false,"sample_rate":48000,"block_size":256,"gateway":"","engine_count":0,
             "log":[],"layers":[{"id":"a","slot":1,"state":"playing","name":"A","source_type":"recording","duration":1,
             "muted":false,"solo":false,"volume":1,"pan":0,"is_generated":false,"waveform":[],"waveform_revision":\(revision)}]}
            """
            return try JSONDecoder().decode(EngineState.self, from: Data(data.utf8))
        }
        let first = try state(1)
        store.state = first
        let fetch = Task { await store.refreshWaveforms(for: first) }
        try await Fixture.wait()
        store.state = try state(2)
        Fixture.release(#"{"target":1,"points":512,"revision":1,"duration":1,"peaks":[],"rms":[]}"#)
        await fetch.value
        precondition(store.waveforms.isEmpty && store.errorMessage == nil)
        print("Daemon replacement, reversed search and replaced waveform passed")
        if CommandLine.arguments.count == 2 {
            let file = URL(fileURLWithPath: CommandLine.arguments[1])
            let live = AppStore(client: DaemonClient(discoveryFile: file))
            await live.refreshAll()
            precondition(live.state?.scene == "first")
            try Data().write(to: file.appendingPathExtension("ready"))
            for _ in 0..<500 {
                if live.state?.scene == "after-restart" { break }
                try await Task.sleep(nanoseconds: 25_000_000)
            }
            precondition(live.state?.scene == "after-restart" && live.connectionStatus == "connected")
            try Data().write(to: file.appendingPathExtension("full"))
            for _ in 0..<80 {
                if live.meters.inputLevel == 0.375 { break }
                try await Task.sleep(nanoseconds: 25_000_000)
            }
            precondition(live.meters.inputLevel == 0.375 && live.state?.inputLevel != 0.375)
            await live.shutdown()
            print("Authenticated recovery and meter-only delivery passed")
        }
    }
}
