import Foundation

@MainActor
final class DaemonClient {
    private let session: URLSession
    private(set) var metadata: DaemonMetadata?

    private let discoveryFile: URL

    nonisolated static let healthTimeout: TimeInterval = 3
    nonisolated static let controlTimeout: TimeInterval = 15

    nonisolated static func defaultSession() -> URLSession {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = controlTimeout
        config.timeoutIntervalForResource = 30
        config.waitsForConnectivity = false
        return URLSession(configuration: config)
    }

    init(session: URLSession = DaemonClient.defaultSession(), discoveryFile: URL = DaemonClient.metadataURL) {
        self.session = session
        self.discoveryFile = discoveryFile
    }

    var isConfigured: Bool {
        metadata != nil
    }

    private(set) var connection = 0

    func invalidate() {
        connection &+= 1
        metadata = nil
    }

    func loadMetadata() throws -> DaemonMetadata {
        invalidate()
        let data = try Data(contentsOf: discoveryFile)
        let decoded = try JSONDecoder().decode(DaemonMetadata.self, from: data)
        metadata = decoded
        return decoded
    }

    nonisolated static var metadataURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/ORAM/oram-daemon.json")
    }

    /// Pure read of a daemon metadata file — no shared-state mutation, safe to
    /// call from the lifecycle path (e.g. DaemonManager.stop(client:)).
    nonisolated static func readMetadataFile(at url: URL) throws -> DaemonMetadata {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(DaemonMetadata.self, from: data)
    }

    func health() async throws -> Health {
        try await get("/health", timeout: Self.healthTimeout)
    }

    func state() async throws -> EngineState {
        try await get("/state")
    }

    func providers() async throws -> ProvidersResponse {
        try await get("/providers")
    }

    func devices() async throws -> DevicesResponse {
        try await get("/devices")
    }

    func credentialStatus() async throws -> [String: CredentialStatus] {
        try await get("/credentials/status")
    }

    func testCredential(provider: String) async throws -> CredentialTestResponse {
        try await post("/credentials/test", payload: ["provider": provider])
    }

    /// Push a provider key to the daemon's own credential store. The daemon is
    /// a separately-signed binary that cannot read the app's Keychain items, so
    /// this is how a saved key actually reaches generation.
    func setCredential(provider: String, value: String) async throws {
        try await action("/credentials/set", payload: ["provider": provider, "value": value])
    }

    /// Remove a provider key from the daemon's credential store, so a key the
    /// app reports as deleted is no longer used for generation.
    func deleteCredential(provider: String) async throws -> CredentialDeleteResponse {
        try await post("/credentials/delete", payload: ["provider": provider])
    }

    /// Ask the daemon to stop audio and exit (used when the app quits).
    func requestShutdown() async throws {
        let _: DaemonStatusResponse = try await post("/shutdown", payload: EmptyPayload())
    }

    func sounds(offset: Int = 0, limit: Int = 100, query: String = "", before: SoundRecord? = nil) async throws -> SoundsResponse {
        var components = URLComponents()
        components.path = "/library/sounds"
        components.queryItems = [
            URLQueryItem(name: "offset", value: String(offset)),
            URLQueryItem(name: "limit", value: String(limit)),
        ]
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            components.queryItems?.append(URLQueryItem(name: "q", value: trimmed))
        }
        if let before {
            components.queryItems?.append(URLQueryItem(name: "before_date", value: before.createdAt))
            components.queryItems?.append(URLQueryItem(name: "before_id", value: before.id))
        }
        // Query form decoding treats a literal + in a UTC offset as a space.
        return try await get(components.string?.replacingOccurrences(of: "+", with: "%2B") ?? "/library/sounds")
    }

    func deleteSound(soundID: String) async throws {
        try await action("/library/sounds/\(soundID)/delete", payload: EmptyPayload())
    }

    func sessions() async throws -> SessionsResponse {
        try await get("/sessions")
    }

    func openSession(name: String) async throws -> ActionResult {
        try await action("/sessions/open", payload: ["name": name])
    }

    func rescanDevices() async throws -> DevicesResponse {
        var request = try request(path: "/devices/rescan", method: "POST")
        request.httpBody = try JSONEncoder().encode(EmptyPayload())
        let (data, response) = try await send(request)
        try validate(response: response, data: data)
        return try JSONDecoder().decode(DevicesResponse.self, from: data)
    }

    func waveform(target: Int, points: Int = 512) async throws -> WaveformPeaks {
        try await get("/waveform/\(target)?points=\(points)")
    }

    func sendCommand(_ text: String, provider: String, model: String) async throws {
        let payload = ["text": text, "provider": provider, "model": model]
        try await action("/command", payload: payload)
    }

    func undo() async throws {
        try await action("/undo", payload: EmptyPayload())
    }

    func redo() async throws {
        try await action("/redo", payload: EmptyPayload())
    }

    func generate(_ payload: GeneratePayload) async throws -> GenerateResponse {
        try await post("/generate?wait=false", payload: payload)
    }

    func stableAudioRender(_ payload: StableAudioRenderPayload) async throws -> GenerateResponse {
        try await post("/stable-audio/render?wait=false", payload: payload)
    }

    func cancelGeneration(_ id: String) async throws {
        try await action("/jobs/\(id)/cancel", payload: [String: String]())
    }

    func recordStart() async throws {
        let payload = ["target": "selected"]
        try await action("/record/start", payload: payload)
    }

    func recordStop() async throws {
        try await action("/record/stop", payload: EmptyPayload())
    }

    func silence() async throws {
        try await action("/silence", payload: EmptyPayload())
    }

    func masterRecord(action: String) async throws {
        try await self.action("/master-record", payload: MasterRecordPayload(action: action))
    }

    func clearLayer(_ target: Int) async throws {
        try await action("/layer/clear", payload: TargetPayload(target: target))
    }

    func exportLayer(_ target: Int) async throws {
        try await action("/layer/export", payload: TargetPayload(target: target))
    }

    func generateFromLayer(_ target: Int, engine: String = "auto", provider: String = "") async throws {
        let payload = GenerateFromPayload(target: target, route: "hybrid", engine: engine, duration: nil, provider: provider)
        try await action("/layer/generate", payload: payload)
    }

    func setLoopRegion(layer target: Int, startPct: Double, endPct: Double, enabled: Bool) async throws {
        let payload = LoopRegionPayload(
            target: target,
            startPct: startPct,
            endPct: endPct,
            enabled: enabled
        )
        try await action("/layer/loop-region", payload: payload)
    }

    func setLoopFades(layer target: Int, fadeInPct: Double, fadeOutPct: Double) async throws {
        let payload = LoopFadePayload(
            target: target,
            fadeInPct: fadeInPct,
            fadeOutPct: fadeOutPct
        )
        try await action("/layer/loop-fades", payload: payload)
    }

    func setInpaintRegions(layer target: Int, regions: [InpaintRegionPayload]) async throws {
        let payload = InpaintRegionsPayload(target: target, regions: regions)
        try await action("/layer/inpaint-regions", payload: payload)
    }

    func setPlaybackReverse(layer target: Int, enabled: Bool?) async throws {
        let payload = PlaybackReversePayload(target: target, enabled: enabled)
        try await action("/layer/playback-reverse", payload: payload)
    }

    func setVolume(layer target: Int, volume: Double, gesture: String? = nil) async throws {
        let payload = VolumePayload(target: target, volume: volume, gesture: gesture)
        try await action("/layer/volume", payload: payload)
    }

    func setPan(layer target: Int, pan: Double) async throws {
        let payload = PanPayload(target: target, pan: pan)
        try await action("/layer/pan", payload: payload)
    }

    func resetSession() async throws {
        try await action("/reset", payload: EmptyPayload())
    }

    func setInputMode(_ mode: String) async throws {
        try await action("/input-mode", payload: InputModePayload(mode: mode))
    }

    func toggleAutoListen() async throws {
        try await action("/auto-listen", payload: EmptyPayload())
    }

    func updateSettings(
        sampleRate: Int?,
        blockSize: Int?,
        inputDevice: Int? = nil,
        outputDevice: Int? = nil,
        bitDepth: Int? = nil,
        recFormat: String? = nil
    ) async throws {
        let payload = SettingsPayload(
            inputDevice: inputDevice,
            outputDevice: outputDevice,
            sampleRate: sampleRate,
            blockSize: blockSize,
            bitDepth: bitDepth,
            recFormat: recFormat
        )
        try await action("/settings", payload: payload)
    }

    func reveal(soundID: String) async throws -> URL {
        struct Location: Decodable { let path: String }
        let location: Location = try await post("/library/reveal", payload: ["sound_id": soundID])
        guard location.path.hasPrefix("/"), FileManager.default.fileExists(atPath: location.path) else {
            throw DaemonError.refused("The sound is missing. Check the library index.")
        }
        return URL(fileURLWithPath: location.path)
    }

    func checkLibrary() async throws -> LibraryCheck {
        try await post("/library/reconcile", payload: [String: String]())
    }

    func favorite(soundID: String, favorite: Bool) async throws -> SoundRecord {
        try await post("/library/sounds/\(soundID)/favorite", payload: ["favorite": favorite])
    }

    func setTags(soundID: String, tags: [String]) async throws -> SoundRecord {
        try await post("/library/sounds/\(soundID)/tags", payload: ["tags": tags])
    }

    private func get<T: Decodable>(_ path: String, timeout: TimeInterval = DaemonClient.controlTimeout) async throws -> T {
        var request = try request(path: path, method: "GET", timeout: timeout)
        request.httpBody = nil
        let (data, response) = try await send(request)
        try validate(response: response, data: data)
        return try JSONDecoder().decode(T.self, from: data)
    }

    /// POST an action and fail with the daemon's own message when it refused.
    @discardableResult
    private func action<Payload: Encodable>(_ path: String, payload: Payload) async throws -> ActionResult {
        var request = try request(path: path, method: "POST")
        request.httpBody = try JSONEncoder().encode(payload)
        let (data, response) = try await send(request)
        try validate(response: response, data: data)
        let result = (try? JSONDecoder().decode(ActionResult.self, from: data)) ?? ActionResult(status: nil, message: nil)
        if result.status == "error" {
            throw DaemonError.refused(result.message ?? "the daemon refused the request")
        }
        return result
    }

    private func post<T: Decodable, Payload: Encodable>(_ path: String, payload: Payload) async throws -> T {
        var request = try request(path: path, method: "POST")
        request.httpBody = try JSONEncoder().encode(payload)
        let (data, response) = try await send(request)
        try validate(response: response, data: data)
        if data.isEmpty {
            guard let result = EmptyResponse() as? T else {
                throw DaemonError.invalidResponse("Expected EmptyResponse but got \(T.self)")
            }
            return result
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func send(_ request: URLRequest) async throws -> (Data, URLResponse) {
        let expected = connection
        let result = try await session.data(for: request)
        guard expected == connection else { throw CancellationError() }
        return result
    }

    private func request(path: String, method: String, timeout: TimeInterval = DaemonClient.controlTimeout) throws -> URLRequest {
        guard let metadata else {
            throw DaemonError.missingMetadata
        }
        guard let url = URL(string: path, relativeTo: metadata.baseURL) else {
            throw DaemonError.missingMetadata
        }
        var request = URLRequest(url: url, timeoutInterval: timeout)
        request.httpMethod = method
        if method == "POST" {
            request.setValue(UUID().uuidString, forHTTPHeaderField: "Idempotency-Key")
        }
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let token = metadata.auth?.token, metadata.auth?.enabled == true {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    private func validate(response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else { return }
        guard (200..<300).contains(http.statusCode) else {
            if let message = (try? JSONDecoder().decode(ActionResult.self, from: data))?.message, !message.isEmpty {
                throw DaemonError.refused(message)
            }
            let body = String(data: data, encoding: .utf8) ?? ""
            throw DaemonError.http(status: http.statusCode, body: body)
        }
    }
}

struct EmptyPayload: Encodable {}

struct EmptyResponse: Decodable {}

private struct TargetPayload: Encodable {
    let target: Int
}

private struct GenerateFromPayload: Encodable {
    let target: Int
    let route: String
    let engine: String
    let duration: Double?
    let provider: String
}

private struct MasterRecordPayload: Encodable {
    let action: String
}

private struct LoopRegionPayload: Encodable {
    let target: Int
    let startPct: Double
    let endPct: Double
    let enabled: Bool

    enum CodingKeys: String, CodingKey {
        case target
        case startPct = "start_pct"
        case endPct = "end_pct"
        case enabled
    }
}

private struct LoopFadePayload: Encodable {
    let target: Int
    let fadeInPct: Double
    let fadeOutPct: Double

    enum CodingKeys: String, CodingKey {
        case target
        case fadeInPct = "fade_in_pct"
        case fadeOutPct = "fade_out_pct"
    }
}

struct InpaintRegionPayload: Encodable {
    let startPct: Double
    let endPct: Double

    enum CodingKeys: String, CodingKey {
        case startPct = "start_pct"
        case endPct = "end_pct"
    }
}

private struct InpaintRegionsPayload: Encodable {
    let target: Int
    let regions: [InpaintRegionPayload]
}

private struct PlaybackReversePayload: Encodable {
    let target: Int
    let enabled: Bool?
}

private struct VolumePayload: Encodable {
    let target: Int
    let volume: Double
    let gesture: String?
}

private struct PanPayload: Encodable {
    let target: Int
    let pan: Double
}

private struct InputModePayload: Encodable {
    let mode: String
}

private struct SettingsPayload: Encodable {
    let inputDevice: Int?
    let outputDevice: Int?
    let sampleRate: Int?
    let blockSize: Int?
    let bitDepth: Int?
    let recFormat: String?

    enum CodingKeys: String, CodingKey {
        case inputDevice = "input_device"
        case outputDevice = "output_device"
        case sampleRate = "sample_rate"
        case blockSize = "block_size"
        case bitDepth = "bit_depth"
        case recFormat = "rec_format"
    }
}

enum DaemonError: Error, LocalizedError {
    case missingMetadata
    case http(status: Int, body: String)
    case invalidResponse(String)
    case refused(String)

    var errorDescription: String? {
        switch self {
        case let .refused(message):
            return message
        case .missingMetadata:
            return "Daemon metadata was not found."
        case let .http(status, body):
            return "HTTP \(status): \(body)"
        case let .invalidResponse(message):
            return "Invalid response: \(message)"
        }
    }
}
