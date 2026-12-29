import AppKit
import Foundation

/// Values that change on almost every state frame. Kept out of `AppStore.state`
/// so the main views only re-render when something structural changes; the
/// small views that draw meters and playheads observe this object instead.
@MainActor
final class LiveMeters: ObservableObject {
    @Published private(set) var inputLevel = 0.0
    @Published private(set) var outputLevel = 0.0
    @Published private(set) var recordingSeconds = 0.0
    @Published private(set) var masterRecordingSeconds = 0.0
    @Published private(set) var playheads: [Int: Double] = [:]

    func update(from state: EngineState) {
        let input = state.inputLevel ?? 0
        let output = state.outputLevel ?? 0
        let master = state.masterRecordingSeconds ?? 0
        var heads: [Int: Double] = [:]
        for layer in state.layers {
            heads[layer.slot] = layer.playheadPct ?? 0
        }
        update(input: input, output: output, master: master, heads: heads, take: state.recordingSeconds ?? 0)
    }

    func update(input: Double, output: Double, master: Double, heads: [Int: Double], take: Double = 0) {
        if take != recordingSeconds { recordingSeconds = take }
        // @Published fires on every assignment. Only assign real changes.
        if input != inputLevel { inputLevel = input }
        if output != outputLevel { outputLevel = output }
        if master != masterRecordingSeconds { masterRecordingSeconds = master }
        if heads != playheads { playheads = heads }
    }
}

/// The first frame, structural changes and heartbeats contain full state.
/// Older daemons always send full state and ignore the query parameter.
private struct MeterPacket: Decodable {
    struct Layer: Decodable {
        let slot: Int
        let playhead_pct: Double
    }

    let type: String
    let input_level: Double
    let output_level: Double
    let recording_seconds: Double?
    let master_recording_seconds: Double
    let layers: [Layer]
}

private enum StateFrame {
    case state(EngineState)
    case meters(MeterPacket)

    static func decode(_ data: Data) -> StateFrame? {
        let decoder = JSONDecoder()
        if let meters = try? decoder.decode(MeterPacket.self, from: data), meters.type == "meters" {
            return .meters(meters)
        }
        return (try? decoder.decode(EngineState.self, from: data)).map(StateFrame.state)
    }
}

/// Hover hint isolated in its own ObservableObject so only HintBar redraws
/// when the pointer moves across buttons.
@MainActor
final class HintState: ObservableObject {
    static let defaultHint = "hover over a button for details"
    @Published private(set) var text = HintState.defaultHint

    func set(_ value: String) {
        if text != value { text = value }
    }

    func reset() {
        set(Self.defaultHint)
    }
}

@MainActor
final class AppStore: ObservableObject {
    @Published var connectionStatus = "starting"
    @Published var health: Health?
    @Published var state: EngineState?
    @Published var providers: [ProviderEngine] = []
    @Published var devices: DevicesResponse?
    @Published var credentials: [String: CredentialStatus] = [:]
    @Published var sounds: [SoundRecord] = []
    @Published var soundsTotal = 0
    @Published var soundsQuery = ""
    @Published var sessions: [SavedSession] = []
    @Published var waveforms: [Int: WaveformPeaks] = [:]
    @Published var selectedSoundID: SoundRecord.ID?
    @Published var errorMessage: String?

    let meters = LiveMeters()
    let hint = HintState()
    let client: DaemonClient

    init(client: DaemonClient? = nil) {
        self.client = client ?? DaemonClient()
    }

    private let daemonManager = DaemonManager()
    private var retryTask: Task<Void, Never>?
    private var wsTask: URLSessionWebSocketTask?
    private var retryDelay: UInt64 = 1
    private var libraryRevision = 0
    @Published private(set) var loadingLibrary = false
    @Published private(set) var libraryNotice = ""
    private var supportsCursor = false
    private var pageEnded = false
    private var lastFrameAt: Date?
    private var waveformCacheKeys: [Int: String] = [:]
    private var waveformFetches: Set<String> = []
    private var isShuttingDown = false
    private var liveVolumeTasks: [Int: Task<Void, Never>] = [:]
    private var volumeGestures: [Int: String] = [:]
    private var pendingVolume: [Int: Double] = [:]
    private var volumeSentAt: [Int: Date] = [:]
    private var deviceWatcher: DeviceWatcher?

    static let libraryPageSize = 100
    /// the daemon sends a frame at least every 10 s even when nothing changed
    private static let frameTimeout: TimeInterval = 12
    private static let liveVolumeInterval: TimeInterval = 0.06

    var selectedSound: SoundRecord? {
        sounds.first { $0.id == selectedSoundID }
    }

    var hasMoreSounds: Bool {
        !pageEnded && sounds.count < soundsTotal
    }

    private var hasBootstrapped = false

    func bootstrap() async {
        guard !hasBootstrapped else { return }
        hasBootstrapped = true
        isShuttingDown = false
        let launch = await daemonManager.launchWithHealth(client: client)
        connectionStatus = launch.status
        if launch.status == "connected" {
            await refreshAll(preloadedHealth: launch.health)
        } else if launch.status == DaemonManager.startingStatus {
            errorMessage = nil
            scheduleReconnect()
        } else {
            // Preserve terminal launch errors instead of overwriting via refreshAll().
            errorMessage = launch.status
        }
        if deviceWatcher == nil {
            deviceWatcher = DeviceWatcher { [weak self] in
                Task { await self?.rescanDevices() }
            }
        }
    }

    func reconnect() async {
        guard !isShuttingDown else { return }
        retryTask?.cancel()
        retryTask = nil
        retryDelay = 1
        if !daemonManager.launchedDaemonIsRunning {
            let launch = await daemonManager.launchWithHealth(client: client)
            connectionStatus = launch.status
            if launch.status == "connected" {
                await refreshAll(preloadedHealth: launch.health)
                return
            }
            if launch.status == DaemonManager.startingStatus {
                errorMessage = nil
                scheduleReconnect()
                return
            }
            errorMessage = launch.status
            return
        }
        await refreshAll()
    }

    /// Full reload: at launch and when reconnecting. Actions use the targeted
    /// refreshes below instead.
    func refreshAll(preloadedHealth: Health? = nil) async {
        guard !isShuttingDown else { return }
        retryTask?.cancel()
        retryTask = nil
        wsTask?.cancel(with: .goingAway, reason: nil)
        wsTask = nil
        lastFrameAt = nil
        libraryRevision &+= 1
        waveformCacheKeys.removeAll()
        waveforms.removeAll()
        let discovery: Result<DaemonMetadata, Error>?
        if preloadedHealth != nil && client.isConfigured {
            discovery = nil
        } else {
            discovery = Result { try client.loadMetadata() }
        }
        let expected = client.connection
        do {
            if let discovery {
                _ = try discovery.get()
            }
            if let preloadedHealth {
                health = preloadedHealth
            } else {
                health = try await client.health()
            }
            let nextState = try await client.state()
            guard expected == client.connection, !isShuttingDown else { return }
            apply(state: nextState)
            connectionStatus = "connected"
            errorMessage = nil
            connectWebSocket()
            // Defer library pagination off the critical boot path.
            Task { [weak self] in
                guard let self, expected == self.client.connection, !self.isShuttingDown else { return }
                await self.refreshLibrary()
            }
            async let providersTask = try? client.providers()
            async let devicesTask = try? client.devices()
            async let credentialsTask = try? client.credentialStatus()
            async let sessionsTask = try? client.sessions()
            async let waveformsTask: Void = refreshWaveforms(for: nextState)
            let (nextProviders, nextDevices, nextCredentials, nextSessions, _) = await (
                providersTask, devicesTask, credentialsTask, sessionsTask, waveformsTask
            )
            guard expected == client.connection, !isShuttingDown else { return }
            if let nextProviders { providers = nextProviders.engines }
            if let nextDevices { devices = nextDevices }
            if let nextCredentials { credentials = nextCredentials }
            if let nextSessions { sessions = nextSessions.sessions }
        } catch {
            guard expected == client.connection, !isShuttingDown else { return }
            if daemonManager.launchedDaemonIsRunning && health == nil {
                // still installing or starting up: not an error yet
                connectionStatus = DaemonManager.startingStatus
                errorMessage = nil
            } else {
                connectionStatus = "offline"
                errorMessage = error.localizedDescription
            }
            scheduleReconnect()
        }
    }

    private func scheduleReconnect() {
        client.invalidate()
        for task in liveVolumeTasks.values { task.cancel() }
        liveVolumeTasks.removeAll()
        pendingVolume.removeAll()
        volumeGestures.removeAll()
        state = nil
        loadingLibrary = false
        libraryRevision &+= 1
        lastFrameAt = nil
        retryTask?.cancel()
        let delay = retryDelay
        retryDelay = min(delay * 2, 16)
        retryTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: delay * 1_000_000_000)
            guard !Task.isCancelled, let self else { return }
            self.retryTask = nil
            await self.refreshAll()
        }
    }

    // ── targeted refreshes ──

    /// The WebSocket already pushes every change; poll only when it is quiet.
    func refreshStateIfStale() async {
        if let lastFrameAt, Date().timeIntervalSince(lastFrameAt) < Self.frameTimeout {
            return
        }
        let last = lastFrameAt
        guard retryTask == nil, client.isConfigured else { return }
        if let next = try? await client.state(), lastFrameAt == last {
            updateLibraryIfNeeded(next)
            apply(state: next)
            await refreshWaveforms(for: next)
        }
    }

    /// Reload the first page of the library (keeps the current search).
    func refreshLibrary() async {
        libraryRevision &+= 1
        let current = libraryRevision
        let query = soundsQuery
        loadingLibrary = true
        defer { if current == libraryRevision { loadingLibrary = false } }
        do {
            let page = try await client.sounds(offset: 0, limit: Self.libraryPageSize, query: query)
            guard current == libraryRevision, query == soundsQuery else { return }
            sounds = page.sounds
            supportsCursor = page.cursor == true
            pageEnded = page.sounds.count < Self.libraryPageSize
            soundsTotal = page.total ?? page.sounds.count
            if let id = selectedSoundID, !sounds.contains(where: { $0.id == id }) { selectedSoundID = nil }
        } catch {
            if current == libraryRevision { libraryNotice = error.localizedDescription }
        }
    }

    func checkLibrary() async {
        do {
            let result = try await client.checkLibrary()
            libraryNotice = "Recovered \(result.restored.count) · \(result.issues.count) issues"
            if !result.issues.isEmpty { libraryNotice += "\n" + result.issues.joined(separator: "\n") }
            await refreshLibrary()
        } catch { libraryNotice = error.localizedDescription }
    }

    func loadMoreSounds() async {
        guard hasMoreSounds, !loadingLibrary else { return }
        let current = libraryRevision
        loadingLibrary = true
        defer { if current == libraryRevision { loadingLibrary = false } }
        let offset = sounds.count
        let query = soundsQuery
        do {
            let page = try await client.sounds(offset: offset, limit: Self.libraryPageSize, query: query,
                                               before: supportsCursor ? sounds.last : nil)
            guard current == libraryRevision, query == soundsQuery, offset == sounds.count else { return }
            let known = Set(sounds.map(\.id))
            sounds.append(contentsOf: page.sounds.filter { !known.contains($0.id) })
            pageEnded = page.sounds.count < Self.libraryPageSize
            soundsTotal = page.total ?? sounds.count
        } catch {
            guard current == libraryRevision else { return }
            errorMessage = error.localizedDescription
        }
    }

    func searchSounds(_ query: String) async {
        if query != soundsQuery {
            sounds = []
            soundsTotal = 0
            selectedSoundID = nil
        }
        soundsQuery = query
        await refreshLibrary()
    }

    func refreshSessions() async {
        if let next = try? await client.sessions() {
            sessions = next.sessions
        }
    }

    private func refreshDevices() async {
        if let next = try? await client.devices() { devices = next }
    }

    private func refreshProviders() async {
        if let next = try? await client.providers() { providers = next.engines }
        if let next = try? await client.credentialStatus() { credentials = next }
    }

    /// Run an action, show the daemon's refusal if any, then refresh what it touched.
    @discardableResult
    private func perform(
        library: Bool = false,
        sessions: Bool = false,
        _ body: () async throws -> Void
    ) async -> Bool {
        do {
            try await body()
            errorMessage = nil
            await refreshStateIfStale()
            if library { await refreshLibrary() }
            if sessions { await refreshSessions() }
            return true
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    // ── generation ──

    @discardableResult
    func generate(prompt: String, duration: Double, provider: String, model: String, tags: [String]) async -> Bool {
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        do {
            let payload = GeneratePayload(
                prompt: prompt,
                duration: duration,
                provider: provider,
                model: model,
                targetLayer: "first_empty",
                tags: tags
            )
            let response = try await client.generate(payload)
            errorMessage = nil
            handleGenerated(response)
            await refreshStateIfStale()
            return response.status == "ok"
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    @discardableResult
    func stableAudioRender(_ payload: StableAudioRenderPayload) async -> Bool {
        guard !payload.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        do {
            let response = try await client.stableAudioRender(payload)
            errorMessage = nil
            handleGenerated(response)
            await refreshStateIfStale()
            return response.status == "ok"
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    private func handleGenerated(_ response: GenerateResponse) {
        if response.status != "ok" {
            errorMessage = response.message ?? "generation failed"
        }
        if let sound = response.sound {
            selectedSoundID = sound.id
        }
    }

    func generateFromLayer(_ target: Int, engine: String = "auto", provider: String = "") async {
        await perform { try await client.generateFromLayer(target, engine: engine, provider: provider) }
    }

    // ── transport and commands ──

    enum TransportFastPath: Equatable {
        case stop
        case silence
    }

    static func transportFastPath(_ text: String) -> TransportFastPath? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let stripped = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: ".!?"))
        let normalized = stripped.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        switch normalized {
        case "stop", "stop it", "stop that", "stop the take", "stop recording", "stop overdub":
            return .stop
        case "kill", "kill audio", "kill sound", "kill sounds", "kill all",
             "silence", "silence audio", "silence sound", "silence sounds", "silence all",
             "stop all", "stop all audio", "stop all sound", "stop all sounds", "stop all all":
            return .silence
        default:
            return nil
        }
    }

    static func commandMutatesSessions(_ text: String) -> Bool {
        let normalized = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        if normalized.isEmpty { return false }
        return normalized.contains("session")
            || normalized == "save"
            || normalized.hasPrefix("save ")
    }

    func startRecording() async {
        await perform { try await client.recordStart() }
    }

    func stopRecording() async {
        await perform { try await client.recordStop() }
    }

    func silence() async {
        await perform { try await client.silence() }
    }

    func toggleMasterRecording() async {
        let action = state?.masterRecording == true ? "stop" : "start"
        await perform { try await client.masterRecord(action: action) }
    }

    @discardableResult
    func sendCommand(_ text: String, provider: String = "", model: String = "auto") async -> Bool {
        switch Self.transportFastPath(text) {
        case .stop:
            return await perform { try await client.recordStop() }
        case .silence:
            return await perform { try await client.silence() }
        case nil:
            return await perform(sessions: Self.commandMutatesSessions(text)) {
                try await client.sendCommand(text, provider: provider, model: model)
            }
        }
    }

    func undo() async {
        await perform { try await client.undo() }
    }

    func redo() async {
        await perform { try await client.redo() }
    }

    func resetSession() async {
        await perform { try await client.resetSession() }
    }

    // ── layers ──

    func clearLayer(_ target: Int) async {
        await perform { try await client.clearLayer(target) }
    }

    func exportLayer(_ target: Int) async {
        await perform { try await client.exportLayer(target) }
    }

    func setLoopRegion(layer target: Int, startPct: Double, endPct: Double, enabled: Bool) async {
        await perform {
            try await client.setLoopRegion(layer: target, startPct: startPct, endPct: endPct, enabled: enabled)
        }
    }

    func setPan(layer target: Int, pan: Double) async {
        await perform { try await client.setPan(layer: target, pan: pan) }
    }

    func setLoopFades(layer target: Int, fadeInPct: Double, fadeOutPct: Double) async {
        await perform { try await client.setLoopFades(layer: target, fadeInPct: fadeInPct, fadeOutPct: fadeOutPct) }
    }

    func setInpaintRegions(layer target: Int, regions: [InpaintRegionPayload]) async {
        await perform { try await client.setInpaintRegions(layer: target, regions: regions) }
    }

    func togglePlaybackReverse(layer target: Int, enabled: Bool? = nil) async {
        await perform { try await client.setPlaybackReverse(layer: target, enabled: enabled) }
    }

    /// While a fader moves: send at most one update per interval per layer.
    /// The daemon folds a whole drag into one undo step.
    func setVolumeLive(layer target: Int, volume: Double) {
        let gesture = volumeGestures[target] ?? UUID().uuidString
        volumeGestures[target] = gesture
        pendingVolume[target] = volume
        guard liveVolumeTasks[target] == nil else { return }
        let elapsed = Date().timeIntervalSince(volumeSentAt[target] ?? .distantPast)
        let wait = max(0, Self.liveVolumeInterval - elapsed)
        liveVolumeTasks[target] = Task { [weak self] in
            if wait > 0 {
                try? await Task.sleep(nanoseconds: UInt64(wait * 1_000_000_000))
            }
            guard let self else { return }
            if let value = self.pendingVolume.removeValue(forKey: target) {
                self.volumeSentAt[target] = Date()
                try? await self.client.setVolume(layer: target, volume: value, gesture: gesture)
            }
            self.liveVolumeTasks[target] = nil
            if let next = self.pendingVolume[target] {
                self.setVolumeLive(layer: target, volume: next)
            }
        }
    }

    /// The fader was released: send the final value after any update in flight.
    func setVolume(layer target: Int, volume: Double) async {
        let gesture = volumeGestures.removeValue(forKey: target) ?? UUID().uuidString
        pendingVolume[target] = nil
        if let inFlight = liveVolumeTasks[target] {
            await inFlight.value
        }
        volumeSentAt[target] = Date()
        await perform { try await client.setVolume(layer: target, volume: volume, gesture: gesture) }
    }

    // ── sessions ──

    /// Replace the layers with a saved session (undoable in the daemon).
    func openSession(_ name: String) async {
        await perform { _ = try await client.openSession(name: name) }
    }

    // ── settings ──

    func shutdown() async {
        guard !isShuttingDown else { return }
        isShuttingDown = true
        deviceWatcher = nil
        retryTask?.cancel()
        retryTask = nil
        libraryRevision &+= 1
        wsTask?.cancel(with: .goingAway, reason: nil)
        wsTask = nil
        // stop the daemon this app launched so loops and the microphone stop
        // with the app (a daemon started from a terminal is left running)
        await daemonManager.stop(client: client)
        connectionStatus = "stopped"
    }

    func cycleInputMode() async {
        let current = modeKey
        let next = current == "prompt" ? "audio" : (current == "audio" ? "listen" : "prompt")
        await perform { try await client.setInputMode(next) }
    }

    func toggleAutoListen() async {
        await perform { try await client.toggleAutoListen() }
    }

    func updateAudioSettings(
        sampleRate: Int?,
        blockSize: Int?,
        inputDevice: Int? = nil,
        outputDevice: Int? = nil,
        bitDepth: Int? = nil,
        recFormat: String? = nil
    ) async {
        await perform {
            try await client.updateSettings(
                sampleRate: sampleRate,
                blockSize: blockSize,
                inputDevice: inputDevice,
                outputDevice: outputDevice,
                bitDepth: bitDepth,
                recFormat: recFormat
            )
        }
        await refreshDevices()
    }

    /// Re-read the audio hardware after a device was plugged in or out.
    func rescanDevices() async {
        guard !isShuttingDown, client.isConfigured else { return }
        do {
            devices = try await client.rescanDevices()
            await refreshStateIfStale()
        } catch DaemonError.refused(let message) {
            // busy recording: keep the current devices; the user can rescan later
            errorMessage = message
            await refreshDevices()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // ── credentials ──

    func testCredential(provider: String) async -> String {
        do {
            let response = try await client.testCredential(provider: provider)
            await refreshProviders()
            return response.status
        } catch {
            errorMessage = error.localizedDescription
            return "failed"
        }
    }

    /// Push a provider key to the daemon so generation can actually use it
    /// (the app's Keychain is not readable by the separately-signed daemon).
    func pushCredential(provider: String, value: String) async -> Bool {
        do {
            try await client.setCredential(provider: provider, value: value)
            await refreshProviders()
            return true
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    /// Remove a provider key from the daemon. Returns nil on success, or a
    /// user-facing reason the daemon still holds the key.
    func removeCredential(provider: String) async -> String? {
        do {
            let response = try await client.deleteCredential(provider: provider)
            await refreshProviders()
            if response.status != "ok" {
                return response.message ?? "the daemon could not delete the key"
            }
            if response.configured == true {
                return "the key is still set in the daemon's environment"
            }
            return nil
        } catch {
            errorMessage = error.localizedDescription
            return error.localizedDescription
        }
    }

    var modeKey: String {
        if state?.autoListen == true {
            return "listen"
        }
        return state?.inputMode == "audio" ? "audio" : "prompt"
    }

    // ── library ──

    func revealSelectedSound() async {
        guard let selectedSoundID else { return }
        do {
            let url = try await client.reveal(soundID: selectedSoundID)
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func toggleFavorite(soundID: String) async {
        guard let sound = sounds.first(where: { $0.id == soundID }) else { return }
        do {
            let updated = try await client.favorite(soundID: soundID, favorite: !sound.favorite)
            if let index = sounds.firstIndex(where: { $0.id == soundID }) {
                sounds[index] = updated
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func deleteSound(soundID: String) async {
        do {
            try await client.deleteSound(soundID: soundID)
            if selectedSoundID == soundID { selectedSoundID = nil }
            // The active search may have changed while the delete was in flight.
            await refreshLibrary()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    // ── live state ──

    func apply(state next: EngineState) {
        meters.update(from: next)
        if state != next {
            state = next
        }
    }

    func connectWebSocket() {
        guard let metadata = client.metadata else { return }
        wsTask?.cancel(with: .goingAway, reason: nil)
        var components = URLComponents()
        components.scheme = "ws"
        components.host = metadata.host
        components.port = metadata.port
        components.path = "/ws"
        components.queryItems = [URLQueryItem(name: "meters", value: "1")]
        if let token = metadata.auth?.token, metadata.auth?.enabled == true {
            components.queryItems?.append(URLQueryItem(name: "token", value: token))
        }
        guard let url = components.url else { return }
        let task = URLSession.shared.webSocketTask(with: url)
        wsTask = task
        task.resume()
        receiveWSMessage(task)
    }

    private func receiveWSMessage(_ task: URLSessionWebSocketTask) {
        task.receive { [weak self] result in
            // decode on URLSession's queue, not the main actor
            let frame: StateFrame?
            let failed: Bool
            switch result {
            case .success(.string(let text)):
                frame = text.data(using: .utf8).flatMap(StateFrame.decode)
                failed = false
            case .success(.data(let data)):
                frame = StateFrame.decode(data)
                failed = false
            case .success:
                frame = nil
                failed = false
            case .failure:
                frame = nil
                failed = true
            }
            Task { @MainActor in
                guard let self, !self.isShuttingDown, self.wsTask === task else { return }
                if failed {
                    self.wsTask = nil
                    self.connectionStatus = "reconnecting"
                    self.scheduleReconnect()
                    return
                }
                // keep receiving while this frame's waveforms load
                self.receiveWSMessage(task)
                if let frame {
                    self.receive(frame)
                }
            }
        }
    }

    func cancelGeneration(_ id: String) async {
        await perform { try await client.cancelGeneration(id) }
    }

    private func updateLibraryIfNeeded(_ next: EngineState) {
        guard let old = state?.generationRevision, next.generationRevision != old else { return }
        Task { await self.refreshLibrary() }
    }

    private func receive(_ frame: StateFrame) {
        retryDelay = 1
        lastFrameAt = Date()
        switch frame {
        case .state(let next):
            updateLibraryIfNeeded(next)
            apply(state: next)
            Task { await self.refreshWaveforms(for: next) }
        case .meters(let packet):
            var heads: [Int: Double] = [:]
            for layer in packet.layers { heads[layer.slot] = layer.playhead_pct }
            meters.update(input: packet.input_level, output: packet.output_level,
                          master: packet.master_recording_seconds, heads: heads, take: packet.recording_seconds ?? 0)
        }
    }

    func refreshWaveforms(for state: EngineState) async {
        let connection = client.connection
        guard self.state?.layers.map(\.waveformRevision) == state.layers.map(\.waveformRevision),
              self.state?.layers.map(\.id) == state.layers.map(\.id) else { return }
        let activeSlots = Set(state.layers.filter { $0.state != "empty" }.map(\.slot))
        for slot in Array(waveforms.keys) where !activeSlots.contains(slot) {
            waveforms.removeValue(forKey: slot)
            waveformCacheKeys.removeValue(forKey: slot)
        }

        struct PendingWaveform {
            let slot: Int
            let layerID: String
            let revision: Int
            let key: String
        }

        var pending: [PendingWaveform] = []
        for layer in state.layers where layer.state != "empty" {
            let revision = layer.waveformRevision ?? 0
            let key = "\(connection):\(layer.slot):\(layer.id):\(revision):512"
            if waveformCacheKeys[layer.slot] == key || waveformFetches.contains(key) {
                continue
            }
            waveformFetches.insert(key)
            pending.append(PendingWaveform(slot: layer.slot, layerID: layer.id, revision: revision, key: key))
        }
        guard !pending.isEmpty else { return }

        await withTaskGroup(of: (PendingWaveform, Result<WaveformPeaks, Error>).self) { group in
            for item in pending {
                group.addTask { [client] in
                    do {
                        let peaks = try await client.waveform(target: item.slot, points: 512)
                        return (item, .success(peaks))
                    } catch {
                        return (item, .failure(error))
                    }
                }
            }
            for await (item, result) in group {
                waveformFetches.remove(item.key)
                guard connection == client.connection else { continue }
                switch result {
                case .success(let waveform):
                    if waveform.revision == item.revision,
                       let latest = self.state?.layers.first(where: { $0.slot == item.slot }),
                       latest.id == item.layerID,
                       latest.state != "empty",
                       (latest.waveformRevision ?? 0) == item.revision {
                        waveforms[item.slot] = waveform
                        waveformCacheKeys[item.slot] = item.key
                    }
                case .failure(let error):
                    errorMessage = error.localizedDescription
                }
            }
        }
    }
}
