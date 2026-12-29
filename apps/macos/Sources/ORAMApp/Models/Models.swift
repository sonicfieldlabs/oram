import Foundation

struct DaemonAuth: Codable {
    let enabled: Bool
    let token: String?
    let source: String?
}

struct DaemonMetadata: Codable {
    let pid: Int
    let host: String
    let port: Int
    let startedAt: String
    let version: String
    let authTokenConfigured: Bool
    let metadataPath: String
    let projectPath: String?
    let auth: DaemonAuth?

    enum CodingKeys: String, CodingKey {
        case pid
        case host
        case port
        case startedAt = "started_at"
        case version
        case authTokenConfigured = "auth_token_configured"
        case metadataPath = "metadata_path"
        case projectPath = "project_path"
        case auth
    }

    var baseURL: URL {
        guard let url = URL(string: "http://\(host):\(port)") else {
            // Fallback to localhost when host string produces an invalid URL
            return URL(string: "http://127.0.0.1:\(port)")!
        }
        return url
    }
}

struct Health: Decodable {
    let status: String
    let version: String
    let audioRunning: Bool

    enum CodingKeys: String, CodingKey {
        case status
        case version
        case audioRunning = "audio_running"
    }
}

struct MasterWriterState: Decodable, Equatable {
    let finishing: Bool?
    let path: String?
    let error: String
    let droppedFrames: Int
    let partialPath: String

    enum CodingKeys: String, CodingKey {
        case finishing, path, error
        case droppedFrames = "dropped_frames"
        case partialPath = "partial_path"
    }
}

struct GenerationJob: Decodable, Identifiable, Equatable {
    let id: String
    let state: String
    let message: String
    let terminal: Bool
    let detached: Bool?
    let source: Int?
    let target: Int?
    let providerState: String

    enum CodingKeys: String, CodingKey {
        case id = "job_id", state, message, terminal, source, target, detached
        case providerState = "provider_state"
    }
}

struct LogEvent: Decodable, Identifiable, Equatable {
    let id: String
    let message: String
    let time: Double?
}

struct EngineState: Decodable, Equatable {
    static func == (lhs: EngineState, rhs: EngineState) -> Bool {
        // Structural equality: intentionally excludes volatile meter/clock fields
        // (inputLevel, outputLevel, recordingSeconds, masterRecordingSeconds)
        // which are routed through LiveMeters.
        lhs.logEvents == rhs.logEvents
            && lhs.recordingFinishing == rhs.recordingFinishing
            && lhs.inputAvailable == rhs.inputAvailable
            && lhs.jobs == rhs.jobs
            && lhs.generationRevision == rhs.generationRevision
            && lhs.version == rhs.version
            && lhs.mode == rhs.mode
            && lhs.scene == rhs.scene
            && lhs.sampleRate == rhs.sampleRate
            && lhs.blockSize == rhs.blockSize
            && lhs.sessionDir == rhs.sessionDir
            && lhs.libraryDir == rhs.libraryDir
            && lhs.selectedLayer == rhs.selectedLayer
            && lhs.audioRunning == rhs.audioRunning
            && lhs.recording == rhs.recording
            && lhs.masterRecording == rhs.masterRecording
            && lhs.masterWriter == rhs.masterWriter
            && lhs.captureError == rhs.captureError
            && lhs.inputMode == rhs.inputMode
            && lhs.autoListen == rhs.autoListen
            && lhs.gateway == rhs.gateway
            && lhs.engineCount == rhs.engineCount
            && lhs.canUndo == rhs.canUndo
            && lhs.canRedo == rhs.canRedo
            && lhs.undoLabel == rhs.undoLabel
            && lhs.redoLabel == rhs.redoLabel
            && lhs.layers == rhs.layers
            && lhs.log == rhs.log
    }
    var logEvents: [LogEvent]? = nil
    var recordingSeconds: Double? = nil
    var recordingFinishing: Bool? = nil
    var inputAvailable: Bool? = nil
    let jobs: [GenerationJob]?
    let generationRevision: Int?
    let version: String
    let mode: String
    let scene: String
    let sampleRate: Int
    let blockSize: Int
    let sessionDir: String
    let libraryDir: String
    let selectedLayer: Int
    let audioRunning: Bool
    let recording: Bool
    let masterRecording: Bool?
    let masterRecordingSeconds: Double?
    let masterWriter: MasterWriterState?
    let captureError: String?

    var captureWarning: String? {
        if let writer = masterWriter {
            if !writer.error.isEmpty {
                return writer.partialPath.isEmpty ? writer.error : writer.error + " · " + writer.partialPath
            }
            if writer.finishing == true { return "saving master recording…" }
            if writer.droppedFrames > 0 {
                return String(writer.droppedFrames) + " missing master frames"
            }
        }
        return captureError?.isEmpty == false ? captureError : nil
    }

    let inputLevel: Double?
    let outputLevel: Double?
    let inputMode: String?
    let autoListen: Bool?
    let gateway: String
    let engineCount: Int
    let canUndo: Bool?
    let canRedo: Bool?
    let undoLabel: String?
    let redoLabel: String?
    let layers: [LayerState]
    let log: [String]

    enum CodingKeys: String, CodingKey {
        case version
        case mode
        case scene, jobs
        case generationRevision = "generation_revision"
        case sampleRate = "sample_rate"
        case blockSize = "block_size"
        case sessionDir = "session_dir"
        case libraryDir = "library_dir"
        case selectedLayer = "selected_layer"
        case audioRunning = "audio_running"
        case recording
        case recordingSeconds = "recording_seconds"
        case recordingFinishing = "recording_finishing"
        case inputAvailable = "input_available"
        case logEvents = "log_events"
        case masterRecording = "master_recording"
        case masterRecordingSeconds = "master_recording_seconds"
        case masterWriter = "master_writer"
        case captureError = "capture_error"
        case inputLevel = "input_level"
        case outputLevel = "output_level"
        case inputMode = "input_mode"
        case autoListen = "auto_listen"
        case gateway
        case engineCount = "engine_count"
        case canUndo = "can_undo"
        case canRedo = "can_redo"
        case undoLabel = "undo_label"
        case redoLabel = "redo_label"
        case layers
        case log
    }
}

struct LayerInpaintRegion: Decodable, Equatable {
    let startPct: Double
    let endPct: Double
    let startSeconds: Double?
    let endSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case startPct = "start_pct"
        case endPct = "end_pct"
        case startSeconds = "start_seconds"
        case endSeconds = "end_seconds"
    }
}

struct LayerState: Decodable, Identifiable, Equatable {
    static func == (lhs: LayerState, rhs: LayerState) -> Bool {
        // Structural equality: intentionally excludes volatile playheadPct
        // which is routed through LiveMeters.
        lhs.id == rhs.id
            && lhs.slot == rhs.slot
            && lhs.name == rhs.name
            && lhs.state == rhs.state
            && lhs.sourceType == rhs.sourceType
            && lhs.layerMode == rhs.layerMode
            && lhs.oneShot == rhs.oneShot
            && lhs.playbackEnded == rhs.playbackEnded
            && lhs.duration == rhs.duration
            && lhs.muted == rhs.muted
            && lhs.solo == rhs.solo
            && lhs.volume == rhs.volume
            && lhs.pan == rhs.pan
            && lhs.playbackReverse == rhs.playbackReverse
            && lhs.effects == rhs.effects
            && lhs.isGenerated == rhs.isGenerated
            && lhs.generationPrompt == rhs.generationPrompt
            && lhs.parentLayerID == rhs.parentLayerID
            && lhs.generationDepth == rhs.generationDepth
            && lhs.listeningRoute == rhs.listeningRoute
            && lhs.generationEngine == rhs.generationEngine
            && lhs.waveformRevision == rhs.waveformRevision
            && (lhs.waveformRevision != nil || lhs.waveform == rhs.waveform)
            && lhs.loopEnabled == rhs.loopEnabled
            && lhs.loopStartPct == rhs.loopStartPct
            && lhs.loopEndPct == rhs.loopEndPct
            && lhs.loopStartSeconds == rhs.loopStartSeconds
            && lhs.loopEndSeconds == rhs.loopEndSeconds
            && lhs.loopFadeInPct == rhs.loopFadeInPct
            && lhs.loopFadeOutPct == rhs.loopFadeOutPct
            && lhs.loopFadeInLoopPct == rhs.loopFadeInLoopPct
            && lhs.loopFadeOutLoopPct == rhs.loopFadeOutLoopPct
            && lhs.loopFadeInSeconds == rhs.loopFadeInSeconds
            && lhs.loopFadeOutSeconds == rhs.loopFadeOutSeconds
            && lhs.inpaintRegions == rhs.inpaintRegions
    }
    var oneShot: Bool? = nil
    var playbackEnded: Bool? = nil
    let id: String
    let slot: Int
    let name: String
    let state: String
    let sourceType: String
    let layerMode: String?
    let duration: Double
    let muted: Bool
    let solo: Bool
    let volume: Double
    let pan: Double
    let playbackReverse: Bool?
    let effects: [String]?
    let isGenerated: Bool
    let generationPrompt: String?
    let parentLayerID: String?
    let generationDepth: Int?
    let listeningRoute: String?
    let generationEngine: String?
    let waveform: [Double]
    let waveformRevision: Int?
    let playheadPct: Double?
    let loopEnabled: Bool?
    let loopStartPct: Double?
    let loopEndPct: Double?
    let loopStartSeconds: Double?
    let loopEndSeconds: Double?
    let loopFadeInPct: Double?
    let loopFadeOutPct: Double?
    let loopFadeInLoopPct: Double?
    let loopFadeOutLoopPct: Double?
    let loopFadeInSeconds: Double?
    let loopFadeOutSeconds: Double?
    let inpaintRegions: [LayerInpaintRegion]?

    enum CodingKeys: String, CodingKey {
        case id
        case slot
        case name
        case state
        case sourceType = "source_type"
        case layerMode = "layer_mode"
        case oneShot = "one_shot"
        case playbackEnded = "playback_ended"
        case duration
        case muted
        case solo
        case volume
        case pan
        case playbackReverse = "playback_reverse"
        case effects
        case isGenerated = "is_generated"
        case generationPrompt = "generation_prompt"
        case parentLayerID = "parent_layer_id"
        case generationDepth = "generation_depth"
        case listeningRoute = "listening_route"
        case generationEngine = "generation_engine"
        case waveform
        case waveformRevision = "waveform_revision"
        case playheadPct = "playhead_pct"
        case loopEnabled = "loop_enabled"
        case loopStartPct = "loop_start_pct"
        case loopEndPct = "loop_end_pct"
        case loopStartSeconds = "loop_start_seconds"
        case loopEndSeconds = "loop_end_seconds"
        case loopFadeInPct = "loop_fade_in_pct"
        case loopFadeOutPct = "loop_fade_out_pct"
        case loopFadeInLoopPct = "loop_fade_in_loop_pct"
        case loopFadeOutLoopPct = "loop_fade_out_loop_pct"
        case loopFadeInSeconds = "loop_fade_in_seconds"
        case loopFadeOutSeconds = "loop_fade_out_seconds"
        case inpaintRegions = "inpaint_regions"
    }
}

extension LayerState {
    static let placeholderLayers: [LayerState] = (1...4).map { placeholder(slot: $0) }

    static func placeholder(slot: Int) -> LayerState {
        LayerState(
            id: "placeholder-\(slot)",
            slot: slot,
            name: "Layer \(slot)",
            state: "empty",
            sourceType: "empty",
            layerMode: nil,
            duration: 0,
            muted: false,
            solo: false,
            volume: 1,
            pan: 0,
            playbackReverse: false,
            effects: [],
            isGenerated: false,
            generationPrompt: nil,
            parentLayerID: nil,
            generationDepth: nil,
            listeningRoute: nil,
            generationEngine: nil,
            waveform: Array(repeating: 0, count: 64),
            waveformRevision: 0,
            playheadPct: 0,
            loopEnabled: false,
            loopStartPct: 0,
            loopEndPct: 100,
            loopStartSeconds: 0,
            loopEndSeconds: 0,
            loopFadeInPct: 0,
            loopFadeOutPct: 0,
            loopFadeInLoopPct: 0,
            loopFadeOutLoopPct: 0,
            loopFadeInSeconds: 0,
            loopFadeOutSeconds: 0,
            inpaintRegions: []
        )
    }
}

struct WaveformPeaks: Decodable {
    let target: Int
    let points: Int
    let revision: Int
    let duration: Double
    let peaks: [[Double]]
    let rms: [Double]
}

struct CredentialStatus: Decodable {
    let configured: Bool
    let source: String
    let lastTestStatus: String

    enum CodingKeys: String, CodingKey {
        case configured
        case source
        case lastTestStatus = "last_test_status"
    }
}

struct CredentialTestResponse: Decodable {
    let provider: String
    let configured: Bool
    let status: String
    let message: String?
}

struct CredentialDeleteResponse: Decodable {
    let status: String
    let provider: String
    let configured: Bool?
    let message: String?
}

struct DaemonStatusResponse: Decodable {
    let status: String
}

struct ProviderEngine: Decodable, Identifiable {
    let id: String
    let provider: String
    let label: String
    let mode: String
    let requiresAPIKey: Bool
    let available: Bool
    let capabilities: [String]
    let maxDuration: Double

    enum CodingKeys: String, CodingKey {
        case id
        case provider
        case label
        case mode
        case requiresAPIKey = "requires_api_key"
        case available
        case capabilities
        case maxDuration = "max_duration"
    }
}

struct ProvidersResponse: Decodable {
    let engines: [ProviderEngine]
    let available: Int
}

struct AudioDevice: Decodable, Identifiable {
    let id: Int
    let name: String
    let maxInputChannels: Int
    let maxOutputChannels: Int
    let defaultSamplerate: Double
    let isInput: Bool
    let isOutput: Bool

    enum CodingKeys: String, CodingKey {
        case id
        case name
        case maxInputChannels = "max_input_channels"
        case maxOutputChannels = "max_output_channels"
        case defaultSamplerate = "default_samplerate"
        case isInput = "is_input"
        case isOutput = "is_output"
    }
}

struct DevicesResponse: Decodable {
    let devices: [AudioDevice]
    let defaultInput: Int
    let defaultOutput: Int
    let currentInput: Int?
    let currentOutput: Int?
    let currentSampleRate: Int
    let currentFormat: String
    let currentBitDepth: Int

    enum CodingKeys: String, CodingKey {
        case devices
        case defaultInput = "default_input"
        case defaultOutput = "default_output"
        case currentInput = "current_input"
        case currentOutput = "current_output"
        case currentSampleRate = "current_sample_rate"
        case currentFormat = "current_format"
        case currentBitDepth = "current_bit_depth"
    }
}

struct SoundRecord: Decodable, Identifiable {
    let id: String
    let createdAt: String
    let provider: String
    let model: String
    let prompt: String
    let durationSeconds: Double
    let sampleRate: Int
    let format: String
    let source: String
    let tags: [String]
    let sessionID: String?
    let favorite: Bool
    let path: String

    enum CodingKeys: String, CodingKey {
        case id
        case createdAt = "created_at"
        case provider
        case model
        case prompt
        case durationSeconds = "duration_seconds"
        case sampleRate = "sample_rate"
        case format
        case source
        case tags
        case sessionID = "session_id"
        case favorite
        case path
    }
}

struct LibraryCheck: Decodable {
    let restored: [String]
    let issues: [String]
    let trash: String
}

struct SoundsResponse: Decodable {
    let cursor: Bool?
    let sounds: [SoundRecord]
    /// matching sounds in the whole library (older daemons omit it)
    let total: Int?
    let offset: Int?
}

/// `{status, message}` reply of an action endpoint; anything else is ignored.
struct ActionResult: Decodable {
    let status: String?
    let message: String?
}

struct SavedSession: Decodable, Identifiable, Hashable {
    let name: String
    let scene: String
    let date: String
    let layers: Int
    let durationSeconds: Double

    var id: String { name }

    enum CodingKeys: String, CodingKey {
        case name
        case scene
        case date
        case layers
        case durationSeconds = "duration_seconds"
    }
}

struct SessionsResponse: Decodable {
    let sessions: [SavedSession]
}

struct GeneratePayload: Encodable {
    let prompt: String
    let duration: Double
    let provider: String
    let model: String
    let targetLayer: String
    let tags: [String]

    enum CodingKeys: String, CodingKey {
        case prompt
        case duration
        case provider
        case model
        case targetLayer = "target_layer"
        case tags
    }
}

struct StableAudioLoraPayload: Encodable {
    let name: String
    let path: String
    let strength: Double
    let interval: [Double]?
}

struct StableAudioRenderPayload: Encodable {
    let prompt: String
    let mode: String
    let duration: Double
    let provider: String
    let model: String
    let decoder: String
    let localProvider: String
    let localModel: String
    let serviceURL: String
    let chunkedDecode: Bool?
    let sourceLayer: Int?
    let targetLayer: String?
    let assignLayer: Bool
    let tags: [String]
    let negativePrompt: String
    let seed: Int?
    let steps: Int
    let cfgScale: Double
    let noiseDepth: Double?
    let inpaintStart: Double?
    let inpaintEnd: Double?
    let variationCount: Int
    let loraStack: [StableAudioLoraPayload]
    let loraAPath: String
    let loraAStrength: Double
    let loraBPath: String
    let loraBStrength: Double
    let loraIntervalMin: Double
    let loraIntervalMax: Double

    enum CodingKeys: String, CodingKey {
        case prompt
        case mode
        case duration
        case provider
        case model
        case decoder
        case localProvider = "local_provider"
        case localModel = "local_model"
        case serviceURL = "service_url"
        case chunkedDecode = "chunked_decode"
        case sourceLayer = "source_layer"
        case targetLayer = "target_layer"
        case assignLayer = "assign_layer"
        case tags
        case negativePrompt = "negative_prompt"
        case seed
        case steps
        case cfgScale = "cfg_scale"
        case noiseDepth = "noise_depth"
        case inpaintStart = "inpaint_start"
        case inpaintEnd = "inpaint_end"
        case variationCount = "variation_count"
        case loraStack = "lora_stack"
        case loraAPath = "lora_a_path"
        case loraAStrength = "lora_a_strength"
        case loraBPath = "lora_b_path"
        case loraBStrength = "lora_b_strength"
        case loraIntervalMin = "lora_interval_min"
        case loraIntervalMax = "lora_interval_max"
    }
}

struct GenerateResponse: Decodable {
    let status: String
    let sound: SoundRecord?
    let layer: Int?
    let message: String?
}
