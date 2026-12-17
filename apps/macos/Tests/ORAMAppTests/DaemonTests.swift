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
