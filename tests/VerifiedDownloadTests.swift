import CryptoKit
import Foundation

@main
struct VerifiedDownloadTests {
    static func main() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: root) }
        let name = "ORAM-arm64.app.zip"
        let previous = root.appendingPathComponent(name)
        let download = root.appendingPathComponent("transfer")
        let old = Data("old release".utf8)
        let new = Data(repeating: 7, count: (1 << 20) + 17)
        try old.write(to: previous)
        try new.write(to: download)
        let digest = SHA256.hash(data: new).map { String(format: "%02x", $0) }.joined()
        let parsed = try VerifiedDownload.expectedDigest(for: name, manifest: Data("\(digest)  \(name)\n".utf8))
        precondition(parsed == digest)
        let duplicate = Data("\(digest)  \(name)\n\(digest)  ./\(name)\n".utf8)
        precondition((try? VerifiedDownload.expectedDigest(for: name, manifest: duplicate)) == nil)
        let part = root.appendingPathComponent("interrupted")
        try new.prefix(300).write(to: part)
        precondition((try? VerifiedDownload.publish(part, name: name, digest: digest, in: root)) == nil)
        try Data().write(to: part)
        let emptyHash = SHA256.hash(data: Data()).map { String(format: "%02x", $0) }.joined()
        precondition((try? VerifiedDownload.publish(part, name: name, digest: emptyHash, in: root)) == nil)
        try fm.removeItem(at: part)
        let response = HTTPURLResponse(url: download, statusCode: 404, httpVersion: nil, headerFields: nil)!
        precondition((try? VerifiedDownload.checkResponse(response)) == nil)
        precondition((try? VerifiedDownload.expectedDigest(for: name, manifest: Data())) == nil)
        precondition((try? VerifiedDownload.publish(download, name: name, digest: "bad", in: root)) == nil)
        precondition((try? VerifiedDownload.publish(root.appendingPathComponent("missing"), name: name, digest: digest, in: root)) == nil)
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try VerifiedDownload.publish(download, name: name, digest: digest, in: root)
        }
        do {
            _ = try await cancelled.value
            fatalError("cancelled transfer published")
        } catch is CancellationError {}
        let files = try fm.contentsOfDirectory(atPath: root.path)
        precondition(Set(files) == [name, "transfer"])
        let saved = try VerifiedDownload.publish(download, name: name, digest: digest, in: root)
        precondition(saved.lastPathComponent == "ORAM-arm64 (2).app.zip")
        let original = try Data(contentsOf: previous)
        let published = try Data(contentsOf: saved)
        precondition(original == old && published == new)
        let simultaneous = try await withThrowingTaskGroup(of: URL.self) { group in
            for _ in 0..<4 {
                group.addTask { try VerifiedDownload.publish(download, name: name, digest: digest, in: root) }
            }
            var names = Set<String>()
            for try await file in group { names.insert(file.lastPathComponent) }
            return names
        }
        precondition(simultaneous.count == 4 && !simultaneous.contains(name))
        let unchanged = try Data(contentsOf: previous)
        precondition(unchanged == old)
        if CommandLine.arguments.count == 2, let server = URL(string: CommandLine.arguments[1]) {
            let manifest = server.appendingPathComponent("SHA256SUMS")
            let before = try Set(fm.contentsOfDirectory(atPath: root.path))
            for invalid in ["partial", "missing"] {
                let url = server.appendingPathComponent(invalid)
                let rejected = try? await VerifiedDownload.save(name: name, from: url, manifestURL: manifest, in: root)
                precondition(rejected == nil)
            }
            let after = try Set(fm.contentsOfDirectory(atPath: root.path))
            precondition(before == after)
            let verified = try await VerifiedDownload.save(
                name: name, from: server.appendingPathComponent("release"), manifestURL: manifest, in: root
            )
            let received = try Data(contentsOf: verified)
            let prior = try Data(contentsOf: previous)
            precondition(received == new && prior == old && verified != previous)
        }
        print("Verified download checks passed")
    }
}
