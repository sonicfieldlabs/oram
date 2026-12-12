import CryptoKit
import Darwin
import Foundation

/// All file I/O and hashing run away from the UI actor.
enum VerifiedDownload {
    static func save(name: String, from asset: URL, manifestURL: URL?, in directory: URL) async throws -> URL {
        guard let manifestURL else { throw failure("The release has no SHA256SUMS file.") }
        let (data, manifestResponse) = try await URLSession.shared.data(from: manifestURL)
        try checkResponse(manifestResponse)
        let digest = try expectedDigest(for: name, manifest: data)
        let (download, response) = try await URLSession.shared.download(from: asset)
        defer { try? FileManager.default.removeItem(at: download) }
        try checkResponse(response)
        return try publish(download, name: name, digest: digest, in: directory)
    }

    static func checkResponse(_ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw failure("The update server did not return a successful response.")
        }
    }

    static func expectedDigest(for name: String, manifest: Data) throws -> String {
        guard let text = String(data: manifest, encoding: .utf8) else { throw failure("Invalid SHA256SUMS.") }
        var result: String?
        for line in text.split(whereSeparator: \.isNewline) {
            let parts = line.split(maxSplits: 1, whereSeparator: \.isWhitespace)
            guard parts.count == 2 else { continue }
            let file = parts[1].trimmingCharacters(in: .whitespaces).drop(while: { $0 == "*" })
            guard file == name || file == "./\(name)" else { continue }
            guard parts[0].count == 64, parts[0].allSatisfy(\.isHexDigit) else {
                throw failure("Invalid SHA-256 for \(name).")
            }
            if result != nil { throw failure("Duplicate SHA-256 for \(name).") }
            result = parts[0].lowercased()
        }
        guard let result else { throw failure("SHA256SUMS does not list \(name).") }
        return result
    }

    static func publish(_ download: URL, name: String, digest: String, in directory: URL) throws -> URL {
        try Task.checkCancellation()
        guard !name.isEmpty, name != ".", name != "..", !name.contains("/"), !name.contains("\0") else {
            throw failure("Invalid release filename.")
        }
        let manager = FileManager.default
        let staging = directory.appendingPathComponent(".oram-\(UUID().uuidString)", isDirectory: true)
        try manager.createDirectory(at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? manager.removeItem(at: staging) }
        let staged = staging.appendingPathComponent("asset")
        // The URLSession file may be on another volume. Hash the actual staged copy.
        try manager.copyItem(at: download, to: staged)
        let handle = try FileHandle(forReadingFrom: staged)
        defer { try? handle.close() }
        guard try handle.seekToEnd() > 0 else { throw failure("Empty update download.") }
        try handle.seek(toOffset: 0)
        var hash = SHA256()
        while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
            try Task.checkCancellation()
            hash.update(data: chunk)
        }
        let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard actual == digest else { throw failure("SHA-256 mismatch for \(name).") }

        let ext = (name as NSString).pathExtension
        let suffix = name.hasSuffix(".app.zip") ? ".app.zip" : ext.isEmpty ? "" : "." + ext
        let stem = name.dropLast(suffix.count)
        var number = 1
        while true {
            try Task.checkCancellation()
            let candidate = number == 1 ? name : "\(stem) (\(number))\(suffix)"
            let final = directory.appendingPathComponent(candidate)
            // Atomic create-if-absent. Never remove or replace an existing download.
            if Darwin.link(staged.path, final.path) == 0 { return final }
            let code = errno
            guard code == EEXIST else { throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO) }
            number += 1
        }
    }

    private static func failure(_ reason: String) -> NSError {
        NSError(domain: "ORAMUpdater", code: 1, userInfo: [NSLocalizedDescriptionKey: reason])
    }
}
