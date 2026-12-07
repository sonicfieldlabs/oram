import AppKit
import CryptoKit
import Foundation

struct ORAMReleaseInfo: Equatable, Sendable {
    let tag: String
    let version: String
    let releaseURL: URL
    let assetName: String?
    let assetURL: URL?
    let sha256URL: URL?
}

@MainActor
final class ORAMUpdateChecker: ObservableObject {
    static let shared = ORAMUpdateChecker()

    @Published var isChecking = false
    @Published var isDownloading = false
    @Published var statusMessage: String = ""
    @Published var latestRelease: ORAMReleaseInfo?
    @Published var updateAvailable = false

    private let repo = "sonicfieldlabs/oram"
    private let latestAPI = URL(string: "https://api.github.com/repos/sonicfieldlabs/oram/releases/latest")!
    private let releasesPage = URL(string: "https://github.com/sonicfieldlabs/oram/releases")!

    var currentVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.4.3"
    }

    private struct GitHubAsset: Decodable {
        let name: String
        let browser_download_url: String
    }

    private struct GitHubRelease: Decodable {
        let tag_name: String
        let html_url: String?
        let assets: [GitHubAsset]?
    }

    static func parseSemver(_ raw: String) -> (Int, Int, Int) {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "^v", with: "", options: .regularExpression)
        let nums = cleaned.split(separator: ".").prefix(3).compactMap { Int($0.prefix(while: \.isNumber)) }
        return (
            nums.count > 0 ? nums[0] : 0,
            nums.count > 1 ? nums[1] : 0,
            nums.count > 2 ? nums[2] : 0
        )
    }

    func checkForUpdates(presentAlert: Bool = false) async {
        guard !isChecking else { return }
        isChecking = true
        statusMessage = "Checking GitHub Releases…"
        defer { isChecking = false }

        var req = URLRequest(url: latestAPI, timeoutInterval: 8)
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("sonicfield-oram-macos/\(currentVersion)", forHTTPHeaderField: "User-Agent")

        do {
            let (data, response) = try await URLSession.shared.data(for: req)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                throw URLError(.badServerResponse)
            }
            let decoded = try JSONDecoder().decode(GitHubRelease.self, from: data)
            let version = decoded.tag_name.replacingOccurrences(of: "^v", with: "", options: .regularExpression)
            let assets = decoded.assets ?? []
            let preferred = assets.first(where: { $0.name.hasSuffix(".app.zip") })
                ?? assets.first(where: { $0.name.hasSuffix(".dmg") })
            let sums = assets.first(where: { $0.name == "SHA256SUMS" })
            let info = ORAMReleaseInfo(
                tag: decoded.tag_name,
                version: version,
                releaseURL: decoded.html_url.flatMap(URL.init(string:)) ?? releasesPage,
                assetName: preferred?.name,
                assetURL: preferred.flatMap { URL(string: $0.browser_download_url) },
                sha256URL: sums.flatMap { URL(string: $0.browser_download_url) }
            )
            latestRelease = info
            let newer = Self.parseSemver(version) > Self.parseSemver(currentVersion)
            updateAvailable = newer
            statusMessage = newer
                ? "ORAM \(version) is available (installed: \(currentVersion))."
                : "ORAM is up to date (\(currentVersion))."

            if presentAlert {
                let alert = NSAlert()
                alert.messageText = newer ? "ORAM \(version) is available" : "ORAM is up to date"
                alert.informativeText = statusMessage
                if newer {
                    alert.addButton(withTitle: info.assetURL != nil ? "Download & Verify" : "Open Release Page")
                    alert.addButton(withTitle: "Later")
                    if alert.runModal() == .alertFirstButtonReturn {
                        if info.assetURL != nil {
                            await downloadAndVerifyLatest()
                        } else {
                            NSWorkspace.shared.open(info.releaseURL)
                        }
                    }
                } else {
                    alert.addButton(withTitle: "OK")
                    alert.runModal()
                }
            }
        } catch {
            statusMessage = "Update check failed: \(error.localizedDescription)"
            if presentAlert {
                let alert = NSAlert()
                alert.alertStyle = .warning
                alert.messageText = "Could not check for updates"
                alert.informativeText = "\(error.localizedDescription)\n\nYou can also run: sfl-update update oram"
                alert.addButton(withTitle: "Open Releases")
                alert.addButton(withTitle: "OK")
                if alert.runModal() == .alertFirstButtonReturn {
                    NSWorkspace.shared.open(releasesPage)
                }
            }
        }
    }

    func downloadAndVerifyLatest() async {
        guard let rel = latestRelease, let url = rel.assetURL, let name = rel.assetName else {
            if let rel = latestRelease { NSWorkspace.shared.open(rel.releaseURL) }
            return
        }
        isDownloading = true
        statusMessage = "Downloading \(name)…"
        defer { isDownloading = false }

        do {
            let (tmpURL, _) = try await URLSession.shared.download(from: url)
            let downloads = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
                ?? FileManager.default.temporaryDirectory
            let dest = downloads.appendingPathComponent(name)
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.moveItem(at: tmpURL, to: dest)

            if let sumsURL = rel.sha256URL {
                let (sumsData, _) = try await URLSession.shared.data(from: sumsURL)
                if let sumsText = String(data: sumsData, encoding: .utf8),
                   let expected = Self.extractExpectedSHA256(for: name, from: sumsText) {
                    let fileData = try Data(contentsOf: dest)
                    let actual = SHA256.hash(data: fileData).map { String(format: "%02x", $0) }.joined()
                    if actual.lowercased() != expected.lowercased() {
                        try? FileManager.default.removeItem(at: dest)
                        throw NSError(domain: "ORAMUpdater", code: 1, userInfo: [
                            NSLocalizedDescriptionKey: "SHA-256 verification failed for \(name)"
                        ])
                    }
                }
            }
            statusMessage = "Verified & saved to Downloads/\(name)"
            NSWorkspace.shared.activateFileViewerSelecting([dest])
        } catch {
            statusMessage = "Download failed: \(error.localizedDescription)"
        }
    }

    static func extractExpectedSHA256(for fileName: String, from manifest: String) -> String? {
        for line in manifest.split(whereSeparator: \.isNewline) {
            let parts = line.split(whereSeparator: \.isWhitespace)
            if parts.count >= 2 {
                let candidate = String(parts[1]).trimmingCharacters(in: CharacterSet(charactersIn: "*"))
                if URL(fileURLWithPath: candidate).lastPathComponent == fileName {
                    return String(parts[0])
                }
            }
        }
        return nil
    }
}
