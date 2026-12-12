import AppKit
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
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.0.0"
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
            let preferredName = Self.preferredAssetName(
                among: assets.map(\.name), architecture: Self.hostArchitecture())
            let preferred = assets.first(where: { $0.name == preferredName })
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
                if newer && info.assetURL == nil {
                    alert.informativeText += "\n\nThis release has no download for this Mac (\(Self.hostArchitecture()))."
                }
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
                alert.informativeText = error.localizedDescription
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
            let downloads = try FileManager.default.url(
                for: .downloadsDirectory, in: .userDomainMask, appropriateFor: nil, create: true
            )
            let dest = try await VerifiedDownload.save(name: name, from: url, manifestURL: rel.sha256URL, in: downloads)
            statusMessage = "Verified & saved to Downloads/\(dest.lastPathComponent)"
            NSWorkspace.shared.activateFileViewerSelecting([dest])
        } catch {
            statusMessage = "Download failed: \(error.localizedDescription)"
        }
    }

    /// The Mac's hardware architecture ("arm64" or "x86_64"), reporting Apple
    /// Silicon even when this process runs under Rosetta.
    static func hostArchitecture() -> String {
        var isARM: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.optional.arm64", &isARM, &size, nil, 0) == 0, isARM == 1 {
            return "arm64"
        }
        return "x86_64"
    }

    /// Pick the release asset built for `architecture` (or a universal build),
    /// preferring the zipped app over the disk image. Returns nil when the
    /// release has no build this Mac can run.
    static func preferredAssetName(among names: [String], architecture: String) -> String? {
        func runs(_ name: String) -> Bool {
            let lowered = name.lowercased()
            return lowered.contains("-\(architecture)") || lowered.contains("universal")
        }
        return names.first(where: { $0.hasSuffix(".app.zip") && runs($0) })
            ?? names.first(where: { $0.hasSuffix(".dmg") && runs($0) })
    }
}
