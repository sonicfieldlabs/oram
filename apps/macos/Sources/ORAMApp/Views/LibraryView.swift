import SwiftUI

struct LibraryView: View {
    @EnvironmentObject private var store: AppStore
    @State private var search = ""
    @State private var pendingDelete: SoundRecord?
    @State private var searchTask: Task<Void, Never>?

    var body: some View {
        HSplitView {
            VStack(spacing: 0) {
                TextField("Search prompts, tags, providers", text: $search)
                    .textFieldStyle(.roundedBorder)
                    .padding(8)
                    .onChange(of: search) { value in
                        // wait for typing to pause before asking the daemon
                        searchTask?.cancel()
                        searchTask = Task {
                            try? await Task.sleep(nanoseconds: 250_000_000)
                            guard !Task.isCancelled else { return }
                            await store.searchSounds(value)
                        }
                    }

                HStack {
                    Button("Check index") { Task { await store.checkLibrary() } }
                    Button("Show Trash") {
                        if let root = store.state?.libraryDir {
                            let trash = URL(fileURLWithPath: root).appendingPathComponent("Trash")
                            NSWorkspace.shared.open(FileManager.default.fileExists(atPath: trash.path)
                                ? trash : trash.deletingLastPathComponent())
                        }
                    }
                    Spacer()
                }.padding(.horizontal, 8)
                if !store.libraryNotice.isEmpty {
                    ScrollView { Text(store.libraryNotice).textSelection(.enabled) }.frame(maxHeight: 70)
                }
                List(selection: $store.selectedSoundID) {
                    ForEach(store.sounds) { sound in
                        row(for: sound)
                    }
                    if store.hasMoreSounds {
                        Button {
                            Task { await store.loadMoreSounds() }
                        } label: {
                            Text("Load more (\(store.sounds.count) of \(store.soundsTotal))")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderless)
                        .disabled(store.loadingLibrary)
                        .onAppear {
                            Task { await store.loadMoreSounds() }
                        }
                    }
                }
                .onDeleteCommand {
                    pendingDelete = store.selectedSound
                }

                Text(countText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
            }
            .frame(minWidth: 320)

            VStack(alignment: .leading, spacing: 16) {
                if let sound = store.selectedSound {
                    SoundDetail(sound: sound)
                    HStack {
                        Button {
                            Task { await store.revealSelectedSound() }
                        } label: {
                            Label("Reveal", systemImage: "finder")
                        }
                        Button {
                            Task { await store.toggleFavorite(soundID: sound.id) }
                        } label: {
                            Label(sound.favorite ? "Unfavorite" : "Favorite", systemImage: sound.favorite ? "star.slash" : "star")
                        }
                        Button(role: .destructive) {
                            pendingDelete = sound
                        } label: {
                            Label("Delete", systemImage: "trash")
                        }
                    }
                    Text(sound.tags.joined(separator: ", "))
                        .foregroundStyle(.secondary)
                    Spacer()
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "waveform")
                            .font(.system(size: 40))
                            .foregroundStyle(.secondary)
                        Text("No Sound Selected")
                            .font(.headline)
                        Text("Generated material will appear here.")
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .padding(24)
            .frame(minWidth: 420)
        }
        .confirmationDialog(
            "Delete this sound?",
            isPresented: Binding(
                get: { pendingDelete != nil },
                set: { if !$0 { pendingDelete = nil } }
            ),
            presenting: pendingDelete
        ) { sound in
            Button("Delete", role: .destructive) {
                Task { await store.deleteSound(soundID: sound.id) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { sound in
            Text("“\(sound.prompt)” moves to Library Trash. Move its Sounds folder contents back and choose Check index to restore.")
        }
        .onAppear {
            search = store.soundsQuery
        }
    }

    private var countText: String {
        if store.soundsQuery.isEmpty {
            return "\(store.soundsTotal) sounds"
        }
        return "\(store.soundsTotal) matching"
    }

    private func row(for sound: SoundRecord) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(sound.prompt)
                    .lineLimit(1)
                if sound.favorite {
                    Image(systemName: "star.fill")
                        .foregroundStyle(.primary.opacity(0.75))
                }
            }
            Text("\(sound.provider) / \(sound.model) / \(String(format: "%.1fs", sound.durationSeconds))")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .tag(sound.id)
        .onDrag {
            let url = URL(fileURLWithPath: sound.path)
            return NSItemProvider(contentsOf: url) ?? NSItemProvider(object: sound.path as NSString)
        }
        .contextMenu {
            Button(sound.favorite ? "Unfavorite" : "Favorite") {
                Task { await store.toggleFavorite(soundID: sound.id) }
            }
            Button("Delete…", role: .destructive) {
                pendingDelete = sound
            }
        }
    }
}

struct SoundDetail: View {
    let sound: SoundRecord

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(sound.prompt)
                .font(.headline)
                .lineLimit(2)
            HStack {
                Text(sound.provider)
                Text(sound.model)
                Text(String(format: "%.2fs", sound.durationSeconds))
                Text("\(sound.sampleRate) Hz")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            Text(sound.path)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .textSelection(.enabled)
        }
        .padding(12)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
    }
}
