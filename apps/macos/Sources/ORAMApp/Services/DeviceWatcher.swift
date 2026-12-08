import CoreAudio
import Foundation

/// Calls `onChange` (on the main queue) when audio hardware is plugged in or
/// out. Bursts of notifications — one device often reports several changes —
/// are folded into a single call after a short pause.
final class DeviceWatcher {
    private let onChange: () -> Void
    private let queue = DispatchQueue.main
    private var pending: DispatchWorkItem?
    private var listener: AudioObjectPropertyListenerBlock?
    private var address = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDevices,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )

    private static let debounce: TimeInterval = 1.0

    init(onChange: @escaping () -> Void) {
        self.onChange = onChange
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.schedule()
        }
        let status = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject), &address, queue, block
        )
        if status == noErr {
            listener = block
        }
    }

    deinit {
        pending?.cancel()
        if let listener {
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject), &address, queue, listener
            )
        }
    }

    private func schedule() {
        pending?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.onChange()
        }
        pending = work
        queue.asyncAfter(deadline: .now() + Self.debounce, execute: work)
    }
}
