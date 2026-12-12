#pragma once

// JUCE first: it includes <AvailabilityMacros.h> before any libc++ header.
// Newer Apple toolchains predefine __MAC_OS_X_VERSION_MIN_REQUIRED from libc++,
// which makes the SDK skip __MAC_OS_X_VERSION_MAX_ALLOWED and trips JUCE's SDK check.
#include <juce_audio_basics/juce_audio_basics.h>

#include <array>
#include <cstdint>
#include <vector>

// Lock discipline
// ---------------
// stateLock (SpinLock) is shared with the audio thread, which only try-locks it
// in process(). Everything else holds it for O(1) work: scalar changes, buffer
// swaps (pointer moves) and bounded chunk copies. Nothing allocates or frees
// memory while holding it. Buffers are allocated, resampled and copied before
// the lock is taken, swapped in under it, and released after it.
//
// editLock (CriticalSection) serialises the non-audio writers that replace or
// resize layer buffers (prepare, record start, clear, reset, import, restore,
// history, edit write-back). Holding it may block other UI/worker threads, but
// never the audio thread. Lock order: editLock, then stateLock.
class OramAudioCore
{
public:
    static constexpr int maxLayers = 4;
    static constexpr double maxRecordSeconds = 120.0;

    struct LayerView
    {
        int slot = 1;
        bool empty = true;
        bool muted = false;
        bool solo = false;
        bool recording = false;
        float volume = 1.0f;
        float pan = 0.0f;
        bool playbackReverse = false;
        double durationSeconds = 0.0;
        uint64_t revision = 0;
        double playheadPct = 0;
        float peak = 0;
        bool loopEnabled = false;
        double loopStartPct = 0.0;
        double loopEndPct = 100.0;
        double loopFadeInPct = 0.0;
        double loopFadeOutPct = 0.0;
    };

private:
    struct Layer
    {
        juce::AudioBuffer<float> audio; // capacity; only [0, lengthSamples) is live
        int lengthSamples = 0;
        int playhead = 0;
        float volume = 1.0f;
        float pan = 0.0f;
        bool muted = false;
        bool solo = false;
        bool loopEnabled = false;
        int loopStart = 0;
        int loopEnd = 0;
        int loopFadeIn = 0;
        int loopFadeOut = 0;
        bool playbackReverse = false;
        // smoothed effective per-channel gains (volume·pan·audible), ramped in
        // process() so UI volume/pan drags and mute/solo toggles don't click.
        float smoothedLeftGain = 0.0f;
        float smoothedRightGain = 0.0f;
    };

public:
    // One undo/redo step. It holds the pre-change state of only the layers an
    // operation touched (or just the controls), never a copy of the whole
    // session. applyHistory() swaps it with the live state, so after applying
    // an entry it holds the inverse step: undo and redo cost a swap, not a copy.
    class HistoryEntry
    {
    public:
        bool isEmpty() const noexcept { return slots.empty(); }
        size_t bytes() const noexcept;

    private:
        friend class OramAudioCore;
        struct Slot { int index = 0; Layer layer; };
        double sampleRate = 0.0;
        int selectedLayer = 0;
        bool includesAudio = false;
        std::vector<Slot> slots;
    };

    void prepare (double newSampleRate, int maxBlockSize, int channelCount);
    void process (juce::AudioBuffer<float>& buffer, float inputMonitor, float loopLevel);

    void selectLayer (int oneBasedLayer);
    int selectedLayer() const;

    // Mutators that change audio take an optional history out-parameter. When
    // given, it receives the pre-change state; the return value says whether
    // anything changed (and so whether the entry is worth keeping).
    bool startRecordingSelected (bool shouldOverdub, double duration = 0.0, HistoryEntry* history = nullptr);
    void stopRecording();
    bool clearSelectedLayer (HistoryEntry* history = nullptr);
    void toggleMuteSelected();
    void toggleSoloSelected();
    void setSelectedVolume (float volume);
    void setSelectedPan (float pan);
    bool setSelectedLoopRegion (double startPct, double endPct, bool enabled);
    void setSelectedLoopFades (float fadeInPct, float fadeOutPct);
    void setSelectedPlaybackReverse (bool enabled);
    bool selectedPlaybackReverse() const;
    bool reverseSelected (HistoryEntry* history = nullptr);
    bool changeSelectedSpeed (float speed, HistoryEntry* history = nullptr);
    bool filterSelected (bool highpass, float cutoffHz, HistoryEntry* history = nullptr);
    bool reverbSelected (float wet, HistoryEntry* history = nullptr);
    bool fadeSelected (bool fadeIn, double seconds, HistoryEntry* history = nullptr);
    bool trimSelected (bool trimStart, double seconds, HistoryEntry* history = nullptr);
    void silenceAll();
    bool resetAll (HistoryEntry* history = nullptr);

    // Returns the one-based layer the audio landed in, or 0 when no layer was free.
    int loadAudioToFirstEmpty (const juce::AudioBuffer<float>& source, double sourceSampleRate, HistoryEntry* history = nullptr);

    HistoryEntry captureControls() const;
    bool applyHistory (HistoryEntry& entry);

    std::array<LayerView, maxLayers> snapshot() const;
    bool copyLayerAudio (int oneBasedLayer, juce::AudioBuffer<float>& dest) const;
    void writeStateToStream (juce::OutputStream& stream) const;
    bool readStateFromStream (juce::InputStream& stream);

    // Band-limited windowed-sinc resampler used for every rate change in the
    // plugin (host rate changes, restore, import, speed). `step` is how many
    // source samples to advance per output sample; with `circular` the source
    // wraps, so a loop stays seamless across its boundary.
    static void resample (const float* source, int sourceLength, float* dest, int destLength, double step, bool circular);

   #if ORAM_LOCK_AUDIT
    // Test-only instrumentation of stateLock critical sections.
    static void resetLockAudit();
    static int lockAuditAllocations();
    static double lockAuditMaxHoldMs();
   #endif

private:
    class ScopedState;
    class ScopedTryState;

    // grab / restore a copy of the selected layer's audio so the expensive
    // offline transforms (filter, reverb) run without holding any lock.
    struct EditTarget { int slot; uint64_t revision; double rate; };
    bool snapshotSelectedAudio (juce::AudioBuffer<float>& dest, int& lengthOut, EditTarget& target);
    bool writeBackSelectedAudio (juce::AudioBuffer<float>& src, int newLength, const EditTarget& target,
                                 bool restart, HistoryEntry* history);

    void finishRecording() noexcept; // caller holds the state lock
    Layer* currentRecordingLayer() noexcept;
    const Layer* currentRecordingLayer() const noexcept;
    void beginHistory (HistoryEntry* history, bool includesAudio, size_t slotCount) const;
    static void takeLayerInto (HistoryEntry* history, size_t position, int index, Layer& live);
    static void compactHistory (HistoryEntry* history);
    static void compactLayer (Layer& layer);
    static void convertLayerRate (Layer& layer, double oldRate, double newRate);
    static void sanitizeLayer (Layer& layer, int maxSamples) noexcept;
    static void swapControls (Layer& a, Layer& b) noexcept;
    static void keepPlayheadInRegion (Layer& layer) noexcept;
    static int regionStart (const Layer& layer) noexcept;
    static int regionEnd (const Layer& layer) noexcept;
    static int regionLength (const Layer& layer) noexcept;
    static float loopFadeGain (const Layer& layer, int phase, int length) noexcept;
    static void clampLoopFades (Layer& layer) noexcept;
    static void resetLayerMetadata (Layer& layer) noexcept;
    static float panLeftGain (float pan) noexcept;
    static float panRightGain (float pan) noexcept;

    mutable juce::SpinLock stateLock;
    mutable juce::CriticalSection editLock;
    std::array<Layer, maxLayers> layers;
    std::array<uint64_t, maxLayers> revisions {};
    std::array<float, maxLayers> peaks {};

    double sampleRate = 44100.0;
    int channels = 2;
    int maxRecordSamples = 0;
    int selectedLayerIndex = 0;
    int recordingLayerIndex = -1;
    int recordWritePosition = 0;
    int recordFramesRemaining = 0;
    bool overdub = false;
};
