#pragma once

// JUCE first: it includes <AvailabilityMacros.h> before any libc++ header.
// Newer Apple toolchains predefine __MAC_OS_X_VERSION_MIN_REQUIRED from libc++,
// which makes the SDK skip __MAC_OS_X_VERSION_MAX_ALLOWED and trips JUCE's SDK check.
#include <juce_audio_basics/juce_audio_basics.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

// Only control threads take locks (editLock before stateLock). process()
// owns its clocks and recording cursors. It consumes the newest complete
// command at block entry and publishes replaceable progress at block exit.
// Hosts must not process two blocks concurrently on the same instance.
class OramAudioCore
{
public:
    static constexpr int maxLayers = 4;
    static constexpr double maxRecordSeconds = 120.0;
    static constexpr int maxSwapFadeSamples = 1024;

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
    struct Parameters
    {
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
        bool awaitingPlayback = true;
        float smoothedLeftGain = 0.0f;
        float smoothedRightGain = 0.0f;
    };

    struct Layer : Parameters
    {
        juce::AudioBuffer<float> audio;
    };

    struct VoiceState : Parameters
    {
        uint64_t revision = 0;
        const float* left = nullptr;
        const float* right = nullptr;
        float peak = 0;
        uint64_t swapFadeId = 0;
        int swapFadeLength = 0;
        const float* swapFadeLeft = nullptr;
        const float* swapFadeRight = nullptr;
    };

    struct SwapTailBuffer
    {
        std::unique_ptr<float[]> samples;
        SwapTailBuffer() : samples (new float[2 * (size_t) maxSwapFadeSamples] {}) {}
        float* left() noexcept { return samples.get(); }
        float* right() noexcept { return samples.get() + maxSwapFadeSamples; }
        const float* left() const noexcept { return samples.get(); }
        const float* right() const noexcept { return samples.get() + maxSwapFadeSamples; }
    };

    struct RenderSwapFade
    {
        SwapTailBuffer tail;
        uint64_t adoptedId = 0;
        int length = 0;
        int position = 0;
    };

    struct BlockState
    {
        std::array<VoiceState, maxLayers> voices {};
        uint64_t serial = 0, reset = 0;
        double rate = 44100;
        int recording = -1, remaining = 0;
        bool dub = false;
        float* recordLeft = nullptr;
        float* recordRight = nullptr;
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
    enum class Filter { lowpass, highpass, bandpass };
    enum class Decay { shortRoom, medium, longRoom };
    bool filterSelected (Filter type, float cutoffHz, float resonance, HistoryEntry* history = nullptr);
    bool filterSelected (bool highpass, float cutoffHz, HistoryEntry* history = nullptr)
    {
        return filterSelected (highpass ? Filter::highpass : Filter::lowpass, cutoffHz, 0.0f, history);
    }
    bool reverbSelected (float wet, HistoryEntry* history = nullptr, Decay decay = Decay::medium,
                         float width = 1.0f, bool distant = false);
    bool fadeSelected (bool fadeIn, double seconds, HistoryEntry* history = nullptr);
    bool trimSelected (bool trimStart, std::optional<double> seconds, HistoryEntry* history = nullptr);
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
    void publish (bool stop = false) noexcept;
    void receive() const noexcept;
    void adopt (const BlockState&) noexcept;
    void sendProgress() noexcept;
    class FrozenOverdub;
    void retireReader() const noexcept;

    // grab / restore a copy of the selected layer's audio so the expensive
    // offline transforms (filter, reverb) run without holding any lock.
    struct EditTarget { int slot; uint64_t revision; double rate; };
    bool snapshotSelectedAudio (juce::AudioBuffer<float>& dest, int& lengthOut, EditTarget& target);
    bool writeBackSelectedAudio (juce::AudioBuffer<float>& src, int newLength, const EditTarget& target,
                                 bool restart, HistoryEntry* history);

    void finishRecording() noexcept; // caller holds the state lock
    void captureSwapTail (size_t slot, const Layer& outgoing, int newLength) noexcept;
    void beginHistory (HistoryEntry* history, bool includesAudio, size_t slotCount) const;
    static void takeLayerInto (HistoryEntry* history, size_t position, int index, Layer& live);
    static void compactHistory (HistoryEntry* history);
    static void compactLayer (Layer& layer);
    static void convertLayerRate (Layer& layer, double oldRate, double newRate);
    static void sanitizeLayer (Layer& layer, int maxSamples) noexcept;
    static void swapControls (Layer& a, Layer& b) noexcept;
    static void keepPlayheadInRegion (Parameters& layer) noexcept;
    static int regionStart (const Parameters& layer) noexcept;
    static int regionEnd (const Parameters& layer) noexcept;
    static int regionLength (const Parameters& layer) noexcept;
    static float loopFadeGain (const Parameters& layer, int phase, int length) noexcept;
    static void clampLoopFades (Layer& layer) noexcept;
    static void resetLayerMetadata (Layer& layer) noexcept;
    static float panLeftGain (float pan) noexcept;
    static float panRightGain (float pan) noexcept;

    // Writer publishes a non-owning descriptor, then waits only for a
    // pre-existing reader before retiring storage. No audio-side retry.
    std::array<BlockState, 2> commands {};
    std::atomic<int> published { 0 };
    std::atomic<uint64_t> audioSequence { 0 };
    uint64_t serial = 0, reset = 0;
    BlockState render;

    // Three slots: one owned by each side and a replaceable middle slot.
    mutable std::array<BlockState, 3> progress {};
    mutable std::atomic<int> middle { 1 };
    mutable int reading = 0;
    int writing = 2;
    static constexpr int dirty = 4;
    mutable std::atomic<FrozenOverdub*> frozen { nullptr };
    float* recordLeft = nullptr;
    float* recordRight = nullptr;

    // Wait-free swap-crossfade staging (control double-buffer -> audio private copy)
    // and audio-thread master peak limiter gain state.
    std::array<std::array<SwapTailBuffer, maxLayers>, 2> swapStaging;
    std::array<int, maxLayers> swapBank {};
    std::array<uint64_t, maxLayers> swapFadeIds {};
    std::array<int, maxLayers> swapFadeLengths {};
    uint64_t nextSwapFadeId = 0;
    std::array<RenderSwapFade, maxLayers> renderFades;
    float limiterGain = 1.0f;

    mutable juce::CriticalSection stateLock;
    mutable juce::CriticalSection editLock;
    mutable std::array<Layer, maxLayers> layers;
    std::array<uint64_t, maxLayers> revisions {};
    mutable std::array<float, maxLayers> peaks {};

    double sampleRate = 44100.0;
    int channels = 2;
    int maxRecordSamples = 0;
    int selectedLayerIndex = 0;
    mutable int recordingLayerIndex = -1;
    mutable int recordFramesRemaining = 0;
    mutable bool overdub = false;
};
