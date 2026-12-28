#include "OramAudioCore.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <thread>
#include <vector>

#if ORAM_LOCK_AUDIT && JUCE_MAC
 #include <malloc/malloc.h>
 #include <pthread.h>
extern "C" void (*malloc_logger) (uint32_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t);
#endif

namespace
{
constexpr uint32_t stateMagic = 0x4f52414d; // ORAM
constexpr uint32_t stateVersion = 2;
static_assert (std::atomic<uint64_t>::is_always_lock_free && std::atomic<int>::is_always_lock_free);

// A live overdub is the sole in-place writer. The native targets use
// Clang/GCC atomic access to existing planar floats (C++17 has no atomic_ref).
static_assert (__atomic_always_lock_free (sizeof (float), nullptr));
float readSample (const float* sample) noexcept
{
    float value;
    __atomic_load (sample, &value, __ATOMIC_ACQUIRE);
    return value;
}

void writeSample (float* sample, float value) noexcept
{
    if (! std::isfinite (value))
        value = 0.0f;
    __atomic_store (sample, &value, __ATOMIC_RELEASE);
}

void cleanSamples (float* samples, int count) noexcept
{
    for (int i = 0; i < count; ++i)
        if (! std::isfinite (samples[i]))
            samples[i] = 0.0f;
}

float softCeiling (float value) noexcept
{
    if (! std::isfinite (value))
        return 0.0f;
    const float mag = std::abs (value);
    constexpr float knee = 0.95f;
    if (mag <= knee)
        return value;
    constexpr float headroom = 1.0f - knee;
    const float excess = mag - knee;
    const float limited = knee + headroom * excess / (excess + headroom);
    return std::copysign (limited, value);
}

int markerFrame (double percent, int length)
{
    return (int) std::lround (juce::jlimit (0.0, 100.0, percent) * length / 100.0);
}

// windowed-sinc resampler design: 24 zero crossings per side under a Kaiser
// window (β = 8, ~80 dB stopband), cutoff at 90% of the lower Nyquist.
constexpr int sincZeroCrossings = 24;
constexpr int sincTableResolution = 512;
constexpr double sincKaiserBeta = 8.0;
constexpr double sincPassband = 0.90;

double besselI0 (double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 64; ++k)
    {
        const double half = x / (2.0 * k);
        term *= half * half;
        sum += term;
        if (term < 1.0e-14 * sum)
            break;
    }
    return sum;
}

const std::vector<float>& sincTable()
{
    static const std::vector<float> table = []
    {
        const int size = sincZeroCrossings * sincTableResolution + 2;
        std::vector<float> values ((size_t) size, 0.0f);
        const double normaliser = besselI0 (sincKaiserBeta);
        for (int i = 0; i < size; ++i)
        {
            const double u = (double) i / sincTableResolution;
            const double r = u / sincZeroCrossings;
            if (r >= 1.0)
                continue;
            const double window = besselI0 (sincKaiserBeta * std::sqrt (1.0 - r * r)) / normaliser;
            const double x = juce::MathConstants<double>::pi * u;
            values[(size_t) i] = (float) ((i == 0 ? 1.0 : std::sin (x) / x) * window);
        }
        return values;
    }();
    return table;
}

#if ORAM_LOCK_AUDIT
namespace lockAudit
{
std::atomic<int> allocations { 0 };
std::atomic<int64_t> maxHoldTicks { 0 };
thread_local int64_t startTicks = 0;
thread_local size_t startBlocks = 0;
thread_local size_t startBytes = 0;

#if JUCE_MAC
// libmalloc calls malloc_logger (the MallocStackLogging hook) on every
// allocation and free. Counting the calls made by the lock-holding thread
// catches a temporary allocate-then-free that the heap totals alone would miss.
using MallocLogger = void (uint32_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t);
std::atomic<pthread_t> owner { nullptr };
std::atomic<int> heapCalls { 0 };
thread_local int startHeapCalls = 0;

void countHeapCall (uint32_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t)
{
    if (owner.load (std::memory_order_relaxed) == pthread_self())
        heapCalls.fetch_add (1, std::memory_order_relaxed);
}
#endif

void heapStats (size_t& blocks, size_t& bytes)
{
   #if JUCE_MAC
    malloc_statistics_t stats {};
    malloc_zone_statistics (nullptr, &stats);
    blocks = stats.blocks_in_use;
    bytes = stats.size_in_use;
   #else
    blocks = bytes = 0;
   #endif
}

void enter()
{
   #if JUCE_MAC
    if (malloc_logger == nullptr)
        malloc_logger = &countHeapCall;
    startHeapCalls = heapCalls.load();
    owner.store (pthread_self());
   #endif
    heapStats (startBlocks, startBytes);
    startTicks = juce::Time::getHighResolutionTicks();
}

void exit()
{
    const auto held = juce::Time::getHighResolutionTicks() - startTicks;
    auto previous = maxHoldTicks.load();
    while (held > previous && ! maxHoldTicks.compare_exchange_weak (previous, held)) {}
    size_t blocks = 0, bytes = 0;
    heapStats (blocks, bytes);
    bool touchedHeap = blocks != startBlocks || bytes != startBytes;
   #if JUCE_MAC
    owner.store (nullptr);
    touchedHeap = touchedHeap || heapCalls.load() != startHeapCalls;
   #endif
    if (touchedHeap)
        ++allocations;
}
}
#endif
}

//==============================================================================
class OramAudioCore::ScopedState
{
public:
    explicit ScopedState (const OramAudioCore& owner) : core (owner)
    {
        core.stateLock.enter();
       #if ORAM_LOCK_AUDIT
        lockAudit::enter();
       #endif
        core.receive();
    }

    explicit ScopedState (OramAudioCore& owner) : ScopedState (std::as_const (owner))
    {
        writer = &owner;
    }

    ~ScopedState()
    {
        if (writer != nullptr)
            writer->publish();
       #if ORAM_LOCK_AUDIT
        lockAudit::exit();
       #endif
        core.stateLock.exit();
    }

private:
    const OramAudioCore& core;
    OramAudioCore* writer = nullptr;
    JUCE_DECLARE_NON_COPYABLE (ScopedState)
};

#if ORAM_LOCK_AUDIT
void OramAudioCore::resetLockAudit()
{
    lockAudit::allocations = 0;
    lockAudit::maxHoldTicks = 0;
}

int OramAudioCore::lockAuditAllocations() { return lockAudit::allocations.load(); }

double OramAudioCore::lockAuditMaxHoldMs()
{
    return juce::Time::highResolutionTicksToSeconds (lockAudit::maxHoldTicks.load()) * 1000.0;
}
#endif

//==============================================================================
size_t OramAudioCore::HistoryEntry::bytes() const noexcept
{
    size_t total = sizeof (*this);
    for (const auto& slot : slots)
        total += sizeof (slot)
               + (size_t) slot.layer.audio.getNumChannels() * (size_t) slot.layer.audio.getNumSamples() * sizeof (float);
    return total;
}

//==============================================================================
namespace
{
// Every field except the audio buffer and the smoothing state.
template <typename LayerType>
void copyControls (LayerType& dst, const LayerType& src) noexcept
{
    dst.volume = src.volume;
    dst.pan = src.pan;
    dst.muted = src.muted;
    dst.solo = src.solo;
    dst.loopEnabled = src.loopEnabled;
    dst.loopStart = src.loopStart;
    dst.loopEnd = src.loopEnd;
    dst.loopFadeIn = src.loopFadeIn;
    dst.loopFadeOut = src.loopFadeOut;
    dst.playbackReverse = src.playbackReverse;
}

template <typename LayerType>
void copyScalars (LayerType& dst, const LayerType& src) noexcept
{
    copyControls (dst, src);
    dst.lengthSamples = src.lengthSamples;
    dst.playhead = src.playhead;
}

// Destination frames for a rate change, plus the step that keeps a loop
// seamless (exactly one pass over the source) unless the result is truncated.
int convertedLength (int sourceLength, double ratio, int maxSamples, double& step)
{
    const double exact = (double) sourceLength * ratio;
    const int wanted = juce::jmax (1, juce::roundToInt (std::min (exact, maxSamples + 1.0)));
    const int frames = juce::jmin (wanted, juce::jmax (1, maxSamples));
    step = frames == wanted ? (double) sourceLength / (double) frames : 1.0 / ratio;
    return frames;
}

int maxSamplesFor (double rate)
{
    return juce::roundToInt (rate * OramAudioCore::maxRecordSeconds);
}
}

void OramAudioCore::resample (const float* source, int sourceLength, float* dest, int destLength, double step, bool circular)
{
    if (destLength <= 0)
        return;
    if (source == nullptr || sourceLength <= 0 || ! (step > 0.0) || ! std::isfinite (step))
    {
        std::fill (dest, dest + destLength, 0.0f);
        return;
    }

    if (std::abs (step - 1.0) < 1.0e-12)
    {
        for (int i = 0; i < destLength; ++i)
            dest[i] = i < sourceLength ? source[i] : (circular ? source[i % sourceLength] : 0.0f);
        cleanSamples (dest, destLength);
        return;
    }

    const auto& table = sincTable();
    const int tableLimit = sincZeroCrossings * sincTableResolution;
    // cutoff relative to the source Nyquist: lowered when decimating so content
    // above the new Nyquist is removed instead of aliasing back down
    const double cutoff = sincPassband * juce::jmin (1.0, 1.0 / step);
    const double halfWidth = sincZeroCrossings / cutoff;
    const double tablePerSample = cutoff * sincTableResolution;
    const int reach = (int) std::ceil (halfWidth);
    const int taps = 2 * reach + 1;

    // Each polyphase kernel has unit DC gain. An exact integer step
    // (e.g. 2x playback) uses only row zero, with no interpolation.
    constexpr int phases = 256;
    const int rows = juce::exactlyEqual (step, std::floor (step)) ? 1 : phases + 1;
    std::vector<float> kernels ((size_t) rows * (size_t) taps);
    for (int p = 0; p < rows; ++p)
    {
        auto* row = kernels.data() + (size_t) p * (size_t) taps;
        const double fraction = (double) p / phases;
        double sum = 0.0;
        for (int k = 0; k < taps; ++k)
        {
            const double position = std::abs ((double) (k - reach) - fraction) * tablePerSample;
            const int index = (int) position;
            double weight = 0.0;
            if (index < tableLimit)
                weight = table[(size_t) index] + (table[(size_t) index + 1] - table[(size_t) index]) * (position - index);
            row[k] = (float) weight;
            sum += weight;
        }
        if (std::abs (sum) > 1.0e-12)
            for (int k = 0; k < taps; ++k)
                row[k] = (float) (row[k] / sum);
    }

    // the source with `reach` samples of halo on both sides (wrapped for a
    // loop, silent otherwise), so every window is contiguous
    std::vector<float> padded ((size_t) sourceLength + 2u * (size_t) reach + 1u, 0.0f);
    std::transform (source, source + sourceLength, padded.begin() + reach,
                    [] (float x) { return std::isfinite (x) ? x : 0.0f; });
    if (circular)
    {
        for (int k = 0; k < reach; ++k)
        {
            const int before = ((-reach + k) % sourceLength + sourceLength) % sourceLength;
            padded[(size_t) k] = padded[(size_t) (reach + before)];
        }
        for (int k = 0; k <= reach; ++k)
            padded[(size_t) (sourceLength + reach + k)] = padded[(size_t) (reach + k % sourceLength)];
    }

    auto dot = [taps] (const float* x, const float* w)
    {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int k = 0;
        for (; k + 4 <= taps; k += 4)
        {
            a0 += x[k] * w[k];
            a1 += x[k + 1] * w[k + 1];
            a2 += x[k + 2] * w[k + 2];
            a3 += x[k + 3] * w[k + 3];
        }
        for (; k < taps; ++k)
            a0 += x[k] * w[k];
        return (a0 + a1) + (a2 + a3);
    };

    for (int i = 0; i < destLength; ++i)
    {
        const double centre = (double) i * step;
        auto base = (int64_t) std::floor (centre);
        const double fraction = centre - (double) base;
        if (circular)
            base %= sourceLength;
        else if (base >= sourceLength)
        {
            dest[i] = 0.0f;
            continue;
        }
        const double phase = fraction * phases;
        const int row = juce::jlimit (0, phases - 1, (int) phase);
        const float blend = (float) (phase - row);
        const float* window = padded.data() + base; // padded[base] is source[base - reach]
        const float* lower = kernels.data() + (size_t) row * (size_t) taps;
        const float lowerSum = dot (window, lower);
        dest[i] = blend > 0.0f ? lowerSum + (dot (window, lower + taps) - lowerSum) * blend : lowerSum;
    }
}

//==============================================================================
void OramAudioCore::prepare (double newSampleRate, int, int channelCount)
{
    const juce::ScopedLock edit (editLock);

    const double rate = newSampleRate > 0.0 && newSampleRate <= 768000.0 ? newSampleRate : 44100.0;
    const int newMax = maxSamplesFor (rate);
    const bool rateChanged = ! juce::exactlyEqual (rate, sampleRate);

    // Converted buffers are built here, swapped in under the lock, and the
    // replaced buffers are released when this array goes out of scope.
    std::array<juce::AudioBuffer<float>, maxLayers> converted;
    std::array<int, maxLayers> convertedLengths {};

    if (rateChanged)
    {
        {
            const ScopedState lock (*this);
            // a take can't continue across a rate change: its samples would
            // mix two clocks
            finishRecording();
        }

        // editLock excludes every other buffer writer and nothing is
        // recording, so these immutable samples need no state lock
        const double ratio = rate / sampleRate;
        for (size_t i = 0; i < layers.size(); ++i)
        {
            const auto& layer = layers[i];
            if (layer.lengthSamples <= 0)
                continue;
            double step = 1.0;
            const int frames = convertedLength (layer.lengthSamples, ratio, newMax, step);
            converted[i].setSize (2, frames);
            for (int ch = 0; ch < 2; ++ch)
                resample (layer.audio.getReadPointer (ch), layer.lengthSamples, converted[i].getWritePointer (ch), frames, step, true);
            convertedLengths[i] = frames;
        }
    }

    const ScopedState lock (*this);
    const double ratio = rate / sampleRate;
    sampleRate = rate;
    channels = juce::jlimit (1, 2, channelCount);
    maxRecordSamples = newMax;

    for (size_t i = 0; i < layers.size(); ++i)
    {
        auto& layer = layers[i];
        if (rateChanged)
        {
            ++revisions[i];
            swapFadeLengths[i] = 0;
            if (layer.lengthSamples > 0)
            {
                std::swap (layer.audio, converted[i]);
                layer.lengthSamples = convertedLengths[i];
            }
            for (auto* point : { &layer.playhead, &layer.loopStart, &layer.loopEnd, &layer.loopFadeIn, &layer.loopFadeOut })
                *point = juce::roundToInt (*point * ratio);
        }
        sanitizeLayer (layer, newMax);
    }

    if (rateChanged)
        ++reset;
    selectedLayerIndex = juce::jlimit (0, maxLayers - 1, selectedLayerIndex);
}

void OramAudioCore::captureSwapTail (size_t slot, const Layer& outgoing, int newLength) noexcept
{
    if (outgoing.lengthSamples <= 0 || newLength <= 0 || outgoing.awaitingPlayback
        || outgoing.audio.getNumSamples() < outgoing.lengthSamples)
    {
        swapFadeLengths[slot] = 0;
        return;
    }
    const int desired = juce::roundToInt (sampleRate * 0.005);
    const int fadeLen = juce::jmin (maxSwapFadeSamples,
                                    juce::jmin (desired, juce::jmin (outgoing.lengthSamples, newLength)));
    if (fadeLen < 2)
    {
        swapFadeLengths[slot] = 0;
        return;
    }
    const int bank = 1 - swapBank[slot];
    auto& dst = swapStaging[(size_t) bank][slot];
    auto* dstL = dst.left();
    auto* dstR = dst.right();
    const auto* srcL = outgoing.audio.getReadPointer (0);
    const auto* srcR = outgoing.audio.getReadPointer (1);
    const int start = regionStart (outgoing);
    const int length = regionLength (outgoing);
    int phase = outgoing.playhead - start;
    if (phase < 0 || phase >= length)
        phase = 0;
    for (int i = 0; i < fadeLen; ++i)
    {
        const int pos = start + (outgoing.playbackReverse ? length - 1 - phase : phase);
        const float g = loopFadeGain (outgoing, phase, length);
        dstL[i] = srcL[pos] * g;
        dstR[i] = srcR[pos] * g;
        if (++phase == length)
            phase = 0;
    }
    swapBank[slot] = bank;
    swapFadeLengths[slot] = fadeLen;
    swapFadeIds[slot] = ++nextSwapFadeId;
}

void OramAudioCore::publish (bool stop) noexcept
{
    const int next = 1 - published.load();
    auto& command = commands[(size_t) next];
    command.serial = ++serial;
    command.reset = reset;
    command.rate = sampleRate;
    command.recording = stop ? -1 : recordingLayerIndex;
    command.dub = overdub;
    command.remaining = recordFramesRemaining;
    command.recordLeft = command.recording < 0 ? nullptr : recordLeft;
    command.recordRight = command.recording < 0 ? nullptr : recordRight;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        auto& src = layers[i];
        auto& dst = command.voices[i];
        static_cast<Parameters&> (dst) = src;
        dst.revision = revisions[i];
        // getWritePointer mutates JUCE's cleared flag. Publishing a pan
        // change must be read-only with respect to concurrent audio copies.
        dst.left = src.audio.getNumSamples() ? src.audio.getReadPointer (0) : nullptr;
        dst.right = src.audio.getNumSamples() ? src.audio.getReadPointer (1) : nullptr;
        dst.swapFadeId = swapFadeIds[i];
        dst.swapFadeLength = swapFadeLengths[i];
        const auto& tail = swapStaging[(size_t) swapBank[i]][i];
        dst.swapFadeLeft = swapFadeLengths[i] >= 2 ? tail.left() : nullptr;
        dst.swapFadeRight = swapFadeLengths[i] >= 2 ? tail.right() : nullptr;
    }
    // Sequential consistency pairs publication with process() marking entry
    // before it reads the index. Only a reader already inside could still
    // be using the preceding descriptor or its backing samples.
    published.store (next);
    retireReader();
}

void OramAudioCore::retireReader() const noexcept
{
    const auto active = audioSequence.load();
    if ((active & 1) != 0)
        while (audioSequence.load() == active)
            std::this_thread::yield();
}

void OramAudioCore::receive() const noexcept
{
    if ((middle.load() & dirty) == 0)
        return;
    reading = middle.exchange (reading) & ~dirty;
    const auto& update = progress[(size_t) reading];
    if (update.reset != reset)
        return;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        const auto& voice = update.voices[i];
        if (voice.revision != revisions[i])
            continue;
        auto& layer = layers[i];
        layer.playhead = voice.playhead;
        layer.awaitingPlayback = voice.awaitingPlayback;
        layer.smoothedLeftGain = voice.smoothedLeftGain;
        layer.smoothedRightGain = voice.smoothedRightGain;
        peaks[i] = voice.peak;
        if (recordingLayerIndex == (int) i)
        {
            layer.lengthSamples = voice.lengthSamples;
            if (update.recording < 0)
            {
                recordingLayerIndex = -1;
                overdub = false;
            }
            recordFramesRemaining = update.remaining;
        }
        keepPlayheadInRegion (layer);
    }
}

void OramAudioCore::sendProgress() noexcept
{
    progress[(size_t) writing] = render;
    writing = middle.exchange (writing | dirty) & ~dirty;
}

void OramAudioCore::adopt (const BlockState& command) noexcept
{
    if (command.serial == render.serial)
        return;
    const bool didReset = command.reset != render.reset;
    if (didReset)
    {
        limiterGain = 1.0f;
        for (auto& rf : renderFades)
            rf.position = rf.length = 0;
    }
    auto next = command;
    for (size_t i = 0; i < next.voices.size(); ++i)
    {
        auto& voice = next.voices[i];
        const auto& live = render.voices[i];
        const bool same = voice.revision == live.revision && ! didReset;
        // Stop and Overdub can both arrive before the next block. The
        // fresh take still needs its own onset and start cursor.
        const bool fresh = render.recording == (int) i && ! render.dub;
        const bool continueDub = ! fresh && command.recording == (int) i && command.dub
            && ! didReset && voice.revision == live.revision + 1
            && voice.left == live.left;
        if (same || continueDub)
        {
            voice.playhead = live.playhead;
            voice.awaitingPlayback = live.awaitingPlayback;
            voice.smoothedLeftGain = live.smoothedLeftGain;
            voice.smoothedRightGain = live.smoothedRightGain;
            if (same)
                voice.lengthSamples = live.lengthSamples;
            keepPlayheadInRegion (voice);
        }
        if (same && command.recording == (int) i)
        {
            // A control drag cannot restart a timed take that just ended.
            next.recording = render.recording;
            next.remaining = render.remaining;
        }
        if (same && render.recording == (int) i && command.recording != (int) i && ! render.dub)
            voice.playhead = regionStart (voice);

        auto& rf = renderFades[i];
        if (voice.swapFadeId != rf.adoptedId)
        {
            rf.adoptedId = voice.swapFadeId;
            if (voice.swapFadeLength >= 2 && voice.swapFadeLeft != nullptr && voice.swapFadeRight != nullptr)
            {
                const int len = juce::jmin (voice.swapFadeLength, maxSwapFadeSamples);
                std::copy_n (voice.swapFadeLeft, len, rf.tail.left());
                std::copy_n (voice.swapFadeRight, len, rf.tail.right());
                rf.length = len;
                rf.position = 0;
            }
            else
            {
                rf.length = 0;
                rf.position = 0;
            }
        }
        else if (! same && ! continueDub && voice.swapFadeLength == 0)
        {
            rf.length = 0;
            rf.position = 0;
        }
    }
    render = next;
}

// An in-place overdub can lap the reader during host Save. Keep the first
// version of each group it touches, so the entire snapshot corresponds to
// one block boundary. editLock pins both sample planes and serializes readers.
class OramAudioCore::FrozenOverdub
{
public:
    FrozenOverdub (const OramAudioCore& owner, int slot, int frames)
        : core (owner), length (frames),
          left (owner.layers[(size_t) slot].audio.getReadPointer (0)),
          right (owner.layers[(size_t) slot].audio.getReadPointer (1)),
          saved (new float[2 * (size_t) frames]),
          copied (new std::atomic<bool>[(size_t) ((frames + group - 1) / group)] {})
    {
        static_assert (std::atomic<bool>::is_always_lock_free && std::atomic<FrozenOverdub*>::is_always_lock_free);
    }

    void arm() noexcept
    {
        core.frozen.store (this);
        core.retireReader();
    }

    ~FrozenOverdub()
    {
        if (core.frozen.load() == this)
        {
            core.frozen.store (nullptr);
            core.retireReader();
        }
    }

    // The first block that preserves any samples also owns the boundary
    // between the saved take and the live one. Keep every voice in sync.
    void beginBlock (const BlockState& state) noexcept
    {
        if (anchored.load (std::memory_order_relaxed))
            return;
        for (size_t i = 0; i < cursors.size(); ++i)
            cursors[i] = state.voices[i].playhead;
        active = state.recording;
        anchored.store (true, std::memory_order_release);
    }

    void align (std::array<Layer, maxLayers>& meta, int& recording) const noexcept
    {
        // If no new block has begun, receive() already returned the last
        // completed boundary. Otherwise a later progress update may have
        // overtaken us, so use the positions before the first frozen block.
        if (anchored.load (std::memory_order_acquire))
        {
            for (size_t i = 0; i < cursors.size(); ++i)
                meta[i].playhead = cursors[i];
            recording = active;
        }
    }

    // Audio side only. The pages in saved are touched on demand. No
    // allocation, retry or wait is allowed here.
    void preserve (int position) noexcept
    {
        const auto index = position / group;
        if (copied[(size_t) index].load (std::memory_order_relaxed))
            return;
        const auto start = index * group;
        const auto count = std::min (group, length - start);
        std::copy_n (left + start, count, saved.get() + start);
        std::copy_n (right + start, count, saved.get() + length + start);
        copied[(size_t) index].store (true, std::memory_order_release);
    }

    void copy (juce::AudioBuffer<float>& dest, int start, int count) const
    {
        jassert (start % group == 0);
        auto* l = dest.getWritePointer (0);
        auto* r = dest.getWritePointer (1);
        for (int offset = 0; offset < count; offset += group)
        {
            const auto first = start + offset;
            const auto size = std::min (group, count - offset);
            // If a read observes a new sample, its release store also
            // makes the preceding preservation flag visible below.
            for (int j = 0; j < size; ++j)
            {
                l[offset + j] = readSample (left + first + j);
                r[offset + j] = readSample (right + first + j);
            }
            if (copied[(size_t) (first / group)].load (std::memory_order_acquire))
            {
                std::copy_n (saved.get() + first, size, l + offset);
                std::copy_n (saved.get() + length + first, size, r + offset);
            }
        }
    }

private:
    static constexpr int group = 32;
    std::atomic<bool> anchored { false };
    std::array<int, maxLayers> cursors {};
    int active = -1;
    const OramAudioCore& core;
    const int length;
    const float *left, *right;
    std::unique_ptr<float[]> saved;
    std::unique_ptr<std::atomic<bool>[]> copied;
    JUCE_DECLARE_NON_COPYABLE (FrozenOverdub)
};

void OramAudioCore::process (juce::AudioBuffer<float>& buffer, float inputMonitor, float loopLevel)
{
    const auto numSamples = buffer.getNumSamples();
    const auto numChannels = juce::jmin (2, buffer.getNumChannels());
    if (numSamples <= 0 || numChannels <= 0)
        return;

    audioSequence.fetch_add (1);
    adopt (commands[(size_t) published.load()]);
    auto& voicesForBlock = render.voices;
    auto* snapshot = frozen.load();
    if (snapshot != nullptr)
        snapshot->beginBlock (render);
    auto* left = buffer.getWritePointer (0);
    auto* right = buffer.getNumChannels() > 1 ? buffer.getWritePointer (1) : left;
    // Invalid samples must not reach the monitor or persist on every lap.
    cleanSamples (left, numSamples);
    if (right != left)
        cleanSamples (right, numSamples);

    const float smoothing = (float) std::exp (-1.0 / (0.005 * juce::jmax (1.0, render.rate)));

    for (auto& voice : voicesForBlock) voice.peak = 0;
    // At most two ranges per callback. A timed take can end between host
    // samples. The rest of that buffer is already playback, from frame zero.
    auto mixRange = [&] (int offset, int frames, VoiceState* capturing)
    {
        auto* fresh = render.dub ? nullptr : capturing;
        const auto anySolo = std::any_of (voicesForBlock.begin(), voicesForBlock.end(), [fresh] (const VoiceState& layer)
        {
            return &layer != fresh && layer.solo && layer.lengthSamples > 0;
        });

        struct Voice
        {
            VoiceState* layer;
            size_t slotIndex;
            int start, length, phase;
            float targetLeft, targetRight;
            float peak = 0;
        };
        std::array<Voice, maxLayers> voices;
        size_t count = 0;
        for (size_t slotIdx = 0; slotIdx < voicesForBlock.size(); ++slotIdx)
        {
            auto& layer = voicesForBlock[slotIdx];
            if (layer.lengthSamples <= 0 || &layer == fresh)
                continue;
            const auto start = regionStart (layer);
            const auto length = regionLength (layer);
            const auto phase = layer.playhead - start;
            const auto audible = anySolo ? layer.solo : ! layer.muted;
            const float targetLeft = audible ? panLeftGain (layer.pan) * layer.volume : 0.0f;
            const float targetRight = audible ? panRightGain (layer.pan) * layer.volume : 0.0f;
            // Only the first rendered range knows the final mix, including
            // mute, solo or gain edits made after import, recall or Stop.
            if (layer.awaitingPlayback)
            {
                layer.smoothedLeftGain = targetLeft;
                layer.smoothedRightGain = targetRight;
                layer.awaitingPlayback = false;
            }
            voices[count++] = { &layer, slotIdx, start, length, phase >= 0 && phase < length ? phase : 0, targetLeft, targetRight };
        }

        for (int sample = offset; sample < offset + frames; ++sample)
        {
            auto loopLeft = 0.0f;
            auto loopRight = 0.0f;
            for (size_t i = 0; i < count; ++i)
            {
                auto& voice = voices[i];
                auto& layer = *voice.layer;
                const auto phase = voice.phase;
                if (++voice.phase == voice.length)
                    voice.phase = 0;
                const auto position = voice.start + (layer.playbackReverse ? voice.length - 1 - phase : phase);
                // Read existing loop audio BEFORE writing overdub input so live
                // input neither bleeds at inputMonitor == 0 nor double-monitors.
                const auto existingL = layer.left[position];
                const auto existingR = layer.right[position];
                if (&layer == capturing)
                {
                    // Commit just this input, even on a muted track. A short
                    // loop can revisit the same cell many times in this block.
                    if (snapshot != nullptr)
                        snapshot->preserve (position);
                    writeSample (render.recordLeft + position, softCeiling (existingL + left[sample] * 0.7f));
                    writeSample (render.recordRight + position, softCeiling (existingR + right[sample] * 0.7f));
                }

                layer.smoothedLeftGain = voice.targetLeft + (layer.smoothedLeftGain - voice.targetLeft) * smoothing;
                layer.smoothedRightGain = voice.targetRight + (layer.smoothedRightGain - voice.targetRight) * smoothing;
                auto& swapFade = renderFades[voice.slotIndex];
                if (voice.targetLeft == 0.0f && voice.targetRight == 0.0f
                    && layer.smoothedLeftGain < 1.0e-5f && layer.smoothedRightGain < 1.0e-5f)
                {
                    swapFade.position = swapFade.length;
                    continue;
                }

                const auto gain = loopFadeGain (layer, phase, voice.length);
                auto rawL = existingL * gain;
                auto rawR = existingR * gain;
                if (swapFade.position < swapFade.length)
                {
                    const float t = (float) swapFade.position / (float) (swapFade.length - 1);
                    const float ramp = t * t * (3.0f - 2.0f * t);
                    rawL = swapFade.tail.left()[swapFade.position] * (1.0f - ramp) + rawL * ramp;
                    rawR = swapFade.tail.right()[swapFade.position] * (1.0f - ramp) + rawR * ramp;
                    ++swapFade.position;
                }
                const auto l = rawL * layer.smoothedLeftGain;
                const auto r = rawR * layer.smoothedRightGain;
                loopLeft += l;
                loopRight += r;
                voice.peak = juce::jmax (voice.peak, std::abs (l), std::abs (r));
            }

            if (numChannels == 1)
                left[sample] = left[sample] * inputMonitor + (loopLeft + loopRight) * (0.5f * loopLevel);
            else
            {
                left[sample] = left[sample] * inputMonitor + loopLeft * loopLevel;
                right[sample] = right[sample] * inputMonitor + loopRight * loopLevel;
            }
        }

        for (size_t i = 0; i < count; ++i)
        {
            voices[i].layer->playhead = voices[i].start + voices[i].phase;
            auto& peak = voices[i].layer->peak;
            peak = juce::jmax (peak, voices[i].peak);
        }
    };

    int captured = 0;
    if (render.recording >= 0)
    {
        auto& layer = voicesForBlock[(size_t) render.recording];
        captured = juce::jmin (numSamples, render.remaining);
        if (! render.dub)
        {
            layer.peak = buffer.getMagnitude (0, captured);
            std::copy_n (left, captured, render.recordLeft + layer.lengthSamples);
            std::copy_n (right, captured, render.recordRight + layer.lengthSamples);
            layer.lengthSamples += captured;
        }
        mixRange (0, captured, &layer);
        render.remaining -= captured;
        if (render.remaining == 0)
        {
            if (! render.dub)
                layer.playhead = regionStart (layer);
            render.recording = -1;
        }
    }
    if (captured < numSamples)
        mixRange (captured, numSamples - captured, nullptr);

    // Wait-free, lookahead-free 0.95 / 150 ms master peak limiter matching Python Mixer.
    {
        constexpr float threshold = 0.95f;
        constexpr double releaseSeconds = 0.15;
        float peak = 0.0f;
        for (int i = 0; i < numSamples; ++i)
        {
            const float mag = numChannels == 1 ? std::abs (left[i])
                                               : juce::jmax (std::abs (left[i]), std::abs (right[i]));
            if (mag > peak)
                peak = mag;
        }
        if (! std::isfinite (peak))
        {
            cleanSamples (left, numSamples);
            if (right != left)
                cleanSamples (right, numSamples);
            peak = 0.0f;
            for (int i = 0; i < numSamples; ++i)
            {
                const float mag = numChannels == 1 ? std::abs (left[i])
                                                   : juce::jmax (std::abs (left[i]), std::abs (right[i]));
                if (mag > peak)
                    peak = mag;
            }
        }

        const float previous = limiterGain;
        int rampEnd = numSamples;
        float target = 1.0f;
        if (peak * previous > threshold)
        {
            target = threshold / peak;
            for (int i = 0; i < numSamples; ++i)
            {
                const float mag = numChannels == 1 ? std::abs (left[i])
                                                   : juce::jmax (std::abs (left[i]), std::abs (right[i]));
                if (mag * previous > threshold)
                {
                    rampEnd = i;
                    break;
                }
            }
        }
        else
        {
            const double release = std::exp (-(double) numSamples / (releaseSeconds * juce::jmax (1.0, render.rate)));
            target = (float) (1.0 - (1.0 - (double) previous) * release);
            if (peak > 0.0f)
                target = std::min (target, threshold / peak);
            target = juce::jlimit (previous, 1.0f, target);
            if (target > 0.9999f)
                target = 1.0f;
        }

        if (! (previous == 1.0f && target == 1.0f))
        {
            const float slope = rampEnd > 0 ? (target - previous) / (float) rampEnd : 0.0f;
            for (int i = 0; i < numSamples; ++i)
            {
                const float g = i < rampEnd ? (previous + slope * (float) i) : target;
                left[i] = juce::jlimit (-threshold, threshold, left[i] * g);
                if (right != left)
                    right[i] = juce::jlimit (-threshold, threshold, right[i] * g);
            }
            limiterGain = target;
        }
    }

    for (int channel = 2; channel < buffer.getNumChannels(); ++channel)
        buffer.clear (channel, 0, numSamples);
    sendProgress();
    audioSequence.fetch_add (1);
}

void OramAudioCore::selectLayer (int oneBasedLayer)
{
    const ScopedState lock (*this);
    selectedLayerIndex = juce::jlimit (0, maxLayers - 1, oneBasedLayer - 1);
}

int OramAudioCore::selectedLayer() const
{
    const ScopedState lock (*this);
    return selectedLayerIndex + 1;
}

//==============================================================================
void OramAudioCore::beginHistory (HistoryEntry* history, bool includesAudio, size_t slotCount) const
{
    if (history == nullptr)
        return;
    *history = HistoryEntry {};
    history->includesAudio = includesAudio;
    history->slots.resize (slotCount); // allocated here, filled under the lock
}

void OramAudioCore::takeLayerInto (HistoryEntry* history, size_t position, int index, Layer& live)
{
    // O(1): the entry takes the live buffer; the live layer is left holding the
    // entry's empty buffer for the caller to replace
    auto& slot = history->slots[position];
    slot.index = index;
    copyScalars (slot.layer, live);
    std::swap (slot.layer.audio, live.audio);
}

void OramAudioCore::compactLayer (Layer& layer)
{
    if (layer.audio.getNumSamples() == layer.lengthSamples)
        return;
    if (layer.lengthSamples <= 0)
    {
        layer.audio = juce::AudioBuffer<float>();
        return;
    }
    juce::AudioBuffer<float> exact (2, layer.lengthSamples);
    for (int ch = 0; ch < 2; ++ch)
        exact.copyFrom (ch, 0, layer.audio, ch, 0, layer.lengthSamples);
    layer.audio = std::move (exact);
}

void OramAudioCore::compactHistory (HistoryEntry* history)
{
    // record/clear/edit hand the entry a buffer that may have the full record
    // capacity; trim it to the audio it holds so history memory tracks content
    if (history == nullptr)
        return;
    for (auto& slot : history->slots)
        compactLayer (slot.layer);
}

bool OramAudioCore::startRecordingSelected (bool shouldOverdub, double duration, HistoryEntry* history)
{
    const juce::ScopedLock edit (editLock);

    int slot = 0, length = 0, capacity = 0, maxSamples = 0;
    {
        const ScopedState lock (*this);
        if (recordingLayerIndex >= 0 || maxRecordSamples <= 0)
            return false;
        slot = selectedLayerIndex;
        length = layers[(size_t) slot].lengthSamples;
        capacity = layers[(size_t) slot].audio.getNumSamples();
        maxSamples = maxRecordSamples;
    }

    const bool isOverdub = shouldOverdub && length > 0;
    const int frames = duration > 0.0
        ? juce::jlimit (1, maxSamples, juce::roundToInt (juce::jmin (duration, maxRecordSeconds) * sampleRate))
        : maxSamples;

    // Reserve recording storage outside the control critical section.
    beginHistory (history, true, 1);
    juce::AudioBuffer<float> fresh;
    if (isOverdub)
    {
        if (history != nullptr)
        {
            // overdub mixes into the live buffer, so the entry needs a copy;
            // editLock keeps other writers out and nothing is recording yet
            auto& saved = history->slots[0].layer.audio;
            saved.setSize (2, length);
            for (int ch = 0; ch < 2; ++ch)
                saved.copyFrom (ch, 0, layers[(size_t) slot].audio, ch, 0, length);
        }
    }
    else if (history != nullptr || capacity < frames)
    {
        fresh.setSize (2, frames);
    }

    {
        const ScopedState lock (*this);
        auto& layer = layers[(size_t) slot];
        if (history != nullptr)
        {
            history->sampleRate = sampleRate;
            history->selectedLayer = selectedLayerIndex;
            if (isOverdub)
            {
                history->slots[0].index = slot;
                copyScalars (history->slots[0].layer, layer);
            }
            else
            {
                takeLayerInto (history, 0, slot, layer);
            }
        }

        if (! isOverdub)
        {
            if (fresh.getNumSamples() > 0)
                std::swap (layer.audio, fresh);
            layer.lengthSamples = 0;
            layer.playhead = 0;
            resetLayerMetadata (layer);
            swapFadeLengths[(size_t) slot] = 0;
        }

        // Only record admission takes writable views, under editLock.
        recordLeft = layer.audio.getWritePointer (0);
        recordRight = layer.audio.getWritePointer (1);
        recordingLayerIndex = slot;
        ++revisions[(size_t) slot];
        recordFramesRemaining = frames;
        overdub = isOverdub;
    }

    compactHistory (history);
    return true;
}

void OramAudioCore::stopRecording()
{
    const ScopedState lock (*this);
    finishRecording();
}

void OramAudioCore::finishRecording() noexcept
{
    if (recordingLayerIndex < 0)
        return;
    // Close admission first. The last block can have appended samples
    // between entry to this control operation and the stop publication.
    publish (true);
    receive();
    if (recordingLayerIndex >= 0 && ! overdub)
    {
        auto& layer = layers[(size_t) recordingLayerIndex];
        layer.playhead = regionStart (layer);
    }
    recordingLayerIndex = -1;
    recordFramesRemaining = 0;
    overdub = false;
}

bool OramAudioCore::clearSelectedLayer (HistoryEntry* history)
{
    const juce::ScopedLock edit (editLock);
    beginHistory (history, true, 1);
    {
        const ScopedState lock (*this);
        const auto slot = selectedLayerIndex;
        auto& layer = layers[(size_t) slot];
        if (layer.lengthSamples <= 0 && recordingLayerIndex != slot)
            return false;

        if (recordingLayerIndex == slot)
        {
            finishRecording();
        }

        ++revisions[(size_t) slot];
        swapFadeLengths[(size_t) slot] = 0;
        if (history != nullptr)
        {
            history->sampleRate = sampleRate;
            history->selectedLayer = selectedLayerIndex;
            takeLayerInto (history, 0, slot, layer);
        }
        // without history the buffer stays as record capacity for the next take
        layer.lengthSamples = 0;
        layer.playhead = 0;
        resetLayerMetadata (layer);
    }
    compactHistory (history);
    return true;
}

void OramAudioCore::toggleMuteSelected()
{
    const ScopedState lock (*this);
    auto& layer = layers[(size_t) selectedLayerIndex];
    if (layer.lengthSamples > 0)
        layer.muted = ! layer.muted;
}

void OramAudioCore::toggleSoloSelected()
{
    const ScopedState lock (*this);
    auto& layer = layers[(size_t) selectedLayerIndex];
    if (layer.lengthSamples <= 0)
        return;

    const auto wasSolo = layer.solo;
    for (auto& other : layers)
        other.solo = false;
    layer.solo = ! wasSolo;
}

void OramAudioCore::setSelectedVolume (float volume)
{
    const ScopedState lock (*this);
    layers[(size_t) selectedLayerIndex].volume = std::isfinite (volume) ? juce::jlimit (0.0f, 2.0f, volume) : 1.0f;
}

void OramAudioCore::setSelectedPan (float pan)
{
    const ScopedState lock (*this);
    layers[(size_t) selectedLayerIndex].pan = std::isfinite (pan) ? juce::jlimit (-1.0f, 1.0f, pan) : 0.0f;
}

bool OramAudioCore::setSelectedLoopRegion (double startPct, double endPct, bool enabled)
{
    const ScopedState lock (*this);
    auto& layer = layers[(size_t) selectedLayerIndex];
    if (layer.lengthSamples <= 0 || ! std::isfinite (startPct) || ! std::isfinite (endPct))
        return false;
    const auto start = markerFrame (startPct, layer.lengthSamples);
    const auto end = markerFrame (endPct, layer.lengthSamples);
    if (start >= end)
        return false;
    layer.loopStart = start;
    layer.loopEnd = end;
    layer.loopEnabled = enabled;
    clampLoopFades (layer);
    keepPlayheadInRegion (layer);
    return true;
}

void OramAudioCore::setSelectedLoopFades (float fadeInPct, float fadeOutPct)
{
    const ScopedState lock (*this);
    auto& layer = layers[(size_t) selectedLayerIndex];
    if (layer.lengthSamples <= 0)
        return;
    if (! std::isfinite (fadeInPct)) fadeInPct = 0.0f;
    if (! std::isfinite (fadeOutPct)) fadeOutPct = 0.0f;

    layer.loopFadeIn = markerFrame (fadeInPct, layer.lengthSamples);
    layer.loopFadeOut = markerFrame (fadeOutPct, layer.lengthSamples);
    if (! layer.loopEnabled && (layer.loopFadeIn > 0 || layer.loopFadeOut > 0))
    {
        layer.loopStart = 0;
        layer.loopEnd = layer.lengthSamples;
        layer.loopEnabled = true;
    }
    clampLoopFades (layer);
}

void OramAudioCore::setSelectedPlaybackReverse (bool enabled)
{
    const ScopedState lock (*this);
    auto& layer = layers[(size_t) selectedLayerIndex];
    if (layer.lengthSamples > 0)
        layer.playbackReverse = enabled;
}

bool OramAudioCore::selectedPlaybackReverse() const
{
    const ScopedState lock (*this);
    return layers[(size_t) selectedLayerIndex].playbackReverse;
}

//==============================================================================
bool OramAudioCore::reverseSelected (HistoryEntry* history)
{
    juce::AudioBuffer<float> work;
    EditTarget target {};
    int length = 0;
    if (! snapshotSelectedAudio (work, length, target))
        return false;

    for (int channel = 0; channel < 2; ++channel)
    {
        auto* data = work.getWritePointer (channel);
        std::reverse (data, data + length);
    }
    return writeBackSelectedAudio (work, length, target, true, history);
}

bool OramAudioCore::changeSelectedSpeed (float speed, HistoryEntry* history)
{
    juce::AudioBuffer<float> work;
    EditTarget target {};
    int length = 0;
    if (! snapshotSelectedAudio (work, length, target))
        return false;

    speed = std::isfinite (speed) ? juce::jlimit (0.25f, 4.0f, speed) : 1.0f;
    double step = 1.0;
    const auto newLength = convertedLength (length, 1.0 / speed, maxSamplesFor (target.rate), step);
    juce::AudioBuffer<float> resampled (2, newLength);
    for (int channel = 0; channel < 2; ++channel)
        resample (work.getReadPointer (channel), length, resampled.getWritePointer (channel), newLength, step, true);

    return writeBackSelectedAudio (resampled, newLength, target, true, history);
}

namespace
{
using Filter = OramAudioCore::Filter;

void filterLoop (juce::AudioBuffer<float>& audio, Filter type, double cutoffHz, double resonance, double rate)
{
    // Default low/high passes are zero phase. A requested Q is the peak
    // of a single RBJ section, so running it twice would exaggerate it.
    const bool highpass = type == Filter::highpass;
    const bool bandpass = type == Filter::bandpass;
    const bool zeroPhase = ! bandpass && ! (resonance > 0.0);
    const double q = zeroPhase ? std::sqrt (0.5)
                    : resonance > 0.0 ? juce::jlimit (0.1, 12.0, resonance) : 1.2;
    const double cutoff = std::min (std::max (20.0, cutoffHz), 0.49 * rate);
    auto w0 = juce::MathConstants<double>::twoPi * cutoff / rate;
    if (zeroPhase)
    {
        // Compensate for squaring the magnitude so the combined corner
        // stays at -3 dB in the bilinear-prewarped domain.
        const double shift = std::pow (std::sqrt (2.0) - 1.0, 0.25);
        w0 = 2.0 * std::atan (std::tan (w0 * 0.5) * (highpass ? shift : 1.0 / shift));
    }

    const double cosine = std::cos (w0);
    const double alpha = std::sin (w0) / (2.0 * q);
    const double a0 = 1.0 + alpha;
    const double a1 = -2.0 * cosine / a0;
    const double a2 = (1.0 - alpha) / a0;
    const double b0 = (bandpass ? alpha : 0.5 * (1.0 + (highpass ? cosine : -cosine))) / a0;
    const double b1 = bandpass ? 0.0 : (highpass ? -2.0 : 2.0) * b0;
    const double b2 = bandpass ? -b0 : b0;

    // Each pass begins in the loop's steady state, even for a single
    // frame. Let the slowest pole decay for 20 time constants. Keep the
    // coefficients and delay registers in double precision at low corners.
    const auto discriminant = a1 * a1 - 4.0 * a2;
    const auto radius = discriminant < 0.0 ? std::sqrt (a2) : 0.5 * (std::abs (a1) + std::sqrt (discriminant));
    const int rawWarmup = (int) std::ceil (-10.0 / std::log (juce::jlimit (1.0e-9, 1.0 - 1.0e-7, radius)));
    const int warmup = std::min (rawWarmup, static_cast<int> (2.0 * rate));
    const int length = audio.getNumSamples();
    const double dcGain = (b0 + b1 + b2) / (1.0 + a1 + a2);
    auto pass = [=] (float* data, bool backwards)
    {
        const double x0 = data[backwards ? (warmup > 0 ? (warmup - 1) % length : length - 1)
                                         : (warmup > 0 ? length - 1 - ((warmup - 1) % length) : 0)];
        const double y0 = dcGain * x0;
        double z1 = y0 - b0 * x0;
        double z2 = b2 * x0 - a2 * y0;
        auto tick = [&] (double x)
        {
            const double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        };
        for (int i = warmup; i > 0; --i)
        {
            const auto index = (i - 1) % length;
            tick (data[backwards ? index : length - 1 - index]);
        }
        for (int i = 0; i < length; ++i)
        {
            auto& sample = data[backwards ? length - 1 - i : i];
            sample = (float) tick (sample);
        }
    };

    for (int channel = 0; channel < 2; ++channel)
    {
        auto* data = audio.getWritePointer (channel);
        pass (data, false);
        if (zeroPhase)
            pass (data, true);
    }
    if (highpass)
        audio.applyGain (0.85f);
}

void guardEffectPeak (juce::AudioBuffer<float>& audio)
{
    for (int ch = 0; ch < audio.getNumChannels(); ++ch)
        cleanSamples (audio.getWritePointer (ch), audio.getNumSamples());
    // One gain for both channels. Resonant peaks and overlapping reverb
    // tails can otherwise grow without bound across successive edits.
    const auto peak = audio.getMagnitude (0, audio.getNumSamples());
    if (peak > 1.0f)
        audio.applyGain (1.0f / peak);
}
}

bool OramAudioCore::filterSelected (Filter type, float cutoffHz, float resonance, HistoryEntry* history)
{
    juce::AudioBuffer<float> work;
    int length = 0;
    EditTarget target {};
    if (! snapshotSelectedAudio (work, length, target))
        return false;
    const juce::ScopedNoDenormals noDenormals;
    filterLoop (work, type, cutoffHz, resonance, target.rate);
    guardEffectPeak (work);
    return writeBackSelectedAudio (work, length, target, false, history);
}

bool OramAudioCore::reverbSelected (float wet, HistoryEntry* history, Decay decay, float width, bool distant)
{
    juce::AudioBuffer<float> work;
    int length = 0;
    EditTarget target {};
    if (! snapshotSelectedAudio (work, length, target))
        return false;

    wet = std::isfinite (wet) ? juce::jlimit (0.0f, 1.0f, wet) : 0.0f;
    if (wet == 0.0f && ! distant)
        return true;
    width = std::isfinite (width) ? juce::jlimit (0.0f, 2.0f, width) : 1.0f;

    // Match the daemon's damped combs, diffusion, predelay and decay
    // presets. Render past the end and fold the tail into the next laps.
    const juce::ScopedNoDenormals noDenormals;
    const double scale = target.rate / 44100.0;
    constexpr int combBase[] = { 1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617 };
    constexpr int apBase[] = { 556, 441, 341, 225 };
    struct Room { float feedback, damping; double tail; };
    const auto room = decay == Decay::shortRoom ? Room { 0.72f, 0.45f, 0.8 }
                    : decay == Decay::longRoom ? Room { 0.86f, 0.22f, 3.2 }
                    : Room { 0.80f, 0.32f, 1.6 };
    const int predelay = (int) (0.012 * target.rate);
    const int total = length + (int) (room.tail * target.rate);
    const auto theta = wet * juce::MathConstants<float>::halfPi;
    const float dryGain = wet >= 1.0f ? 0.0f : std::cos (theta);
    const float wetGain = std::sin (theta);
    // Reuse one plane for the usual full-width wash. Only a width change
    // needs both wet channels at once for the mid/side mix.
    const bool adjustWidth = ! juce::exactlyEqual (width, 1.0f);
    std::vector<float> line, sum, wetLeft;
    for (int channel = 0; channel < 2; ++channel)
    {
        const auto* data = work.getReadPointer (channel);
        sum.assign ((size_t) total, 0.0f);
        const int spread = channel == 1 ? 23 : 0;
        for (int base : combBase)
        {
            const int delay = juce::jmax (1, juce::roundToInt ((base + spread) * scale));
            line.assign ((size_t) delay, 0.0f);
            int index = 0;
            float damped = 0;
            for (int i = predelay; i < total; ++i)
            {
                auto& cell = line[(size_t) index];
                damped = (1.0f - room.damping) * cell + room.damping * damped;
                const auto input = i < predelay + length ? data[i - predelay] : 0.0f;
                cell = input + room.feedback * damped;
                sum[(size_t) i] += cell / (float) std::size (combBase);
                if (++index == delay) index = 0;
            }
        }
        for (int base : apBase)
        {
            const int delay = juce::jmax (1, juce::roundToInt ((base + spread) * scale));
            line.assign ((size_t) delay, 0.0f);
            int index = 0;
            for (int i = predelay; i < total; ++i)
            {
                auto& cell = line[(size_t) index];
                auto& sample = sum[(size_t) i];
                const float y = cell - 0.5f * sample;
                cell = sample + 0.5f * y;
                sample = y;
                if (++index == delay) index = 0;
            }
        }
        for (int start = length; start < total; start += length)
            juce::FloatVectorOperations::add (sum.data(), sum.data() + start, std::min (length, total - start));
        if (! adjustWidth)
        {
            work.applyGain (channel, 0, length, dryGain);
            work.addFrom (channel, 0, sum.data(), length, wetGain);
        }
        else if (channel == 0)
            wetLeft.assign (sum.begin(), sum.begin() + length);
    }

    if (adjustWidth)
    {
        auto* left = work.getWritePointer (0);
        auto* right = work.getWritePointer (1);
        for (size_t i = 0; i < wetLeft.size(); ++i)
        {
            const auto mid = (wetLeft[i] + sum[i]) * 0.5f;
            const auto side = (wetLeft[i] - sum[i]) * (0.5f * width);
            left[i] = left[i] * dryGain + (mid + side) * wetGain;
            right[i] = right[i] * dryGain + (mid - side) * wetGain;
        }
    }
    if (distant)
    {
        work.applyGain (0.4f);
        filterLoop (work, Filter::lowpass, 3000.0, 0.0, target.rate);
    }
    guardEffectPeak (work);
    return writeBackSelectedAudio (work, length, target, false, history);
}

bool OramAudioCore::fadeSelected (bool fadeIn, double seconds, HistoryEntry* history)
{
    juce::AudioBuffer<float> work;
    EditTarget target {};
    int length = 0;
    if (! snapshotSelectedAudio (work, length, target))
        return false;

    if (! std::isfinite (seconds) || seconds <= 0.0)
        return true;
    const int fadeSamples = (int) std::min ((double) length, seconds * target.rate);
    if (fadeSamples == 0)
        return true;
    for (int sample = 0; sample < fadeSamples; ++sample)
    {
        const auto x = (float) (fadeIn ? sample : fadeSamples - 1 - sample) / (float) juce::jmax (1, fadeSamples - 1);
        const auto gain = x * x * (3.0f - 2.0f * x);
        const auto position = fadeIn ? sample : length - fadeSamples + sample;
        work.setSample (0, position, work.getSample (0, position) * gain);
        work.setSample (1, position, work.getSample (1, position) * gain);
    }
    return writeBackSelectedAudio (work, length, target, false, history);
}

bool OramAudioCore::trimSelected (bool trimStart, std::optional<double> seconds, HistoryEntry* history)
{
    juce::AudioBuffer<float> work;
    EditTarget target {};
    int length = 0;
    if (! snapshotSelectedAudio (work, length, target))
        return false;

    int trimSamples = 0;
    if (seconds)
    {
        if (! std::isfinite (*seconds) || *seconds < 0.0 || *seconds * target.rate >= length)
            return false;
        trimSamples = juce::roundToInt (*seconds * target.rate);
        if (trimSamples >= length)
            return false;
    }
    else
    {
        // The daemon's unqualified trim means silence removal. Preserve a
        // 100-frame margin and avoid erasing a quiet or very short take.
        const auto* left = work.getReadPointer (0);
        const auto* right = work.getReadPointer (1);
        while (trimSamples < length)
        {
            const int at = trimStart ? trimSamples : length - 1 - trimSamples;
            if (std::max (std::abs (left[at]), std::abs (right[at])) > 0.01f)
                break;
            ++trimSamples;
        }
        if (trimSamples == length)
            return true;
        trimSamples = std::max (0, trimSamples - 100);
    }
    if (trimSamples == 0)
        return true;
    const auto newLength = length - trimSamples;
    juce::AudioBuffer<float> trimmed (2, newLength);
    for (int channel = 0; channel < 2; ++channel)
        trimmed.copyFrom (channel, 0, work, channel, trimStart ? trimSamples : 0, newLength);
    return writeBackSelectedAudio (trimmed, newLength, target, true, history);
}

void OramAudioCore::silenceAll()
{
    const ScopedState lock (*this);
    finishRecording();
    ++reset;
    swapFadeLengths.fill (0);
    for (auto& layer : layers)
    {
        layer.playhead = regionStart (layer);
        layer.solo = false;
        // Emergency silence bypasses the ordinary mute ramp.
        layer.smoothedLeftGain = layer.smoothedRightGain = 0.0f;
        if (layer.lengthSamples > 0)
            layer.muted = true;
    }
}

bool OramAudioCore::resetAll (HistoryEntry* history)
{
    const juce::ScopedLock edit (editLock);
    beginHistory (history, true, (size_t) maxLayers);
    bool hadAudio = false;
    {
        const ScopedState lock (*this);
        finishRecording();
        if (history != nullptr)
        {
            history->sampleRate = sampleRate;
            history->selectedLayer = selectedLayerIndex;
        }
        for (size_t i = 0; i < layers.size(); ++i)
        {
            auto& layer = layers[i];
            hadAudio = hadAudio || layer.lengthSamples > 0;
            ++revisions[i];
            swapFadeLengths[i] = 0;
            if (history != nullptr)
                takeLayerInto (history, i, (int) i, layer);
            layer.lengthSamples = 0;
            layer.playhead = 0;
            resetLayerMetadata (layer);
        }
        recordingLayerIndex = -1;
        overdub = false;
    }
    compactHistory (history);
    return hadAudio;
}

//==============================================================================
int OramAudioCore::loadAudioToFirstEmpty (const juce::AudioBuffer<float>& source, double sourceSampleRate, HistoryEntry* history)
{
    const auto sourceSamples = source.getNumSamples();
    if (sourceSamples <= 0 || source.getNumChannels() <= 0)
        return 0;

    const juce::ScopedLock edit (editLock);

    int targetIndex = -1;
    {
        const ScopedState lock (*this);
        for (int i = 0; i < maxLayers; ++i)
        {
            if (layers[(size_t) i].lengthSamples <= 0 && i != recordingLayerIndex)
            {
                targetIndex = i;
                break;
            }
        }
    }
    if (targetIndex < 0)
        return 0;

    // sampleRate only changes in prepare(), which needs editLock
    const double rate = sampleRate;
    const int maxSamples = maxRecordSamples > 0 ? maxRecordSamples : maxSamplesFor (rate);
    if (! std::isfinite (sourceSampleRate) || sourceSampleRate < 1.0 || sourceSampleRate > 768000.0)
        return 0;
    const bool needsResample = std::abs (sourceSampleRate - rate) > 1.0e-6;
    double step = 1.0;
    const auto targetSamples = needsResample
        ? convertedLength (sourceSamples, rate / sourceSampleRate, maxSamples, step)
        : juce::jmin (maxSamples, sourceSamples);

    juce::AudioBuffer<float> loaded (2, targetSamples);
    for (int ch = 0; ch < 2; ++ch)
    {
        const auto sourceChannel = juce::jmin (ch, source.getNumChannels() - 1);
        if (needsResample)
            resample (source.getReadPointer (sourceChannel), sourceSamples, loaded.getWritePointer (ch), targetSamples, step, true);
        else
            loaded.copyFrom (ch, 0, source, sourceChannel, 0, targetSamples);
        cleanSamples (loaded.getWritePointer (ch), targetSamples);
    }

    beginHistory (history, true, 1);
    {
        const ScopedState lock (*this);
        auto& layer = layers[(size_t) targetIndex];
        if (history != nullptr)
        {
            history->sampleRate = sampleRate;
            history->selectedLayer = selectedLayerIndex;
            takeLayerInto (history, 0, targetIndex, layer);
        }
        std::swap (layer.audio, loaded); // the replaced buffer is freed after the lock
        ++revisions[(size_t) targetIndex];
        swapFadeLengths[(size_t) targetIndex] = 0;
        layer.lengthSamples = targetSamples;
        layer.playhead = 0;
        layer.muted = false;
        layer.loopEnabled = false;
        layer.loopStart = 0;
        layer.loopEnd = 0;
        layer.loopFadeIn = 0;
        layer.loopFadeOut = 0;
        layer.playbackReverse = false;
        layer.awaitingPlayback = true;
        peaks[(size_t) targetIndex] = 0;
    }
    compactHistory (history);
    return targetIndex + 1;
}

//==============================================================================
OramAudioCore::HistoryEntry OramAudioCore::captureControls() const
{
    HistoryEntry entry;
    entry.includesAudio = false;
    entry.slots.resize ((size_t) maxLayers);

    const ScopedState lock (*this);
    entry.sampleRate = sampleRate;
    entry.selectedLayer = selectedLayerIndex;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        entry.slots[i].index = (int) i;
        copyControls (entry.slots[i].layer, layers[i]);
    }
    return entry;
}

bool OramAudioCore::applyHistory (HistoryEntry& entry)
{
    if (entry.isEmpty())
        return false;

    const juce::ScopedLock edit (editLock);

    // bring an entry recorded before a host rate change to the current rate,
    // outside the state lock
    const double rate = sampleRate;
    if (entry.sampleRate > 0.0 && ! juce::exactlyEqual (entry.sampleRate, rate))
    {
        for (auto& slot : entry.slots)
        {
            if (entry.includesAudio)
                convertLayerRate (slot.layer, entry.sampleRate, rate);
            else
                for (auto* point : { &slot.layer.loopStart, &slot.layer.loopEnd, &slot.layer.loopFadeIn, &slot.layer.loopFadeOut })
                    *point = juce::roundToInt (*point * (rate / entry.sampleRate));
        }
        entry.sampleRate = rate;
    }

    {
        const ScopedState lock (*this);
        // Stop may publish a descriptor. Close capture before touching
        // ANY slot, so a grouped history step becomes audible all at once.
        if (entry.includesAudio && recordingLayerIndex >= 0
            && std::any_of (entry.slots.begin(), entry.slots.end(), [this] (const auto& slot)
                { return slot.index == recordingLayerIndex; }))
            finishRecording();
        const int maxSamples = maxRecordSamples > 0 ? maxRecordSamples : maxSamplesFor (rate);
        for (auto& slot : entry.slots)
        {
            if (slot.index < 0 || slot.index >= maxLayers)
                continue;
            auto& live = layers[(size_t) slot.index];
            if (entry.includesAudio)
            {
                captureSwapTail ((size_t) slot.index, live, slot.layer.lengthSamples);
                if (live.lengthSamples == 0)
                    live.awaitingPlayback = true;
                std::swap (live.audio, slot.layer.audio);
                std::swap (live.lengthSamples, slot.layer.lengthSamples);
                ++revisions[(size_t) slot.index];
            }
            swapControls (live, slot.layer);
            // the live playhead keeps running so the layer stays in time with the rest
            slot.layer.playhead = live.playhead;
            sanitizeLayer (live, maxSamples);
        }
        std::swap (selectedLayerIndex, entry.selectedLayer);
        selectedLayerIndex = juce::jlimit (0, maxLayers - 1, selectedLayerIndex);
    }
    // the entry now holds the replaced live buffers, which may be full record
    // capacity: trim them before they sit on the undo/redo stack
    if (entry.includesAudio)
        compactHistory (&entry);
    return true;
}

//==============================================================================
std::array<OramAudioCore::LayerView, OramAudioCore::maxLayers> OramAudioCore::snapshot() const
{
    const ScopedState lock (*this);

    std::array<LayerView, maxLayers> result;
    for (int i = 0; i < maxLayers; ++i)
    {
        const auto& layer = layers[(size_t) i];
        auto& view = result[(size_t) i];
        view.slot = i + 1;
        view.revision = revisions[(size_t) i];
        view.peak = layer.lengthSamples > 0 ? peaks[(size_t) i] : 0;
        if (layer.lengthSamples > 0)
        {
            const auto frame = layer.playbackReverse ? regionEnd (layer) - 1 - (layer.playhead - regionStart (layer))
                                                    : layer.playhead;
            view.playheadPct = 100.0 * frame / layer.lengthSamples;
        }
        view.empty = layer.lengthSamples <= 0;
        view.muted = layer.muted;
        view.solo = layer.solo;
        view.recording = recordingLayerIndex == i;
        view.volume = layer.volume;
        view.pan = layer.pan;
        view.playbackReverse = layer.playbackReverse;
        view.durationSeconds = sampleRate > 0.0 ? (double) layer.lengthSamples / sampleRate : 0.0;
        view.loopEnabled = layer.loopEnabled;
        view.loopStartPct = layer.lengthSamples > 0 ? (double) regionStart (layer) / (double) layer.lengthSamples * 100.0 : 0.0;
        view.loopEndPct = layer.lengthSamples > 0 ? (double) regionEnd (layer) / (double) layer.lengthSamples * 100.0 : 100.0;
        view.loopFadeInPct = layer.lengthSamples > 0 ? (double) layer.loopFadeIn / (double) layer.lengthSamples * 100.0 : 0.0;
        view.loopFadeOutPct = layer.lengthSamples > 0 ? (double) layer.loopFadeOut / (double) layer.lengthSamples * 100.0 : 0.0;
    }
    return result;
}

bool OramAudioCore::copyLayerAudio (int oneBasedLayer, juce::AudioBuffer<float>& dest) const
{
    const juce::ScopedLock edit (editLock);
    const auto slot = (size_t) juce::jlimit (0, maxLayers - 1, oneBasedLayer - 1);
    int length = 0;
    bool recording = false;
    {
        const ScopedState lock (*this);
        length = layers[slot].lengthSamples;
        recording = overdub && recordingLayerIndex == (int) slot;
    }
    dest.setSize (2, length, false, false, true);
    if (recording)
    {
        FrozenOverdub snapshot (*this, (int) slot, length);
        snapshot.arm();
        snapshot.copy (dest, 0, length);
    }
    else if (length > 0)
        for (int ch = 0; ch < 2; ++ch)
            dest.copyFrom (ch, 0, layers[slot].audio, ch, 0, length);
    return length > 0;
}

void OramAudioCore::writeStateToStream (juce::OutputStream& stream) const
{
    // Fresh captures append after the published prefix. An overdub needs
    // a coherent copy of both planes before the stream accepts either.
    const juce::ScopedLock edit (editLock);

    std::array<Layer, maxLayers> meta;
    double rate = 0.0;
    int selected = 0, recording = -1;
    int dubSlot = -1, dubLength = 0;
    {
        const ScopedState lock (*this);
        if (recordingLayerIndex >= 0 && overdub)
        {
            dubSlot = recordingLayerIndex;
            dubLength = layers[(size_t) dubSlot].lengthSamples;
        }
    }
    // editLock pins the sample storage. Reserve snapshot space outside
    // stateLock. Stop may still finish a take during this allocation.
    std::optional<FrozenOverdub> snapshot;
    if (dubSlot >= 0)
        snapshot.emplace (*this, dubSlot, dubLength);
    {
        const ScopedState lock (*this);
        if (snapshot && recordingLayerIndex == dubSlot)
        {
            snapshot->arm();
            receive();
        }
        else
            dubSlot = -1;
        rate = sampleRate;
        selected = selectedLayerIndex;
        recording = recordingLayerIndex;
        for (size_t i = 0; i < layers.size(); ++i)
            copyScalars (meta[i], layers[i]);
        if (dubSlot >= 0)
            snapshot->align (meta, recording);
    }

    // Reserve the host payload once. In particular, growing a stream for
    // each successive plane can briefly retain two nearly complete mixes.
    auto* memory = dynamic_cast<juce::MemoryOutputStream*> (&stream);
    if (memory != nullptr)
    {
        size_t reserve = (size_t) memory->getPosition() + 256;
        for (const auto& layer : meta)
            reserve += 2 * sizeof (float) * (size_t) layer.lengthSamples;
        // During capture the payload grows on every block. Geometric
        // capacities let the allocator reuse pages across repeated saves.
        if (recording >= 0 && dubSlot < 0 && reserve <= 64 * 1024 * 1024)
            reserve = (size_t) juce::nextPowerOfTwo ((int) reserve);
        memory->preallocate (reserve);
    }

    stream.writeInt ((int) stateMagic);
    stream.writeInt ((int) stateVersion);
    stream.writeDouble (rate);
    stream.writeInt (selected);
    stream.writeInt (recording);

    for (size_t i = 0; i < layers.size(); ++i)
    {
        const auto& layer = meta[i];
        stream.writeInt (layer.lengthSamples);
        stream.writeInt (layer.playhead);
        stream.writeFloat (layer.volume);
        stream.writeFloat (layer.pan);
        stream.writeBool (layer.muted);
        stream.writeBool (layer.solo);
        stream.writeBool (layer.loopEnabled);
        stream.writeInt (layer.loopStart);
        stream.writeInt (layer.loopEnd);
        stream.writeInt (layer.loopFadeIn);
        stream.writeInt (layer.loopFadeOut);
        stream.writeBool (layer.playbackReverse);
        if (layer.lengthSamples <= 0)
            continue;

        const auto bytes = (size_t) layer.lengthSamples * sizeof (float);
        if ((int) i != dubSlot)
        {
            for (int ch = 0; ch < 2; ++ch)
                stream.write (layers[i].audio.getReadPointer (ch), bytes);
            continue;
        }

        // The on-disk layout is planar. Reserve both planes in the host
        // stream, then write each coherent stereo tile to its two offsets.
        // A non-seekable destination must buffer the take before writing.
        const auto start = stream.getPosition();
        const int tile = memory != nullptr ? 2048 : layer.lengthSamples;
        if (memory != nullptr && ! memory->writeRepeatedByte (0, bytes * 2))
            return;
        juce::AudioBuffer<float> scratch (2, tile);
        for (int offset = 0; offset < layer.lengthSamples; offset += tile)
        {
            const int count = std::min (tile, layer.lengthSamples - offset);
            snapshot->copy (scratch, offset, count);
            for (int ch = 0; ch < 2; ++ch)
            {
                if (memory != nullptr)
                    memory->setPosition (start + ((juce::int64) ch * layer.lengthSamples + offset) * (juce::int64) sizeof (float));
                stream.write (scratch.getReadPointer (ch), (size_t) count * sizeof (float));
            }
        }
    }
}

bool OramAudioCore::readStateFromStream (juce::InputStream& stream)
{
    // parse and validate everything into local layers first; a malformed or
    // truncated stream leaves the live state untouched
    if ((uint32_t) stream.readInt() != stateMagic)
        return false;
    const auto version = (uint32_t) stream.readInt();
    if (version < 1 || version > stateVersion)
        return false;
    const auto savedRate = stream.readDouble();
    if (!std::isfinite(savedRate) || savedRate < 1 || savedRate > 768000)
        return false;
    const auto selected = juce::jlimit (0, maxLayers - 1, stream.readInt());
    (void) stream.readInt();
    const int savedMax = maxSamplesFor (savedRate);

    std::array<Layer, maxLayers> restored;
    for (auto& layer : restored)
    {
        const int fixedBytes = version >= 2 ? 36 : 27;
        if (stream.getNumBytesRemaining() < fixedBytes)
            return false;
        const int length = stream.readInt();
        if (length < 0 || length > savedMax)
            return false;
        const auto audioBytesNeeded = (int64_t) length * 2 * (int64_t) sizeof(float);
        if (stream.getNumBytesRemaining() < audioBytesNeeded + fixedBytes - 4)
            return false;
        layer.audio.setSize (2, length);
        layer.lengthSamples = length;
        layer.playhead = stream.readInt();
        layer.volume = stream.readFloat();
        layer.pan = stream.readFloat();
        layer.muted = stream.readBool();
        layer.solo = stream.readBool();
        layer.loopEnabled = stream.readBool();
        layer.loopStart = stream.readInt();
        layer.loopEnd = stream.readInt();
        if (version >= 2)
        {
            layer.loopFadeIn = stream.readInt();
            layer.loopFadeOut = stream.readInt();
            layer.playbackReverse = stream.readBool();
        }

        for (int channel = 0; channel < 2 && length > 0; ++channel)
        {
            auto* dest = layer.audio.getWritePointer (channel);
            const auto got = stream.read (dest, (size_t) length * sizeof (float));
            if (got < (int) ((size_t) length * sizeof (float)))
                return false;
            cleanSamples (dest, length);
        }
        sanitizeLayer (layer, savedMax);
    }

    const juce::ScopedLock edit (editLock);
    // before the first prepare() there is no host rate yet: adopt the saved one
    // and let prepare() convert later
    const double targetRate = maxRecordSamples == 0 ? savedRate : sampleRate;
    for (auto& layer : restored)
        convertLayerRate (layer, savedRate, targetRate);

    // the replaced layers are released after the lock, when `restored` dies
    const ScopedState lock (*this);
    sampleRate = targetRate;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        std::swap (layers[i], restored[i]);
        peaks[i] = 0;
        swapFadeLengths[i] = 0;
        ++revisions[i];
    }
    selectedLayerIndex = selected;
    recordingLayerIndex = -1;
    overdub = false;
    return true;
}

//==============================================================================
void OramAudioCore::convertLayerRate (Layer& layer, double oldRate, double newRate)
{
    if (juce::exactlyEqual (oldRate, newRate) || ! (oldRate > 0.0) || ! (newRate > 0.0))
        return;
    const double ratio = newRate / oldRate;
    const int maxSamples = maxSamplesFor (newRate);
    if (layer.lengthSamples > 0)
    {
        double step = 1.0;
        const int frames = convertedLength (layer.lengthSamples, ratio, maxSamples, step);
        juce::AudioBuffer<float> converted (2, frames);
        for (int ch = 0; ch < 2; ++ch)
            resample (layer.audio.getReadPointer (ch), layer.lengthSamples, converted.getWritePointer (ch), frames, step, true);
        layer.audio = std::move (converted);
        layer.lengthSamples = frames;
    }
    for (auto* point : { &layer.playhead, &layer.loopStart, &layer.loopEnd, &layer.loopFadeIn, &layer.loopFadeOut })
        *point = juce::roundToInt (*point * ratio);
    sanitizeLayer (layer, maxSamples);
}

void OramAudioCore::sanitizeLayer (Layer& layer, int maxSamples) noexcept
{
    // restored and undone state come from outside the live session (a host
    // project, an older rate): never trust them to be in range
    layer.lengthSamples = juce::jlimit (0, juce::jmin (juce::jmax (0, maxSamples), layer.audio.getNumSamples()), layer.lengthSamples);
    layer.volume = std::isfinite (layer.volume) ? juce::jlimit (0.0f, 2.0f, layer.volume) : 1.0f;
    layer.pan = std::isfinite (layer.pan) ? juce::jlimit (-1.0f, 1.0f, layer.pan) : 0.0f;

    const auto length = layer.lengthSamples;
    layer.loopStart = juce::jlimit (0, length, layer.loopStart);
    layer.loopEnd = juce::jlimit (0, length, layer.loopEnd);
    if (layer.loopEnabled && layer.loopEnd > 0 && layer.loopEnd <= layer.loopStart)
    {
        layer.loopEnabled = false;
        layer.loopStart = 0;
        layer.loopEnd = 0;
    }
    if (length <= 0)
    {
        layer.loopEnabled = false;
        layer.loopStart = layer.loopEnd = 0;
        layer.muted = layer.solo = false;
    }
    layer.loopFadeIn = juce::jmax (0, layer.loopFadeIn);
    layer.loopFadeOut = juce::jmax (0, layer.loopFadeOut);
    clampLoopFades (layer);
    keepPlayheadInRegion (layer);
}

void OramAudioCore::swapControls (Layer& a, Layer& b) noexcept
{
    std::swap (a.volume, b.volume);
    std::swap (a.pan, b.pan);
    std::swap (a.muted, b.muted);
    std::swap (a.solo, b.solo);
    std::swap (a.loopEnabled, b.loopEnabled);
    std::swap (a.loopStart, b.loopStart);
    std::swap (a.loopEnd, b.loopEnd);
    std::swap (a.loopFadeIn, b.loopFadeIn);
    std::swap (a.loopFadeOut, b.loopFadeOut);
    std::swap (a.playbackReverse, b.playbackReverse);
}

void OramAudioCore::keepPlayheadInRegion (Parameters& layer) noexcept
{
    if (layer.lengthSamples <= 0)
    {
        layer.playhead = 0;
        return;
    }
    const auto start = regionStart (layer);
    const auto length = regionLength (layer);
    if (layer.playhead < start || layer.playhead >= start + length)
        layer.playhead = start;
}

bool OramAudioCore::snapshotSelectedAudio (juce::AudioBuffer<float>& dest, int& lengthOut, EditTarget& target)
{
    const juce::ScopedLock edit (editLock);
    {
        const ScopedState lock (*this);
        const auto& layer = layers[(size_t) selectedLayerIndex];
        if (layer.lengthSamples <= 0 || selectedLayerIndex == recordingLayerIndex)
            return false;
        target = { selectedLayerIndex, revisions[(size_t) selectedLayerIndex], sampleRate };
        lengthOut = layer.lengthSamples;
    }
    // not recording, and editLock keeps every other writer out: copy directly
    dest.setSize (2, lengthOut, false, false, true);
    for (int ch = 0; ch < 2; ++ch)
        dest.copyFrom (ch, 0, layers[(size_t) target.slot].audio, ch, 0, lengthOut);
    return true;
}

bool OramAudioCore::writeBackSelectedAudio (juce::AudioBuffer<float>& src, int newLength, const EditTarget& target,
                                            bool restart, HistoryEntry* history)
{
    const juce::ScopedLock edit (editLock);
    beginHistory (history, true, 1);
    {
        const ScopedState lock (*this);
        const auto slot = (size_t) target.slot;
        if (revisions[slot] != target.revision || recordingLayerIndex == target.slot)
            return false;
        ++revisions[slot];
        auto& layer = layers[slot];
        captureSwapTail (slot, layer, newLength);
        if (history != nullptr)
        {
            history->sampleRate = sampleRate;
            history->selectedLayer = selectedLayerIndex;
            takeLayerInto (history, 0, target.slot, layer);
        }
        // the edited buffer goes live; `src` takes back whatever was there and
        // the caller frees it after the lock
        std::swap (layer.audio, src);
        if (layer.lengthSamples != newLength)
        {
            layer.lengthSamples = newLength;
            layer.loopEnabled = false;
            layer.loopStart = layer.loopEnd = layer.loopFadeIn = layer.loopFadeOut = 0;
        }
        if (restart)
            layer.playhead = regionStart (layer);
        else
            keepPlayheadInRegion (layer);
    }
    compactHistory (history);
    return true;
}

int OramAudioCore::regionStart (const Parameters& layer) noexcept
{
    if (! layer.loopEnabled || layer.lengthSamples <= 0)
        return 0;
    return juce::jlimit (0, juce::jmax (0, layer.lengthSamples - 1), layer.loopStart);
}

int OramAudioCore::regionEnd (const Parameters& layer) noexcept
{
    if (! layer.loopEnabled || layer.lengthSamples <= 0)
        return layer.lengthSamples;
    return juce::jlimit (regionStart (layer) + 1, layer.lengthSamples, layer.loopEnd > 0 ? layer.loopEnd : layer.lengthSamples);
}

int OramAudioCore::regionLength (const Parameters& layer) noexcept
{
    return juce::jmax (1, regionEnd (layer) - regionStart (layer));
}

float OramAudioCore::loopFadeGain (const Parameters& layer, int phase, int length) noexcept
{
    if (! layer.loopEnabled || length <= 1)
        return 1.0f;
    auto gain = 1.0f;
    if (layer.loopFadeIn > 0 && phase < layer.loopFadeIn)
        gain = (float) phase / (float) layer.loopFadeIn;
    if (layer.loopFadeOut > 0 && phase >= length - layer.loopFadeOut)
        gain = juce::jmin (gain, (float) (length - phase - 1) / (float) layer.loopFadeOut);
    return gain;
}

void OramAudioCore::clampLoopFades (Layer& layer) noexcept
{
    const auto maxFade = layer.loopEnabled ? regionLength (layer) - 1 : 0;
    layer.loopFadeIn = juce::jlimit (0, maxFade, layer.loopFadeIn);
    layer.loopFadeOut = juce::jlimit (0, maxFade, layer.loopFadeOut);
}

void OramAudioCore::resetLayerMetadata (Layer& layer) noexcept
{
    layer.awaitingPlayback = true;
    layer.muted = false;
    layer.solo = false;
    layer.loopEnabled = false;
    layer.loopStart = 0;
    layer.loopEnd = 0;
    layer.loopFadeIn = 0;
    layer.loopFadeOut = 0;
    layer.playbackReverse = false;
    layer.volume = 1.0f;
    layer.pan = 0.0f;
}

float OramAudioCore::panLeftGain (float pan) noexcept
{
    const auto theta = (juce::jlimit (-1.0f, 1.0f, pan) + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
    return std::cos (theta);
}

float OramAudioCore::panRightGain (float pan) noexcept
{
    const auto theta = (juce::jlimit (-1.0f, 1.0f, pan) + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
    return std::sin (theta);
}
