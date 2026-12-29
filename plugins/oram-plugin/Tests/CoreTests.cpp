#include "../Source/OramAudioCore.h"

#include <atomic>
#include <thread>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using History = OramAudioCore::HistoryEntry;

static void require (bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

static constexpr double twoPi = juce::MathConstants<double>::twoPi;

static juce::AudioBuffer<float> makeSignal (int frames, const std::function<float (int channel, int index)>& value)
{
    juce::AudioBuffer<float> buffer (2, frames);
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < frames; ++i)
            buffer.setSample (ch, i, value (ch, i));
    return buffer;
}

static float maxDifference (const juce::AudioBuffer<float>& a, const juce::AudioBuffer<float>& b)
{
    if (a.getNumSamples() != b.getNumSamples())
        return 1.0e9f;
    float worst = 0.0f;
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < a.getNumSamples(); ++i)
            worst = std::max (worst, std::abs (a.getSample (ch, i) - b.getSample (ch, i)));
    return worst;
}

static juce::AudioBuffer<float> layerAudio (const OramAudioCore& core, int layer)
{
    juce::AudioBuffer<float> audio;
    core.copyLayerAudio (layer, audio);
    return audio;
}

static void runBlocks (OramAudioCore& core, int blocks, int frames, float input = 0.0f)
{
    juce::AudioBuffer<float> buffer (2, frames);
    for (int b = 0; b < blocks; ++b)
    {
        for (int ch = 0; ch < 2; ++ch)
            juce::FloatVectorOperations::fill (buffer.getWritePointer (ch), input, frames);
        core.process (buffer, 1.0f, 1.0f);
    }
}

//==============================================================================
static void checkCore (double rate, int channels, int frames)
{
    OramAudioCore core;
    core.prepare(rate, frames, channels);
    juce::AudioBuffer<float> buffer(channels, frames);
    for (float gain : {0.0f, 0.5f, 1.0f})
    {
        for (int ch = 0; ch < channels; ++ch)
            juce::FloatVectorOperations::fill(buffer.getWritePointer(ch), 0.25f, frames);
        core.process(buffer, gain, 1.0f);
        require(std::abs(buffer.getSample(0, 0) - 0.25f * gain) < 1e-6f, "monitor level");
    }
    core.startRecordingSelected(true);
    core.process(buffer, 1.0f, 1.0f);
    core.stopRecording();
    const double duration = frames / rate;
    require(std::abs(core.snapshot()[0].durationSeconds - duration) < 1e-8, "empty overdub duration");

    juce::MemoryOutputStream saved;
    core.writeStateToStream(saved);
    OramAudioCore recalled;
    recalled.prepare(rate * 2.0, frames, channels);
    juce::MemoryInputStream input(saved.getData(), saved.getDataSize(), false);
    require(recalled.readStateFromStream(input), "recall failed");
    require(std::abs(recalled.snapshot()[0].durationSeconds - duration) < 1e-8, "rate conversion");
    juce::MemoryInputStream incomplete(saved.getData(), saved.getDataSize() - 1, false);
    require(!recalled.readStateFromStream(incomplete), "accepted incomplete state");
    require(std::abs(recalled.snapshot()[0].durationSeconds - duration) < 1e-8, "failed recall changed state");
}

static void writeLayerHeader (juce::MemoryOutputStream& stream, int length, int playhead, float volume, float pan,
                              bool loop, int loopStart, int loopEnd, int fadeIn, int fadeOut)
{
    stream.writeInt(length);
    stream.writeInt(playhead);
    stream.writeFloat(volume);
    stream.writeFloat(pan);
    stream.writeBool(false);
    stream.writeBool(false);
    stream.writeBool(loop);
    stream.writeInt(loopStart);
    stream.writeInt(loopEnd);
    stream.writeInt(fadeIn);
    stream.writeInt(fadeOut);
    stream.writeBool(false);
}

static void checkLegacyRecall()
{
    juce::MemoryOutputStream stream;
    stream.writeInt(0x4f52414d);
    stream.writeInt(1);
    stream.writeDouble(44100.0);
    stream.writeInt(0);
    stream.writeInt(-1);
    for (int slot = 0; slot < OramAudioCore::maxLayers; ++slot)
    {
        const int length = slot == 0 ? 100 : 0;
        stream.writeInt(length);
        stream.writeInt(0);
        stream.writeFloat(1.0f);
        stream.writeFloat(0.0f);
        stream.writeBool(false);
        stream.writeBool(false);
        stream.writeBool(slot == 0);
        stream.writeInt(length / 4);
        stream.writeInt(length / 2);
        for (int i = 0; i < 2 * length; ++i)
            stream.writeFloat(0.25f);
    }
    OramAudioCore core;
    core.prepare(88200, 128, 2);
    juce::MemoryInputStream input(stream.getData(), stream.getDataSize(), false);
    require(core.readStateFromStream(input), "v1 recall");
    const auto layer = core.snapshot()[0];
    require(std::abs(layer.durationSeconds - 100.0 / 44100) < 1e-8, "v1 duration");
    require(layer.loopStartPct == 25 && layer.loopEndPct == 50, "v1 region placement");
}

//==============================================================================
// Restored state comes from host projects: it must be range-checked.
static void checkRestoreValidation()
{
    juce::MemoryOutputStream stream;
    stream.writeInt(0x4f52414d);
    stream.writeInt(2);
    stream.writeDouble(48000.0);
    stream.writeInt(9);   // selected layer out of range
    stream.writeInt(-1);
    const int length = 1000;
    writeLayerHeader(stream, length, -50, std::numeric_limits<float>::quiet_NaN(), 7.0f, true, 900, 100, 5000, 5000);
    for (int i = 0; i < 2 * length; ++i)
        stream.writeFloat(0.1f);
    writeLayerHeader(stream, length, 999999, 40.0f, -std::numeric_limits<float>::infinity(), true, -10, 5000, -3, 0);
    for (int i = 0; i < 2 * length; ++i)
        stream.writeFloat(0.1f);
    for (int slot = 2; slot < OramAudioCore::maxLayers; ++slot)
        writeLayerHeader(stream, 0, 0, 1.0f, 0.0f, false, 0, 0, 0, 0);

    OramAudioCore core;
    core.prepare(48000, 128, 2);
    juce::MemoryInputStream input(stream.getData(), stream.getDataSize(), false);
    require(core.readStateFromStream(input), "validation recall");
    const auto view = core.snapshot();
    require(core.selectedLayer() == OramAudioCore::maxLayers, "selected layer clamped");
    require(view[0].volume == 1.0f, "NaN volume replaced");
    require(view[0].pan == 1.0f, "pan clamped");
    require(! view[0].loopEnabled, "inverted loop region disabled");
    require(view[0].loopFadeInPct + view[0].loopFadeOutPct <= 100.0 + 1e-9, "fades fit the region");
    require(view[1].volume == 2.0f, "volume clamped");
    require(view[1].pan == 0.0f, "infinite pan replaced");
    require(view[1].loopStartPct >= 0.0 && view[1].loopEndPct <= 100.0, "loop points clamped to the layer");
    require(view[1].loopFadeInPct >= 0.0, "negative fade clamped");

    // playback over the restored state stays in bounds
    runBlocks(core, 20, 128);
}

//==============================================================================
static void checkResampler()
{
    // 44.1 kHz -> 48 kHz: a 1 kHz tone keeps its frequency and level, and a
    // whole-period loop stays seamless across its wrap
    {
        const int in = 44100, out = 48000;
        std::vector<float> source ((size_t) in), dest ((size_t) out);
        for (int i = 0; i < in; ++i)
            source[(size_t) i] = (float) std::sin (twoPi * 1000.0 * i / in);
        OramAudioCore::resample (source.data(), in, dest.data(), out, (double) in / out, true);
        float worst = 0.0f;
        for (int i = 0; i < out; ++i)
            worst = std::max (worst, std::abs (dest[(size_t) i] - (float) std::sin (twoPi * 1000.0 * i / out)));
        require (worst < 1.0e-3f, "upsampled sine error " + std::to_string (worst));
    }

    // 96 kHz -> 44.1 kHz: a 30 kHz tone is above the new Nyquist and must be
    // removed, not folded back to 14.1 kHz (linear interpolation folds it)
    {
        const int in = 96000, out = 44100;
        std::vector<float> source ((size_t) in), dest ((size_t) out);
        for (int i = 0; i < in; ++i)
            source[(size_t) i] = (float) std::sin (twoPi * 30000.0 * i / in);
        OramAudioCore::resample (source.data(), in, dest.data(), out, (double) in / out, true);
        double energy = 0.0;
        for (auto v : dest)
            energy += (double) v * v;
        const auto rms = std::sqrt (energy / out);
        require (rms < 1.0e-3, "alias rejection rms " + std::to_string (rms));
    }

    // speed x2 of a whole-period loop: ideal output everywhere, including the
    // first and last samples (a zero-padded resampler smears the seam)
    {
        const int in = 48000, out = 24000;
        std::vector<float> source ((size_t) in), dest ((size_t) out);
        for (int i = 0; i < in; ++i)
            source[(size_t) i] = (float) std::sin (twoPi * 480.0 * i / in);
        OramAudioCore::resample (source.data(), in, dest.data(), out, 2.0, true);
        float worst = 0.0f;
        for (int i = 0; i < out; ++i)
            worst = std::max (worst, std::abs (dest[(size_t) i] - (float) std::sin (twoPi * 480.0 * i / out)));
        require (worst < 1.0e-3f, "speed-change loop error " + std::to_string (worst));
    }
}

static void checkFilterCutoff()
{
    // the zero-phase lowpass is -3 dB at the requested cutoff (it used to be
    // -6 dB because the two passes square the response)
    const double rate = 48000.0;
    OramAudioCore core;
    core.prepare (rate, 512, 2);
    const int frames = 96000;
    auto tone = makeSignal (frames, [&] (int, int i) { return (float) std::sin (twoPi * 1000.0 * i / rate); });
    require (core.loadAudioToFirstEmpty (tone, rate) == 1, "load tone");
    require (core.filterSelected (false, 1000.0f), "lowpass applied");
    const auto filtered = layerAudio (core, 1);
    double energy = 0.0;
    for (int i = frames / 4; i < 3 * frames / 4; ++i)
        energy += (double) filtered.getSample (0, i) * filtered.getSample (0, i);
    const auto gain = std::sqrt (energy / (frames / 2)) * std::sqrt (2.0);
    require (std::abs (gain - std::sqrt (0.5)) < 0.01, "lowpass gain at cutoff " + std::to_string (gain));
}

static void checkPeriodicFilters()
{
    constexpr int rate = 96000;
    for (int frames : { 1, 7, 4800 })
        for (bool high : { false, true })
        {
            OramAudioCore core;
            core.prepare (rate, 64, 2);
            const auto dc = makeSignal (frames, [] (int ch, int) { return ch ? -0.125f : 0.25f; });
            require (core.loadAudioToFirstEmpty (dc, rate) == 1 && core.filterSelected (high, 20.0f), "DC filter");
            auto result = layerAudio (core, 1);
            if (high)
                require (result.getMagnitude (0, frames) < 1.0e-7f, "highpass thump at wrap");
            else
                require (maxDifference (result, dc) < 1.0e-6f, "lowpass DC loss at wrap");
        }

    using Filter = OramAudioCore::Filter;
    for (const auto type : { Filter::lowpass, Filter::highpass, Filter::bandpass })
        for (float q : { 0.0f, 3.0f })
        {
            OramAudioCore core;
            core.prepare (rate, 64, 2);
            const auto tone = makeSignal (4800, [] (int, int i) { return 0.125f * (float) std::sin (twoPi * i / 4800); });
            require (core.loadAudioToFirstEmpty (tone, rate) == 1 && core.filterSelected (type, 20.0f, q), "20 Hz filter");
            const auto result = layerAudio (core, 1);
            const auto gain = result.getRMSLevel (0, 0, 4800) / tone.getRMSLevel (0, 0, 4800);
            const auto expected = (type == Filter::bandpass ? 1.0f : q > 0.0f ? q : std::sqrt (0.5f))
                                * (type == Filter::highpass ? 0.85f : 1.0f);
            require (std::abs (gain - expected) < 1.0e-4f, "low-frequency response or Q");
        }
}

static void checkRoomTail()
{
    constexpr int frames = 48000;
    OramAudioCore core;
    core.prepare (frames, 64, 2);
    const auto impulse = makeSignal (frames, [] (int ch, int i) { return ch == 0 && i == frames - 1 ? 0.5f : 0.0f; });
    require (core.loadAudioToFirstEmpty (impulse, frames) == 1, "reverb input");
    History edit;
    require (core.reverbSelected (0.0f, &edit) && edit.isEmpty(), "dry reverb created history");
    require (core.reverbSelected (1.0f, &edit, OramAudioCore::Decay::shortRoom), "short reverb");
    const auto shortRoom = layerAudio (core, 1);
    require (shortRoom.getNumSamples() == frames && shortRoom.getRMSLevel (0, 0, frames - 1) > 1.0e-5f,
             "reverb tail was lost at wrap");
    require (shortRoom.getMagnitude (0, 0, 575) == 0.0f && shortRoom.getMagnitude (1, 0, frames) == 0.0f,
             "predelay or channel separation");
    require (core.applyHistory (edit) && maxDifference (layerAudio (core, 1), impulse) == 0.0f, "reverb undo");
    require (core.reverbSelected (1.0f, nullptr, OramAudioCore::Decay::longRoom, 0.0f), "long mono reverb");
    const auto longRoom = layerAudio (core, 1);
    require (longRoom.getRMSLevel (0, 39000, 9000) > shortRoom.getRMSLevel (0, 39000, 9000), "decay ignored");
    require (std::equal (longRoom.getReadPointer (0), longRoom.getReadPointer (0) + frames, longRoom.getReadPointer (1)),
             "mono wash has stereo side signal");
}

static void checkFirstPlaybackControls()
{
    constexpr double rate = 48000.0;
    const auto take = makeSignal (64, [] (int, int) { return 0.25f; });
    OramAudioCore core;
    core.prepare (rate, 64, 2);
    require (core.loadAudioToFirstEmpty (take, rate) == 1, "import before mute");
    core.toggleMuteSelected();
    juce::AudioBuffer<float> block (2, 1);
    block.clear();
    core.process (block, 0, 1);
    require (block.getMagnitude (0, 1) == 0.0f, "pre-playback mute leaked " + std::to_string (block.getSample (0, 0)));

    // Recall over an existing voice, change its mix before the first
    // callback, and keep the archived cursor.
    juce::MemoryOutputStream state;
    core.writeStateToStream (state);
    juce::MemoryInputStream input (state.getData(), state.getDataSize(), false);
    require (core.readStateFromStream (input), "recall before unmute");
    core.toggleMuteSelected();
    core.setSelectedPan (-1.0f);
    core.setSelectedVolume (0.5f);
    core.process (block, 0, 1);
    require (block.getSample (0, 0) == 0.125f && block.getSample (1, 0) == 0.0f
             && core.snapshot()[0].playheadPct == 100.0 * 2 / 64, "stale recall gain or cursor");
    core.setSelectedVolume (0.0f);
    core.process (block, 0, 1);
    const float ramp = 0.125f * (float) std::exp (-1.0 / (0.005 * rate));
    require (std::abs (block.getSample (0, 0) - ramp) < 1.0e-6f, "active voice lost its volume ramp");

    core.resetAll();
    require (core.loadAudioToFirstEmpty (take, rate) == 1 && core.loadAudioToFirstEmpty (take, rate) == 2, "solo sources");
    core.selectLayer (2);
    core.toggleSoloSelected();
    core.setSelectedVolume (0.5f);
    core.process (block, 0, 1);
    require (std::abs (block.getSample (0, 0) - 0.125f * std::sqrt (0.5f)) < 1.0e-6f, "first playback ignored solo");

    for (bool timed : { false, true })
    {
        core.resetAll();
        require (core.startRecordingSelected (false, timed ? 64 / rate : 0.0), "new recording before mute");
        runBlocks (core, 1, 64, 0.25f);
        if (! timed)
            core.stopRecording();
        core.toggleMuteSelected();
        core.process (block, 0, 1);
        require (block.getMagnitude (0, 1) == 0.0f, "recording ignored pre-playback mute");
    }
}

static void checkSourceTransitions()
{
    OramAudioCore core;
    core.prepare (48000, 64, 2);
    const auto take = makeSignal (64, [] (int, int i) { return i == 2 ? std::numeric_limits<float>::quiet_NaN() : 0.25f; });
    require (core.loadAudioToFirstEmpty (take, 48000) == 1, "load hit");
    juce::AudioBuffer<float> block (2, 64);
    block.clear();
    core.process (block, 0, 1);
    require (std::abs (block.getSample (0, 0) - 0.25f * std::sqrt (0.5f)) < 1.0e-6f, "import lost the first hit");
    require (block.getSample (0, 2) == 0.0f, "invalid import sample");
    core.toggleMuteSelected();
    juce::MemoryOutputStream state;
    core.writeStateToStream (state);
    core.toggleMuteSelected();
    juce::MemoryInputStream input (state.getData(), state.getDataSize(), false);
    require (core.readStateFromStream (input), "recall mute");
    block.clear();
    core.process (block, 0, 1);
    require (block.getMagnitude (0, 64) == 0.0f, "previous project gain leaked through mute");
    for (bool dub : { false, true })
    {
        require (core.startRecordingSelected (dub, 64.0 / 48000), "timed take");
        block.clear();
        block.setSample (0, 0, std::numeric_limits<float>::infinity());
        block.setSample (1, 1, std::numeric_limits<float>::quiet_NaN());
        block.setSample (1, 2, 0.25f);
        core.process (block, 1, 1);
        const auto saved = layerAudio (core, 1);
        require (block.getSample (0, 0) == 0 && block.getSample (1, 1) == 0, "nonfinite monitor");
        require (saved.getSample (0, 0) == 0 && saved.getSample (1, 1) == 0 && saved.getSample (1, 2) >= 0.25f,
                 "invalid sample contaminated take");
    }
}

//==============================================================================
static void checkHistory()
{
    const double rate = 44100.0;
    OramAudioCore core;
    core.prepare (rate, 256, 2);
    const auto a = makeSignal (1000, [] (int ch, int i) { return 0.001f * (float) i + (float) ch * 0.1f; });
    const auto b = makeSignal (1500, [] (int ch, int i) { return -0.0005f * (float) i - (float) ch * 0.2f; });
    require (core.loadAudioToFirstEmpty (a, rate) == 1, "load a");
    require (core.loadAudioToFirstEmpty (b, rate) == 2, "load b");

    // an audio edit records only the layer it touched
    core.selectLayer (2);
    History reverse;
    require (core.reverseSelected (&reverse), "reverse applied");
    require (reverse.bytes() < (size_t) (2 * 1500 * sizeof (float)) + 4096, "history holds one layer, not the session");
    auto reversed = makeSignal (1500, [&] (int ch, int i) { return b.getSample (ch, 1499 - i); });
    require (maxDifference (layerAudio (core, 2), reversed) == 0.0f, "reverse result");
    require (core.applyHistory (reverse), "undo reverse");
    require (maxDifference (layerAudio (core, 2), b) == 0.0f, "undo restored layer 2");
    require (maxDifference (layerAudio (core, 1), a) == 0.0f, "undo left layer 1 alone");
    require (core.applyHistory (reverse), "redo reverse");
    require (maxDifference (layerAudio (core, 2), reversed) == 0.0f, "redo reapplied reverse");

    // controls-only history
    auto controls = core.captureControls();
    core.setSelectedVolume (0.3f);
    core.setSelectedPan (-0.5f);
    require (core.applyHistory (controls), "undo controls");
    require (core.snapshot()[1].volume == 1.0f && core.snapshot()[1].pan == 0.0f, "controls restored");
    require (core.applyHistory (controls), "redo controls");
    require (std::abs (core.snapshot()[1].volume - 0.3f) < 1e-6f, "controls redone");

    // record into an empty layer, then undo it
    core.selectLayer (3);
    History record;
    require (core.startRecordingSelected (false, 0.0, &record), "record started");
    runBlocks (core, 10, 256, 0.5f);
    core.stopRecording();
    require (core.snapshot()[2].durationSeconds > 0.0, "recorded audio");
    require (record.bytes() < 4096, "record history of an empty layer is tiny, not the record buffer");
    require (core.applyHistory (record), "undo record");
    require (core.snapshot()[2].empty, "undo record emptied layer 3");
    require (record.bytes() < (size_t) (2 * 2560 * sizeof (float)) + 4096,
             "redo step holds the take, not the 120 s record buffer");
    require (core.applyHistory (record), "redo record");
    require (std::abs (core.snapshot()[2].durationSeconds - 2560.0 / rate) < 1e-9, "redo restored the take");

    // a record over an edited layer has capacity beyond the old length
    core.selectLayer (2);
    History overRecord;
    require (core.startRecordingSelected (false, 0.0, &overRecord), "re-record started");
    runBlocks (core, 40, 256, 0.25f);
    core.stopRecording();
    require (core.snapshot()[1].durationSeconds > 1500.0 / rate, "new take longer than the old buffer");
    require (core.applyHistory (overRecord), "undo re-record");
    require (maxDifference (layerAudio (core, 2), reversed) == 0.0f, "undo re-record restored the edit");

    // overdub history is a copy of the pre-overdub audio
    core.selectLayer (1);
    History overdub;
    require (core.startRecordingSelected (true, 0.0, &overdub), "overdub started");
    runBlocks (core, 4, 256, 0.5f);
    core.stopRecording();
    require (maxDifference (layerAudio (core, 1), a) > 0.0f, "overdub changed layer 1");
    require (core.applyHistory (overdub), "undo overdub");
    require (maxDifference (layerAudio (core, 1), a) == 0.0f, "undo overdub restored layer 1");

    // undo of the layer being recorded stops the take
    History live;
    core.selectLayer (4);
    require (core.startRecordingSelected (false, 0.0, &live), "record layer 4");
    runBlocks (core, 2, 256, 0.5f);
    require (core.applyHistory (live), "undo during record");
    require (! core.snapshot()[3].recording && core.snapshot()[3].empty, "undo stopped the take");

    // reset moves every layer into one entry; undo brings them all back
    History reset;
    require (core.resetAll (&reset), "reset");
    for (const auto& view : core.snapshot())
        require (view.empty, "reset emptied every layer");
    require (core.applyHistory (reset), "undo reset");
    require (maxDifference (layerAudio (core, 1), a) == 0.0f, "undo reset restored layer 1");
    require (maxDifference (layerAudio (core, 2), reversed) == 0.0f, "undo reset restored layer 2");

    // no-op edits report no change
    core.selectLayer (4);
    History nothing;
    require (! core.reverseSelected (&nothing), "edit of an empty layer is a no-op");
    require (! core.clearSelectedLayer (&nothing), "clear of an empty layer is a no-op");

    // history taken before a host rate change still lands at the right length
    core.selectLayer (1);
    History cleared;
    require (core.clearSelectedLayer (&cleared), "clear layer 1");
    core.prepare (rate * 2.0, 256, 2);
    require (core.applyHistory (cleared), "undo clear after rate change");
    require (std::abs (core.snapshot()[0].durationSeconds - 1000.0 / rate) < 1e-9, "rate-converted undo duration");
    require (std::abs (core.snapshot()[1].durationSeconds - 1500.0 / rate) < 1e-9, "prepare converted live layers");
}

static void checkPrepareStopsTakeOnRateChange()
{
    OramAudioCore core;
    core.prepare (44100.0, 256, 2);
    require (core.startRecordingSelected (false), "record");
    runBlocks (core, 4, 256, 0.5f);
    core.prepare (44100.0, 512, 2);
    require (core.snapshot()[0].recording, "same-rate prepare keeps recording");
    core.prepare (48000.0, 512, 2);
    require (! core.snapshot()[0].recording, "rate change ends the take");
    require (std::abs (core.snapshot()[0].durationSeconds - 1024.0 / 44100.0) < 1.0e-4, "take converted");
}

//==============================================================================
#if ORAM_LOCK_AUDIT
// Keep control publication bounded and allocation-free. The audio thread
// consumes a descriptor without entering this critical section.
static void checkAudioLockStaysShort()
{
    const double rate = 48000.0;
    const int seconds = 60;
    const int frames = (int) rate * seconds;
    OramAudioCore core;
    core.prepare (rate, 512, 2);

    OramAudioCore::resetLockAudit();
    const auto source = makeSignal (frames, [] (int ch, int i) { return 0.25f * (float) std::sin (0.01 * i + ch); });
    std::vector<History> history;
    for (int layer = 1; layer <= OramAudioCore::maxLayers; ++layer)
    {
        History entry;
        require (core.loadAudioToFirstEmpty (source, rate, &entry) == layer, "load large layer");
        history.push_back (std::move (entry));
    }
    runBlocks (core, 8, 512);

    core.selectLayer (1);
    History record;
    require (core.startRecordingSelected (false, 0.0, &record), "record over a full layer");
    runBlocks (core, 8, 512, 0.1f);
    core.stopRecording();

    core.selectLayer (2);
    History overdub;
    require (core.startRecordingSelected (true, 0.0, &overdub), "overdub a full layer");
    runBlocks (core, 8, 512, 0.1f);
    core.stopRecording();

    core.selectLayer (3);
    History edit;
    require (core.reverseSelected (&edit), "edit a full layer");

    core.selectLayer (4);
    require (core.startRecordingSelected (true), "overdub during save");
    runBlocks (core, 2, 512, 0.1f);
    juce::MemoryOutputStream saved;
    core.writeStateToStream (saved);
    core.stopRecording();

    juce::MemoryInputStream input (saved.getData(), saved.getDataSize(), false);
    require (core.readStateFromStream (input), "restore large session");
    require (core.applyHistory (edit), "undo edit");
    require (core.applyHistory (overdub), "undo overdub");
    require (core.applyHistory (record), "undo record");

    History reset;
    require (core.resetAll (&reset), "reset large session");
    require (core.applyHistory (reset), "undo reset");
    history.clear();

    const auto allocations = OramAudioCore::lockAuditAllocations();
    const auto held = OramAudioCore::lockAuditMaxHoldMs();
    std::cout << "state lock: " << allocations << " heap changes, longest hold " << held << " ms" << std::endl;
    require (allocations == 0, "heap allocation or free while holding the state lock");
    require (held < 5.0, "state lock held for " + std::to_string (held) + " ms");
}

#endif

// A2: a fresh take must play from its first captured frame, independent of
// how many host blocks were recorded. Keep setup and capture failures fatal.
static int checkTakeOrigin (bool timed)
{
    constexpr int frames = 64;
    constexpr double rate = 48000.0;
    for (int blocks : {1, 2, 3, 4})
    {
        OramAudioCore core;
        core.prepare (rate, frames, 2);
        const int length = blocks * frames;
        require (core.startRecordingSelected (false, timed ? length / rate : 0.0), "start impulse take");
        juce::AudioBuffer<float> block (2, frames);
        for (int b = 0; b < blocks; ++b)
        {
            block.clear();
            if (b == 0)
                block.setSample (0, 0, 0.5f);
            core.process (block, 0.0f, 1.0f);
        }
        if (! timed)
            core.stopRecording();
        require (! core.snapshot()[0].recording, "take did not stop");
        const auto captured = layerAudio (core, 1);
        require (captured.getNumSamples() == length && captured.getSample (0, 0) == 0.5f,
                 "missing impulse at start of recorded buffer");

        int impulse = -1;
        for (int b = 0; b < blocks; ++b)
        {
            block.clear();
            core.process (block, 0.0f, 1.0f);
            for (int i = 0; i < frames; ++i)
            {
                const auto sample = block.getSample (0, i);
                require (std::isfinite (sample), "non-finite playback");
                if (sample != 0.0f)
                {
                    require (impulse == -1, "duplicate impulse");
                    impulse = b * frames + i;
                }
            }
        }
        std::cout << "recorded=" << length << " first_impulse=" << impulse << " expected=0\n";
        require (impulse == 0, "missing impulse or unexpected offset");
    }
    return 0;
}

// The source at each output time is known without consulting a playhead.
// A second, co-prime loop exposes a clock reset at either recording boundary.
static void checkCaptureTimeline (double rate, int channels, bool timed, bool reverse,
                                  const std::vector<int>& sizes)
{
    OramAudioCore core;
    core.prepare (rate, 512, channels);
    const auto value = [] (int ch, int index) { return (ch ? -1.0f : 1.0f) * (float) (index + 1) / 1024.0f; };
    require (core.startRecordingSelected (false), "backing take");
    auto backing = makeSignal (17, [&] (int, int i) { return value (0, i); });
    core.process (backing, 0.0f, 1.0f);
    core.stopRecording();

    constexpr int length = 197;
    core.selectLayer (2);
    require (core.startRecordingSelected (false, timed ? length / rate : 0.0), "second take");
    int time = 0;
    size_t block = 0;
    while (time < 3 * length)
    {
        const auto next = sizes[block++ % sizes.size()];
        const auto frames = ! timed && time < length ? std::min (next, length - time) : next;
        juce::AudioBuffer<float> audio (channels, frames);
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < frames; ++i)
                audio.setSample (ch, i, value (ch, time + i));
        core.process (audio, 0.25f, 1.0f);
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < frames; ++i)
            {
                const int t = time + i;
                const int phase = t % length;
                const auto take = t < length ? 0.0f : value (ch, reverse ? length - 1 - phase : phase);
                const auto bed = value (0, t % 17); // in phase, including mono downmix
                const auto expected = value (ch, t) * 0.25f + (take + bed) / std::sqrt (2.0f);
                require (std::abs (audio.getSample (ch, i) - expected) < 1.0e-6f, "take timeline mismatch");
            }
        time += frames;
        if (time == length && ! timed)
            core.stopRecording();
        if (reverse && block == 1)
            core.setSelectedPlaybackReverse (true);
    }
    const auto captured = layerAudio (core, 2);
    require (! core.snapshot()[1].recording && captured.getNumSamples() == length, "take length mismatch");
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < length; ++i)
            require (captured.getSample (ch, i) == value (std::min (ch, channels - 1), i), "take input mismatch");
}

static void checkShortOverdub (bool reverse, bool timed)
{
    OramAudioCore core;
    core.prepare (48000.0, 128, 2);
    require (core.startRecordingSelected (false), "start empty bed");
    runBlocks (core, 1, 10);
    core.stopRecording();
    core.setSelectedLoopRegion (20.0f, 50.0f, true); // [2,5), three frames
    core.setSelectedPlaybackReverse (reverse);
    runBlocks (core, 1, 1); // enter overdub at phase one
    require (core.startRecordingSelected (true, timed ? 14.0 / 48000.0 : 0.0), "start three-frame overdub");
    auto input = makeSignal (32, [] (int channel, int i)
    {
        return channel == 0 && (i == 11 || i == 17) ? 0.25f : 0.0f;
    });
    core.process (input, 0.0f, 1.0f);
    if (! timed)
        core.stopRecording();
    require (! core.snapshot()[0].recording, "overdub did not finish");
    for (int i = 0; i < 32; ++i)
    {
        // Read-before-write: input captured at i=11 is heard from the next lap (i=14),
        // and input captured at i=17 is heard from i=20.
        const auto visits = i % 3 != 2 || i <= 11 ? 0 : (! timed && i > 17 ? 2 : 1);
        const auto expected = visits * 0.175f / std::sqrt (2.0f);
        require (std::abs (input.getSample (0, i) - expected) < 1.0e-6f, "non-causal overdub");
    }
    const auto saved = layerAudio (core, 1);
    for (int i = 0; i < 10; ++i)
    {
        const auto expected = i == (reverse ? 4 : 2) ? (timed ? 0.175f : 0.35f) : 0.0f;
        require (saved.getSample (0, i) == expected, "wrong overdub cell");
    }
    juce::AudioBuffer<float> after (2, 1);
    after.clear();
    core.process (after, 0.0f, 1.0f);
    require (after.getSample (0, 0) > 0.1f, "overdub lost its running clock");
}

static void checkMarkerRoundingAndSilence()
{
    OramAudioCore core;
    core.prepare (48000, 64, 2);
    require (core.startRecordingSelected (false), "start marker take");
    runBlocks (core, 1, 10, 0.25f);
    core.stopRecording();
    core.setSelectedLoopFades (15, 0);
    require (core.snapshot()[0].loopFadeInPct == 20.0, "fade half-sample tie");
    require (core.setSelectedLoopRegion (15, 26, true), "single-frame region");
    require (! core.setSelectedLoopRegion (20, 21, true), "collapsed region accepted");
    const auto view = core.snapshot()[0];
    require (view.loopStartPct == 20.0 && view.loopEndPct == 30.0, "region rounding");
    juce::AudioBuffer<float> block (2, 64);
    block.clear();
    core.process (block, 0.0f, 1.0f);
    require (block.getSample (0, 0) > 0.1f, "single-frame region muted by fade");
    core.silenceAll();
    block.clear();
    core.process (block, 0.0f, 1.0f);
    require (block.getMagnitude (0, 64) == 0.0f, "emergency silence leaked loop audio");
    require (layerAudio (core, 1).getSample (0, 0) == 0.25f, "emergency silence lost audio");
}

static void checkRegionEdges (bool reverse)
{
    OramAudioCore core;
    core.prepare (48000, 128, 2);
    require (core.startRecordingSelected (false), "record fade source");
    auto input = makeSignal (16, [] (int, int i) { return (float) (i + 1) / 64.0f; });
    core.process (input, 0.0f, 1.0f);
    core.stopRecording();
    core.setSelectedLoopRegion (25, 75, true);
    core.setSelectedPlaybackReverse (reverse);
    for (int fade : {1, 4, 6})
    {
        core.setSelectedLoopFades (fade * 6.25f, fade * 6.25f);
        juce::AudioBuffer<float> block (2, 16);
        block.clear();
        core.process (block, 0.0f, 1.0f);
        for (int i = 0; i < 16; ++i)
        {
            const int phase = i % 8;
            const int index = reverse ? 11 - phase : 4 + phase;
            const auto gain = std::min (1.0f, (float) std::min (phase, 7 - phase) / fade);
            const auto expected = (index + 1) * gain / (64.0f * std::sqrt (2.0f));
            require (std::abs (block.getSample (0, i) - expected) < 1.0e-6f, "edge gain mismatch");
        }
    }
    core.setSelectedLoopRegion (0, 100, false); // keep cursor 4, remove fades
    core.toggleMuteSelected();
    runBlocks (core, 1, 5);
    core.toggleMuteSelected();
    core.setSelectedLoopRegion (50, 75, true); // cursor 9 is still inside
    juce::AudioBuffer<float> resumed (2, 1);
    resumed.clear();
    core.process (resumed, 0.0f, 1.0f);
    const auto smoothed = 1.0 - (1.0 - std::exp (-5.0 / 240.0)) * std::exp (-1.0 / 240.0);
    const auto expected = (reverse ? 11.0 : 10.0) * smoothed / (64.0 * std::sqrt (2.0));
    require (std::abs (resumed.getSample (0, 0) - expected) < 1.0e-6, "mute, move and resume phase");
}

// Exercise the actual callback, not a lock microbenchmark. Every frame is
// numbered and the backing voice must be present even during concurrent saves.
static void checkConcurrentCapture (int block, int blocks)
{
    constexpr double rate = 48000;
    OramAudioCore core;
    core.prepare (rate, block, 2);
    auto backing = makeSignal (4096, [] (int, int) { return 0.125f; });
    require (core.loadAudioToFirstEmpty (backing, rate) == 1, "backing");
    runBlocks (core, 100, block);
    core.selectLayer (2);
    require (core.startRecordingSelected (false), "capture under contention");
    std::atomic<bool> running { true };
    std::atomic<int> snapshots { 0 };
    std::thread editor ([&] {
        while (running.load())
        {
            for (int j = 0; j < 64; ++j)
            {
                core.setSelectedPan ((j & 1) ? 0.25f : -0.25f);
                core.snapshot();
            }
            juce::MemoryOutputStream state;
            core.writeStateToStream (state);
            ++snapshots;
        }
    });
    while (snapshots.load() == 0) std::this_thread::yield();
    juce::AudioBuffer<float> input (2, block);
    int misses = 0;
    std::vector<double> times ((size_t) blocks);
    const auto cpu = std::clock();
    const auto start = juce::Time::getHighResolutionTicks();
    for (int i = 0; i < blocks; ++i)
    {
        for (int j = 0; j < block; ++j)
        {
            auto v = (float) (1 + i * block + j) / 8388608.f;
            input.setSample (0, j, v);
            input.setSample (1, j, -v);
        }
        const auto before = juce::Time::getHighResolutionTicks();
        core.process (input, 0, 1);
        times[(size_t) i] = 1.0e6 * juce::Time::highResolutionTicksToSeconds (juce::Time::getHighResolutionTicks() - before);
        if (input.getSample (0, 0) < 0.05f) ++misses;
    }
    const auto wall = juce::Time::highResolutionTicksToSeconds (juce::Time::getHighResolutionTicks() - start);
    const auto cpuSeconds = (double) (std::clock() - cpu) / CLOCKS_PER_SEC;
    running = false;
    editor.join();
    core.stopRecording();
    juce::AudioBuffer<float> take;
    core.copyLayerAudio (2, take);
    std::sort (times.begin(), times.end());
    std::cout << "block=" << block << " calls=" << blocks << " saves=" << snapshots
              << " misses=" << misses << " missingFrames=" << blocks * block - take.getNumSamples()
              << " wall=" << wall << " cpu=" << cpuSeconds
              << " p999us=" << times[(size_t) (blocks * 999 / 1000)] << " maxus=" << times.back()
              << " over=" << std::count_if (times.begin(), times.end(), [=] (double t) { return t > block * 1e6 / rate; })
              << std::endl;
    require (misses == 0 && take.getNumSamples() == blocks * block, "contention skipped native audio");
    for (int i = 0; i < take.getNumSamples(); ++i)
    {
        const auto expected = (float) (1 + i) / 8388608.f;
        require (take.getSample (0, i) == expected && take.getSample (1, i) == -expected, "misplaced input sample");
    }
}

static void checkSaveSize (bool editLoad)
{
    OramAudioCore core;
    core.prepare (48000, 512, 2);
    auto source = makeSignal (48000 * 30 + 7, [] (int ch, int) { return ch ? -0.125f : 0.125f; });
    for (int slot = 1; slot <= 4; ++slot)
        require (core.loadAudioToFirstEmpty (source, 48000) == slot, "four 30 s layers");
    core.selectLayer (2);
    require (core.startRecordingSelected (true), "overdub before host snapshot");
    const int saves = editLoad ? 8 : 1;
    uint64_t digest = 14695981039346656037ULL;
    size_t total = 0;
    double cpu = 0.0;
    for (int run = 0; run < saves; ++run)
    {
        // Fix work and payload on both revisions. This is a cost control,
        // separate from the unconstrained concurrent editor in --stress.
        const auto started = std::clock();
        juce::MemoryOutputStream state;
        if (editLoad)
            for (int i = 0; i < 64; ++i)
            {
                core.setSelectedPan (i % 2 ? -0.25f : 0.25f);
                core.snapshot();
            }
        runBlocks (core, 64, 512, 0.01f);
        core.writeStateToStream (state);
        cpu += (double) (std::clock() - started) / CLOCKS_PER_SEC;
        total += state.getDataSize();
        auto* bytes = static_cast<const uint8_t*> (state.getData());
        for (size_t i = 0; i < state.getDataSize(); ++i)
            digest = (digest ^ bytes[i]) * 1099511628211ULL;
    }
    std::cout << "bytes=" << total << " fnv1a=" << digest << " saves=" << saves << " cpu=" << cpu << std::endl;
}

static void checkLongPlayback()
{
    constexpr int frames = 44100 * 1800;
    constexpr int block = 512;
    OramAudioCore core;
    core.prepare (44100, block, 2);
    auto source = makeSignal (513, [] (int, int) { return 0.125f; });
    for (int slot = 1; slot <= 4; ++slot)
        require (core.loadAudioToFirstEmpty (source, 44100) == slot, "four layers");
    runBlocks (core, 100, block);
    std::atomic<bool> running {true};
    std::thread editor ([&] {
        while (running.load())
        {
            core.setSelectedPan (0);
            core.snapshot();
            std::this_thread::yield();
        }
    });
    std::vector<double> times;
    times.reserve (frames / block + 1);
    int missing = 0, over = 0;
    const auto cpu = std::clock();
    for (int start = 0; start < frames; start += block)
    {
        const auto count = std::min (block, frames - start);
        juce::AudioBuffer<float> audio (2, count);
        audio.clear();
        const auto before = juce::Time::getHighResolutionTicks();
        core.process (audio, 0, 1);
        const double us = 1e6 * juce::Time::highResolutionTicksToSeconds (juce::Time::getHighResolutionTicks() - before);
        times.push_back (us);
        if (us > count * 1e6 / 44100.0) ++over;
        for (int i = 0; i < count; ++i)
            if (std::abs (audio.getSample (0, i) - 0.35355339f) > 1e-5f
                || audio.getSample (0, i) != audio.getSample (1, i)) ++missing;
    }
    running = false;
    editor.join();
    std::sort (times.begin(), times.end());
    std::cout << "block=" << block << " calls=" << times.size() << " missingFrames=" << missing
              << " cpu=" << (double) (std::clock() - cpu) / CLOCKS_PER_SEC
              << " p999us=" << times[times.size() * 999 / 1000] << " maxus=" << times.back()
              << " over=" << over << std::endl;
    require (missing == 0, "four-layer timeline mismatch");
}

// No intervening playback callback. Both commands arrive in one mailbox
// update and the new loop must come in at its first transient's full level.
static void checkImmediateOverdub()
{
    OramAudioCore core;
    core.prepare (48000, 4, 2);
    require (core.startRecordingSelected (false), "immediate capture");
    auto block = makeSignal (4, [] (int, int i) { return (float) (i + 1) * 0.125f; });
    core.process (block, 0, 1);
    core.stopRecording();
    require (core.startRecordingSelected (true), "immediate dub");
    block.clear();
    core.process (block, 0, 1);
    require (std::abs (block.getSample (0, 0) - 0.125f / std::sqrt (2.0f)) < 1e-6f, "first dub transient");
    core.stopRecording();

    // Also exercise JUCE buffer metadata under ThreadSanitizer.
    std::thread pan ([&] {
        for (int i = 0; i < 1000; ++i)
            core.setSelectedPan ((i % 2) ? -0.1f : 0.1f);
    });
    juce::AudioBuffer<float> dest;
    for (int i = 0; i < 1000; ++i)
        core.copyLayerAudio (1, dest);
    pan.join();
    require (dest.getNumSamples() == 4 && dest.getSample (0, 0) == 0.125f, "copy during pan");
}

// Run a second callback during the host's first write. The saved PCM
// must stop exactly at the playhead in the header, even for a later slot.
static void checkSaveBoundary()
{
    OramAudioCore core;
    core.prepare (48000, 16, 2);
    auto source = makeSignal (64, [] (int, int) { return 0.125f; });
    for (int slot = 1; slot <= 2; ++slot)
        require (core.loadAudioToFirstEmpty (source, 48000) == slot, "save fixture layer");
    core.selectLayer (2);
    require (core.startRecordingSelected (true), "save fixture overdub");
    runBlocks (core, 1, 16, 0.25f);
    struct DelayedStream final : juce::MemoryOutputStream
    {
        explicit DelayedStream (OramAudioCore& engine) : owner (engine) {}
        bool write (const void* data, size_t bytes) override
        {
            if (getPosition() == 0)
                runBlocks (owner, 1, 16, 0.25f);
            return MemoryOutputStream::write (data, bytes);
        }
        OramAudioCore& owner;
    } out (core);
    core.writeStateToStream (out);
    OramAudioCore copy;
    juce::MemoryInputStream input (out.getData(), out.getDataSize(), false);
    require (copy.readStateFromStream (input), "delayed host save");
    const auto take = layerAudio (copy, 2);
    require (copy.snapshot()[1].playheadPct == 25.0 && core.snapshot()[1].playheadPct == 50.0,
             "saved and live cursors");
    require (take.getSample (0, 15) > 0.29f && take.getSample (0, 16) == 0.125f,
             "saved overdub crosses the stored cursor");
}

static void checkConcurrentSaves (int block)
{
    OramAudioCore core;
    core.prepare (48000, block, 2);
    // A callback writes a complete or partial cycle. Only the frames
    // before the saved cursor should be one lap ahead of the rest.
    auto source = makeSignal (64, [] (int ch, int) { return ch ? -0.125f : 0.125f; });
    require (core.loadAudioToFirstEmpty (source, 48000) == 1, "load stereo");
    runBlocks (core, 64, 64);
    require (core.startRecordingSelected (true), "start stereo overdub");
    std::atomic<bool> running { true };
    std::atomic<int> blocks { 0 }, gaps { 0 };
    std::thread audio ([&] {
        juce::AudioBuffer<float> input (2, block);
        while (running.load())
        {
            for (int i = 0; i < block; ++i)
            {
                input.setSample (0, i, 0.00001f);
                input.setSample (1, i, -0.00001f);
            }
            core.process (input, 0, 1);
            if (input.getSample (0, 0) < 0.01f) ++gaps;
            ++blocks;
        }
    });
    while (blocks.load() < 5) std::this_thread::yield();
    bool ok = true;
    juce::MemoryBlock state;
    for (int n = 0; n < 32; ++n)
    {
        juce::MemoryOutputStream out (state, false);
        core.writeStateToStream (out);
        OramAudioCore copy;
        copy.prepare (48000, 64, 2);
        juce::MemoryInputStream input (out.getData(), out.getDataSize(), false);
        ok &= copy.readStateFromStream (input);
        juce::AudioBuffer<float> data;
        ok &= copy.copyLayerAudio (1, data);
        if (data.getNumSamples() != 64)
        {
            ok = false;
            break;
        }
        const int cursor = juce::roundToInt (copy.snapshot()[0].playheadPct * 64.0 / 100.0);
        const float first = data.getSample (0, 0);
        const float last = data.getSample (0, 63);
        const float rawNext = last + 0.7f * 0.00001f;
        const float nextLap = rawNext <= 0.95f ? rawNext : 0.95f + 0.05f * (rawNext - 0.95f) / (rawNext - 0.90f);
        // The tight audio loop can finish the full 120 s maxRecordSeconds overdub
        // (an exact multiple of 64 frames), leaving all frames uniform at `last`.
        const bool completedFullTake = ! core.snapshot()[0].recording && std::abs (first - last) < 1e-7f;
        for (int i = 0; i < data.getNumSamples(); ++i)
        {
            const float expected = (! completedFullTake && i < cursor) ? nextLap : last;
            ok &= data.getSample (0, i) == -data.getSample (1, i)
               && std::abs (data.getSample (0, i) - expected) < 1e-7f;
        }
    }
    core.stopRecording();
    for (int i = 0; i < 16; ++i)
    {
        History entry;
        ok &= core.loadAudioToFirstEmpty (source, 48000, &entry) == 2;
        ok &= core.applyHistory (entry);
        juce::MemoryInputStream input (state, false);
        ok &= core.readStateFromStream (input);
    }
    running = false;
    audio.join();
    require (ok, "torn stereo or failed concurrent edit");
    require (gaps.load() == 0, "a concurrent edit interrupted playback");
}

static void checkOverdubMonitorIsolation()
{
    constexpr double rate = 48000.0;
    constexpr int frames = 128;

    // 1. inputMonitor == 0.0f: zero live input bleed during overdub
    {
        OramAudioCore core;
        core.prepare (rate, frames, 2);
        auto bed = makeSignal (frames, [] (int, int) { return 0.2f; });
        require (core.loadAudioToFirstEmpty (bed, rate) == 1, "load overdub bed");
        require (core.startRecordingSelected (true), "start overdub zero monitor");
        auto block = makeSignal (frames, [] (int, int) { return 0.4f; });
        core.process (block, 0.0f, 1.0f);
        const float expectedPass1 = 0.2f / std::sqrt (2.0f);
        for (int i = 0; i < frames; ++i)
            require (std::abs (block.getSample (0, i) - expectedPass1) < 1.0e-5f,
                     "input bled into output at inputMonitor == 0");
        // Second lap plays the committed overdub (0.2 + 0.4 * 0.7 = 0.48)
        block.clear();
        core.process (block, 0.0f, 1.0f);
        const float expectedPass2 = 0.48f / std::sqrt (2.0f);
        require (std::abs (block.getSample (0, 0) - expectedPass2) < 1.0e-5f,
                 "committed overdub missing on next lap");
        core.stopRecording();
    }

    // 2. inputMonitor == 1.0f: no +3.5 dB double-monitor on the live pass
    {
        OramAudioCore core;
        core.prepare (rate, frames, 2);
        auto silence = makeSignal (frames, [] (int, int) { return 0.0f; });
        require (core.loadAudioToFirstEmpty (silence, rate) == 1, "load silent bed");
        require (core.startRecordingSelected (true), "start overdub unity monitor");
        auto block = makeSignal (frames, [] (int, int) { return 0.4f; });
        core.process (block, 1.0f, 1.0f);
        for (int i = 0; i < frames; ++i)
            require (std::abs (block.getSample (0, i) - 0.4f) < 1.0e-5f,
                     "double-monitor bleed at inputMonitor == 1");
        core.stopRecording();
    }
}

static void checkResamplerAliasFloor()
{
    // 2x speed-up at 48 kHz: 14.4 kHz is above new Nyquist (12 kHz) and must be attenuated > 60 dB
    {
        const int in = 48000, out = 24000;
        std::vector<float> source ((size_t) in), dest ((size_t) out);
        for (int i = 0; i < in; ++i)
            source[(size_t) i] = (float) std::sin (twoPi * 14400.0 * i / in);
        OramAudioCore::resample (source.data(), in, dest.data(), out, 2.0, true);
        double energy = 0.0;
        for (auto v : dest)
            energy += (double) v * v;
        const auto rms = std::sqrt (energy / out);
        require (rms < 1.0e-3, "2x speed-up alias floor rms " + std::to_string (rms));
    }

    // 96 kHz -> 44.1 kHz: 25 kHz tone (just above 22.05 kHz Nyquist) attenuated > 60 dB
    {
        const int in = 96000, out = 44100;
        std::vector<float> source ((size_t) in), dest ((size_t) out);
        for (int i = 0; i < in; ++i)
            source[(size_t) i] = (float) std::sin (twoPi * 25000.0 * i / in);
        OramAudioCore::resample (source.data(), in, dest.data(), out, (double) in / out, true);
        double energy = 0.0;
        for (auto v : dest)
            energy += (double) v * v;
        const auto rms = std::sqrt (energy / out);
        require (rms < 1.0e-3, "96k->44.1k near-Nyquist alias floor rms " + std::to_string (rms));
    }
}

static void checkCoreParity()
{
    constexpr double rate = 48000.0;

    // 1. Wait-free 0.95 / 150 ms master peak limiter + smooth release
    {
        OramAudioCore core;
        core.prepare (rate, 512, 2);
        auto hot = makeSignal (512, [] (int, int) { return 0.6f; });
        for (int s = 1; s <= 4; ++s)
            require (core.loadAudioToFirstEmpty (hot, rate) == s, "load hot layer");
        juce::AudioBuffer<float> block (2, 512);
        block.clear();
        core.process (block, 0.0f, 1.0f);
        const float peak = block.getMagnitude (0, 512);
        require (std::isfinite (peak) && peak <= 0.95f + 1.0e-6f && peak > 0.90f,
                 "master limiter failed to hold 0.95 ceiling: " + std::to_string (peak));

        // Mute all layers and feed a quiet probe to verify 150 ms release recovery
        for (int s = 1; s <= 4; ++s)
        {
            core.selectLayer (s);
            core.toggleMuteSelected();
        }
        // Let mute smoothing settle while feeding quiet monitor signal
        std::vector<float> levels;
        for (int b = 0; b < 30; ++b)
        {
            for (int ch = 0; ch < 2; ++ch)
                juce::FloatVectorOperations::fill (block.getWritePointer (ch), 0.2f, 512);
            core.process (block, 1.0f, 0.0f);
            levels.push_back (block.getSample (0, 511));
        }
        require (levels.front() < 0.19f && levels.back() > 0.18f && levels.back() > levels.front(),
                 "master limiter did not release smoothly");
    }

    // 2. Gentle overdub soft ceiling above 0.95 (identity below 0.95)
    {
        OramAudioCore core;
        core.prepare (rate, 128, 2);
        auto base = makeSignal (128, [] (int, int) { return 0.9f; });
        require (core.loadAudioToFirstEmpty (base, rate) == 1, "load loud base");
        require (core.startRecordingSelected (true), "start repeated overdub");
        runBlocks (core, 20, 128, 0.8f);
        core.stopRecording();
        const auto saved = layerAudio (core, 1);
        for (int i = 0; i < 128; ++i)
        {
            const float v = saved.getSample (0, i);
            require (std::isfinite (v) && v > 0.95f && v < 1.0f,
                     "overdub soft ceiling out of (0.95, 1.0): " + std::to_string (v));
        }
    }

    // 3. ~5 ms outgoing tail crossfade on writeBackSelectedAudio and applyHistory
    {
        OramAudioCore core;
        core.prepare (rate, 512, 2);
        const int frames = 48000;
        auto step = makeSignal (frames, [&] (int, int i) { return i < frames / 2 ? 0.5f : -0.5f; });
        require (core.loadAudioToFirstEmpty (step, rate) == 1, "load step signal");
        juce::AudioBuffer<float> block (2, 64);
        block.clear();
        core.process (block, 0.0f, 1.0f);
        const float posLevel = 0.5f / std::sqrt (2.0f);
        const float negLevel = -0.5f / std::sqrt (2.0f);
        require (std::abs (block.getSample (0, 63) - posLevel) < 1.0e-5f, "pre-swap level");

        History edit;
        require (core.reverseSelected (&edit), "reverse for swap crossfade");
        juce::AudioBuffer<float> afterEdit (2, 512);
        afterEdit.clear();
        core.process (afterEdit, 0.0f, 1.0f);
        require (std::abs (afterEdit.getSample (0, 0) - posLevel) < 1.0e-4f, "swap did not start from outgoing tail");
        float maxStep = 0.0f;
        for (int i = 1; i < 512; ++i)
            maxStep = std::max (maxStep, std::abs (afterEdit.getSample (0, i) - afterEdit.getSample (0, i - 1)));
        require (maxStep < 0.02f, "click on writeBackSelectedAudio swap: " + std::to_string (maxStep));
        require (std::abs (afterEdit.getSample (0, 300) - negLevel) < 1.0e-4f, "swap did not reach incoming audio");

        // Undo via applyHistory also crossfades smoothly back to +0.5
        require (core.applyHistory (edit), "undo for swap crossfade");
        juce::AudioBuffer<float> afterUndo (2, 512);
        afterUndo.clear();
        core.process (afterUndo, 0.0f, 1.0f);
        require (std::abs (afterUndo.getSample (0, 0) - negLevel) < 1.0e-4f, "undo did not start from outgoing tail");
        float maxUndoStep = 0.0f;
        for (int i = 1; i < 512; ++i)
            maxUndoStep = std::max (maxUndoStep, std::abs (afterUndo.getSample (0, i) - afterUndo.getSample (0, i - 1)));
        require (maxUndoStep < 0.02f, "click on applyHistory swap: " + std::to_string (maxUndoStep));
        require (std::abs (afterUndo.getSample (0, 300) - posLevel) < 1.0e-4f, "undo did not reach restored audio");
    }
}

int main (int argc, char** argv)
{
    try
    {
        if (argc == 2 && std::string (argv[1]) == "--manual-origin")
            return checkTakeOrigin (false);
        if (argc == 2 && std::string (argv[1]) == "--timed-origin")
            return checkTakeOrigin (true);
        if (argc == 2 && (std::string (argv[1]) == "--save-size" || std::string (argv[1]) == "--save-edits"))
        {
            checkSaveSize (std::string (argv[1]) == "--save-edits");
            return 0;
        }
        if (argc == 2 && std::string (argv[1]) == "--long")
        {
            checkLongPlayback();
            return 0;
        }
        if (argc == 3 && std::string (argv[1]) == "--stress")
        {
            checkConcurrentCapture (std::stoi (argv[2]), 8000);
            return 0;
        }
        require (argc == 1, "unknown core test option");
        checkLegacyRecall();
        for (double rate : {44100.0, 48000.0, 96000.0})
            for (int channels : {1, 2})
                for (int frames : {64, 128, 512, 1024})
                    checkCore(rate, channels, frames);
        for (bool reverse : {false, true})
        {
            checkRegionEdges (reverse);
            for (bool timed : {false, true})
            {
                checkShortOverdub (reverse, timed);
                for (double rate : {44100.0, 48000.0})
                    for (int channels : {1, 2})
                    {
                        checkCaptureTimeline (rate, channels, timed, reverse, {64});
                        checkCaptureTimeline (rate, channels, timed, reverse, {1, 31, 127, 7, 256, 19});
                    }
            }
        }
        checkMarkerRoundingAndSilence();
        checkRestoreValidation();
        checkResampler();
        checkFilterCutoff();
        checkPeriodicFilters();
        checkRoomTail();
        checkFirstPlaybackControls();
        checkSourceTransitions();
        checkHistory();
        checkPrepareStopsTakeOnRateChange();
       #if ORAM_LOCK_AUDIT
        checkAudioLockStaysShort();
       #endif
        checkImmediateOverdub();
        checkSaveBoundary();
        checkConcurrentSaves (64);
        checkConcurrentSaves (16);
        checkConcurrentCapture (64, 2000);
        checkOverdubMonitorIsolation();
        checkResamplerAliasFloor();
        checkCoreParity();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    std::cout << "native core tests passed" << std::endl;
    return 0;
}
