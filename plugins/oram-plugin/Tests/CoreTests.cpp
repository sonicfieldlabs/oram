#include "../Source/OramAudioCore.h"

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
// The audio thread try-locks stateLock; if another thread holds it for long,
// process() drops the loops for that block. Every lock section is audited for
// heap activity and hold time while the heavy operations run.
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
    std::cout << "audio lock: " << allocations << " heap changes, longest hold " << held << " ms" << std::endl;
    require (allocations == 0, "heap allocation or free while holding the audio lock");
    require (held < 5.0, "audio lock held for " + std::to_string (held) + " ms");
}

int main()
{
    try
    {
        checkLegacyRecall();
        for (double rate : {44100.0, 48000.0, 96000.0})
            for (int channels : {1, 2})
                for (int frames : {64, 128, 512, 1024})
                    checkCore(rate, channels, frames);
        checkRestoreValidation();
        checkResampler();
        checkFilterCutoff();
        checkHistory();
        checkPrepareStopsTakeOnRateChange();
        checkAudioLockStaysShort();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    std::cout << "native core tests passed" << std::endl;
    return 0;
}
