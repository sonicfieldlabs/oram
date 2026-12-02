#include "../Source/OramAudioCore.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

static void require (bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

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

int main()
{
    try
    {
        checkLegacyRecall();
        for (double rate : {44100.0, 48000.0, 96000.0})
            for (int channels : {1, 2})
                for (int frames : {64, 128, 512, 1024})
                    checkCore(rate, channels, frames);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
