#include "../Source/PluginProcessor.h"
#include "HostTimeline.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static void require (bool condition, const std::string& message)
{
    if (! condition)
        throw std::runtime_error (message);
}

static void runBlocks (OramAudioProcessor& processor, int blocks, int frames, float input)
{
    juce::AudioBuffer<float> buffer (2, frames);
    juce::MidiBuffer midi;
    for (int b = 0; b < blocks; ++b)
    {
        for (int ch = 0; ch < 2; ++ch)
            juce::FloatVectorOperations::fill (buffer.getWritePointer (ch), input, frames);
        processor.processBlock (buffer, midi);
    }
}

static double duration (OramAudioProcessor& processor, int layer)
{
    return processor.audioCore().snapshot()[(size_t) layer - 1].durationSeconds;
}

static void checkUndoRedo()
{
    const double rate = 48000.0;
    OramAudioProcessor processor;
    processor.prepareToPlay (rate, 256);

    processor.selectLayer (1);
    processor.startRecordingSelected (false);
    runBlocks (processor, 8, 256, 0.5f);
    processor.stopRecording();
    require (std::abs (duration (processor, 1) - 2048.0 / rate) < 1e-9, "recorded layer 1");

    processor.selectLayer (2);
    processor.startRecordingSelected (false);
    runBlocks (processor, 4, 256, 0.25f);
    processor.stopRecording();

    processor.undo();
    require (processor.audioCore().snapshot()[1].empty, "undo removed the layer 2 take");
    require (std::abs (duration (processor, 1) - 2048.0 / rate) < 1e-9, "undo kept layer 1");
    processor.redo();
    require (std::abs (duration (processor, 2) - 1024.0 / rate) < 1e-9, "redo restored the layer 2 take");

    processor.selectLayer (1);
    processor.clearSelectedLayer();
    require (processor.audioCore().snapshot()[0].empty, "cleared layer 1");
    processor.undo();
    require (std::abs (duration (processor, 1) - 2048.0 / rate) < 1e-9, "undo clear");

    processor.resetAll();
    processor.undo();
    require (! processor.audioCore().snapshot()[0].empty && ! processor.audioCore().snapshot()[1].empty, "undo reset");

    // an empty layer can't be cleared, and that leaves the redo stack alone
    processor.undo();
    processor.selectLayer (4);
    processor.clearSelectedLayer();
    require (processor.status().contains ("already empty"), "no-op clear reported");
    processor.redo();
    require (processor.status() == "redo", "no-op clear did not discard redo");

    processor.undo();
    processor.undo();
    processor.undo();
    processor.undo();
    processor.undo();
    require (processor.status() == "nothing to undo", "history runs out cleanly");
}

static void checkHostStateRoundTrip()
{
    OramAudioProcessor source;
    source.prepareToPlay (44100.0, 128);
    source.startRecordingSelected (false);
    runBlocks (source, 10, 128, 0.3f);
    source.stopRecording();

    juce::MemoryBlock state;
    source.getStateInformation (state);

    OramAudioProcessor restored;
    restored.prepareToPlay (96000.0, 128);
    restored.setStateInformation (state.getData(), (int) state.getSize());
    // converted length is rounded to whole samples at the new rate
    const double halfSample = 0.5 / 96000.0;
    const double restoredDuration = duration (restored, 1);
    require (std::abs (restoredDuration - 1280.0 / 44100.0) <= halfSample, "host state restored at a new rate");
    restored.undo();
    require (restored.status() == "nothing to undo", "restore starts a fresh history");

    // a truncated project leaves the current state alone
    restored.setStateInformation (state.getData(), (int) state.getSize() - 3);
    require (std::abs (duration (restored, 1) - restoredDuration) < 1e-12, "truncated state ignored");
}

static void writeHostTake (const juce::File& file)
{
    OramAudioProcessor processor;
    processor.prepareToPlay (48000.0, 128);
    processor.startRecordingSelected (false);
    juce::MidiBuffer midi;
    int offset = 0;
    for (int frames : {31, 64, 102})
    {
        juce::AudioBuffer<float> buffer (2, frames);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < frames; ++i)
                buffer.setSample (ch, i, HostTimeline::input (offset + i));
        processor.processBlock (buffer, midi);
        offset += frames;
    }
    processor.stopRecording();
    require (offset == HostTimeline::length, "host fixture length");
    juce::MemoryBlock state;
    processor.getStateInformation (state);
    require (file.replaceWithData (state.getData(), state.getSize()), "could not save host fixture");
}

int main (int argc, char** argv)
{
    const juce::ScopedJuceInitialiser_GUI juce;
    try
    {
        checkUndoRedo();
        checkHostStateRoundTrip();
        if (argc == 2)
            writeHostTake (juce::File (argv[1]));
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    std::cout << "processor tests passed" << std::endl;
    return 0;
}
