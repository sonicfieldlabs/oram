#include <juce_audio_processors_headless/juce_audio_processors_headless.h>
#include "HostTimeline.h"

int main (int argc, char** argv)
{
    if (argc != 3)
        return 2;
    const juce::ScopedJuceInitialiser_GUI init;
    juce::VST3PluginFormatHeadless format;
    juce::OwnedArray<juce::PluginDescription> types;
    format.findAllTypesForFile (types, argv[1]);
    if (types.size() != 1)
        return 1;
    juce::String error;
    auto plugin = format.createInstanceFromDescription (*types[0], 48000.0, 128, error);
    if (plugin == nullptr)
    {
        std::cerr << error << '\n';
        return 1;
    }
    plugin->setPlayConfigDetails (2, 2, 48000.0, 128);
    plugin->prepareToPlay (48000.0, 128);

    juce::MemoryBlock take, state;
    if (! juce::File (argv[2]).loadFileAsData (take))
        return 1;
    juce::XmlElement wrapper ("VST3PluginState");
    wrapper.createNewChildElement ("IComponent")->addTextElement (take.toBase64Encoding());
    juce::AudioProcessor::copyXmlToBinary (wrapper, state);
    plugin->setStateInformation (state.getData(), (int) state.getSize());

    int offset = 0;
    juce::MidiBuffer midi;
    for (int frames : HostTimeline::blocks)
    {
        juce::AudioBuffer<float> buffer (2, frames);
        buffer.clear();
        plugin->processBlock (buffer, midi);
        for (int ch = 0; ch < 2; ++ch)
            if (! HostTimeline::verify (buffer.getReadPointer (ch), offset, frames))
                return 1;
        offset += frames;
    }
    plugin->releaseResources();
    std::cout << "Staged VST3 recalled and rendered " << offset << " stereo frames at 48 kHz\n";
}
