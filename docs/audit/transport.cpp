// Standalone diagnostic. Link with the same core and JUCE objects as ORAMCoreTests.
#include "OramAudioCore.h"
#include <iostream>

int main()
{
    constexpr int frames = 64;
    for (const int split : { 1, 2, 3, 4 })
    {
        OramAudioCore core;
        core.prepare (48000.0, frames, 2);
        if (! core.startRecordingSelected (false))
            return 1;
        juce::AudioBuffer<float> block (2, frames);
        for (int b = 0; b < split; ++b)
        {
            block.clear();
            if (b == 0)
                block.setSample (0, 0, 0.5f);
            core.process (block, 0.0f, 1.0f);
        }
        core.stopRecording();
        int first = -1;
        for (int b = 0; b < split; ++b)
        {
            block.clear();
            core.process (block, 0.0f, 1.0f);
            for (int i = 0; i < frames && first < 0; ++i)
                if (block.getSample (0, i) != 0.0f)
                    first = b * frames + i;
        }
        std::cout << "recorded=" << split * frames << " first_impulse=" << first << '\n';
    }
}
