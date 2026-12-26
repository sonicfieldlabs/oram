#pragma once

#include <cmath>
#include <iostream>

// A 197-frame take with two distinct markers. The first six renders span
// multiple cycles and end on different offsets in the recorded material.
namespace HostTimeline
{
constexpr int length = 197;
constexpr int blocks[] = { 1, 31, 127, 7, 128, 111 };

inline float input (int frame)
{
    return frame == 0 ? 0.25f : frame == 129 ? -0.125f : 0.0f;
}

inline bool verify (const float* samples, int offset, int frames)
{
    for (int i = 0; i < frames; ++i)
    {
        const auto marker = input ((offset + i) % length);
        // The first transient must already have the saved centre-pan gain.
        if (! std::isfinite (samples[i]) || std::abs (samples[i] - marker / std::sqrt (2.0f)) > 1.0e-6f)
        {
            std::cerr << "Unexpected sample " << samples[i] << " at host frame " << offset + i << '\n';
            return false;
        }
    }
    return true;
}
}
