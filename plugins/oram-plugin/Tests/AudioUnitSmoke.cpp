#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

static void check(OSStatus result, const char* operation)
{
    if (result != noErr)
    {
        std::cerr << operation << " failed (" << result << ")\n";
        std::exit(1);
    }
}

static OSStatus supplyInput(void*, AudioUnitRenderActionFlags*, const AudioTimeStamp*,
                            UInt32, UInt32 frames, AudioBufferList* data)
{
    for (UInt32 i = 0; i < data->mNumberBuffers; ++i)
    {
        auto& buffer = data->mBuffers[i];
        if (!buffer.mData)
            return kAudio_ParamError;
        std::fill_n(static_cast<float*>(buffer.mData), frames * buffer.mNumberChannels, 0.25f);
    }
    return noErr;
}

int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    auto url = CFURLCreateFromFileSystemRepresentation(nullptr,
            reinterpret_cast<const UInt8*>(argv[1]), std::strlen(argv[1]), true);
    auto bundle = CFBundleCreate(nullptr, url);
    if (!bundle)
        return 1;
    auto factory = reinterpret_cast<AudioComponentFactoryFunction>(
            CFBundleGetFunctionPointerForName(bundle, CFSTR("ORAMAUFactory")));
    if (!factory)
        return 1;

    AudioComponentDescription desc {kAudioUnitType_Effect, 'Oram', 'Sflb', 0, 0};
    auto component = AudioComponentRegister(&desc, CFSTR("ORAM staged test"), 1, factory);
    if (!component)
        return 1;
    AudioUnit unit = nullptr;
    check(AudioComponentInstanceNew(component, &unit), "instantiate");
    AudioStreamBasicDescription format {48000, kAudioFormatLinearPCM,
        kAudioFormatFlagsNativeFloatPacked | kAudioFormatFlagIsNonInterleaved,
        sizeof(float), 1, sizeof(float), 1, 32, 0};
    for (auto scope : {kAudioUnitScope_Input, kAudioUnitScope_Output})
        check(AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, scope, 0,
                                  &format, sizeof(format)), "format");
    AURenderCallbackStruct callback {supplyInput, nullptr};
    check(AudioUnitSetProperty(unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input,
                              0, &callback, sizeof(callback)), "input");
    check(AudioUnitInitialize(unit), "initialize");
    float samples[128] {};
    AudioBufferList output {1, {{1, sizeof(samples), samples}}};
    AudioTimeStamp timestamp {};
    timestamp.mFlags = kAudioTimeStampSampleTimeValid;
    AudioUnitRenderActionFlags flags = 0;
    check(AudioUnitRender(unit, &flags, &timestamp, 0, 128, &output), "render");
    if (!std::all_of(std::begin(samples), std::end(samples), [](float sample) {
            return std::abs(sample - 0.25f) < 1e-5f;
        }))
        return 1;
    check(AudioUnitUninitialize(unit), "uninitialize");
    check(AudioComponentInstanceDispose(unit), "dispose");
    CFRelease(bundle);
    CFRelease(url);
    std::cout << "Staged Audio Unit rendered 128 mono samples at 48 kHz\n";
}
