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

static void checkEditor()
{
    OramAudioProcessor processor;
    processor.prepareToPlay (48000, 128);
    processor.startRecordingSelected (false);
    runBlocks (processor, 4, 128, 0.125f);
    processor.stopRecording();
    require (processor.setLoopRegion (25, 75, true), "set range from editor");
    processor.undo();
    require (! processor.audioCore().snapshot()[0].loopEnabled, "editor range undo");
    processor.redo();
    require (std::abs (processor.audioCore().snapshot()[0].loopStartPct - 25) < 0.1, "editor range redo");
    processor.selectLayer (2);
    processor.startRecordingSelected (false);
    runBlocks (processor, 8, 128, 0.125f);
    processor.stopRecording();
    require (processor.setLoopRegion (60, 80, true), "second loop");
    processor.selectLayer (1);
    std::unique_ptr<juce::AudioProcessorEditor> editor (processor.createEditor());
    juce::ComboBox* selector = nullptr;
    juce::Slider* end = nullptr;
    juce::TextButton* resetBtn = nullptr;
    juce::TextButton* undoBtn = nullptr;
    juce::TextButton* redoBtn = nullptr;
    juce::TextButton* reverseBtn = nullptr;
    for (auto* child : editor->getChildren())
    {
        if (auto* combo = dynamic_cast<juce::ComboBox*> (child)) selector = combo;
        if (child->getTitle() == "Loop end") end = dynamic_cast<juce::Slider*> (child);
        if (auto* btn = dynamic_cast<juce::TextButton*> (child))
        {
            if (btn->getButtonText() == "Reset") resetBtn = btn;
            if (btn->getButtonText() == "Undo") undoBtn = btn;
            if (btn->getButtonText() == "Redo") redoBtn = btn;
            if (btn->getButtonText() == "Reverse Play") reverseBtn = btn;
        }
    }
    require (selector && end && resetBtn && undoBtn && redoBtn && reverseBtn, "editor controls");
    require (processor.canUndo() && ! processor.canRedo(), "undo/redo availability");
    require (undoBtn->isEnabled() && ! redoBtn->isEnabled(), "undo/redo button sync");

    // C6: Reset requires two-step confirmation so a single click never wipes layers.
    require (resetBtn->onClick != nullptr && reverseBtn->onClick != nullptr, "button handlers wired");
    resetBtn->onClick();
    require (! processor.audioCore().snapshot()[0].empty, "single Reset click must not clear layers");
    require (resetBtn->getButtonText() == "Confirm?", "Reset armed label");
    resetBtn->onClick();
    require (processor.audioCore().snapshot()[0].empty, "second Reset click clears layers");
    require (resetBtn->getButtonText() == "Reset", "Reset disarmed after confirm");
    processor.undo();
    require (! processor.audioCore().snapshot()[0].empty, "undo restored after confirmed reset");

    selector->setSelectedId (2, juce::sendNotificationSync);
    end->setValue (90.0, juce::sendNotificationSync);
    const auto edited = processor.audioCore().snapshot()[1];
    require (std::abs (edited.loopStartPct - 60) < 0.1 && std::abs (edited.loopEndPct - 90) < 0.1,
             "end edit retained new layer start");
    reverseBtn->onClick();
    require (processor.audioCore().snapshot()[1].playbackReverse, "reverse playback toggled");
    for (const int width : { 700, 760, 1400 })
    {
        editor->setSize (width, width == 700 ? 520 : width == 760 ? 560 : 1040);
        int controls = 0;
        for (auto* c : editor->getChildren())
        {
            if (! (dynamic_cast<juce::Button*> (c) || dynamic_cast<juce::Slider*> (c)
                   || dynamic_cast<juce::TextEditor*> (c) || dynamic_cast<juce::ComboBox*> (c)))
                continue;
            ++controls;
            require (editor->getLocalBounds().contains (c->getBounds()) && c->getHeight() >= 22
                     && c->getWidth() >= 48, "clipped plug-in control");
        }
        require (controls >= 20, "missing plug-in controls");
    }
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

template <typename Test>
static void waitFor (Test ready, const char* message)
{
    for (int i = 0; i < 1000 && ! ready(); ++i)
        juce::Thread::sleep (2);
    require (ready(), message);
}

static void checkParsedEffects()
{
    // The daemon includes optional fields with null values in model_dump().
    // These commands must use their defaults without swallowing explicit 0.
    for (const auto& effect : juce::StringArray { "fade_out", "lowpass", "reverb", "trim_start", "trim_end" })
    {
        OramAudioProcessor processor ([&] (const juce::String& path, const juce::var&) -> juce::var
        {
            if (path != "/actions/parse") return {};
            auto response = juce::JSON::parse (R"({"action":{"action":"apply_effect","target":"selected",
                "parameters":{"cutoff_hz":null,"q":null,"fade_seconds":null,"decay":null,"wet":null,"width":null,"narrow":null}}})");
            response["action"].getDynamicObject()->setProperty ("effect", effect);
            return response;
        });
        processor.prepareToPlay (48000, 64);
        auto& core = processor.audioCore();
        juce::AudioBuffer<float> source (2, 4800);
        source.clear();
        if (effect.startsWith ("trim") || effect == "reverb")
            source.setSample (1, 2400, 0.25f);
        else
            for (int i = 0; i < source.getNumSamples(); ++i)
                source.setSample (1, i, effect == "fade_out" ? 0.25f : 0.25f * std::cos (juce::MathConstants<float>::twoPi * (float) i / 48));
        require (core.loadAudioToFirstEmpty (source, 48000) == 1, "load command fixture");
        processor.requestCommand (effect);
        waitFor ([&] { return processor.status() == effect + " layer 1"; }, "parsed effect failed");
        juce::AudioBuffer<float> output;
        require (core.copyLayerAudio (1, output), "command erased short take");
        if (effect == "fade_out")
            require (output.getSample (1, 0) == 0.25f && std::abs (output.getSample (1, 2400) - 0.125f) < 0.001f
                     && output.getSample (1, 4799) == 0.0f, "null fade length became zero");
        else if (effect == "lowpass")
            require (output.getSample (1, 0) > 0.23f, "null cutoff became 20 Hz");
        else if (effect == "reverb")
            require (output.getRMSLevel (1, 0, 2400) > 1.0e-5f, "null wet became dry");
        else
        {
            const bool start = effect == "trim_start";
            require (output.getNumSamples() == (start ? 2500 : 2501) && output.getSample (1, start ? 100 : 2400) == 0.25f,
                     "trim lost the right-channel attack or silence margin");
        }
        processor.undo();
        require (core.copyLayerAudio (1, output) && output.getNumSamples() == source.getNumSamples()
                 && juce::exactlyEqual (output.getSample (1, 2400), source.getSample (1, 2400)), "command undo");
    }
}

static void checkDaemonJobs()
{
    juce::TemporaryFile sample (".wav");
    {
        std::unique_ptr<juce::OutputStream> file = sample.getFile().createOutputStream();
        auto writer = juce::WavAudioFormat().createWriterFor (file, juce::AudioFormatWriterOptions()
            .withSampleRate (48000).withNumChannels (1).withBitsPerSample (16));
        juce::AudioBuffer<float> audio (1, 256);
        juce::FloatVectorOperations::fill (audio.getWritePointer (0), 0.25f, 256);
        require (writer && writer->writeFromAudioSampleBuffer (audio, 0, 256), "write fixture WAV");
    }
    juce::WaitableEvent polling, release;
    std::atomic<int> submitted { 0 };
    OramAudioProcessor p ([&] (const juce::String& path, const juce::var& body) -> juce::var
    {
        if (path == "/plugin/generate?wait=false")
        {
            ++submitted;
            return juce::JSON::parse (R"({"job_id":"one","status":"ok"})");
        }
        if (path == "/jobs/one" && body.isVoid())
        {
            polling.signal();
            if (! release.wait (3000)) return {};
            auto response = juce::JSON::parse (R"({"job_id":"one","terminal":true,"status":"ok","sound":{"id":"fake"}})");
            response["sound"].getDynamicObject()->setProperty ("path", sample.getFile().getFullPathName());
            return response;
        }
        if (path == "/actions/parse")
        {
            const auto text = body["text"].toString();
            if (text == "pitch")
                return juce::JSON::parse (R"({"action":{"action":"apply_effect","target":2,"effect":"pitch"}})");
            if (text == "bars")
                return juce::JSON::parse (R"({"action":{"action":"record","target":2,"bars":1}})");
            return juce::JSON::parse (R"({"action":{"action":"select_layer","target":9}})");
        }
        return {};
    });
    p.prepareToPlay (48000.0, 128);
    juce::MemoryBlock empty;
    p.getStateInformation (empty);

    for (int test = 0; test < 4; ++test)
    {
        p.requestGenerate ("rain", "local", {}, 1);
        require (polling.wait (2000), "did not receive job ID");
        p.requestGenerate ("duplicate", "local", {}, 1);
        require (p.status().contains ("busy"), "unbounded dispatch");
        if (test == 0)
        {
            p.startRecordingSelected (false);
            runBlocks (p, 2, 128, 0.5f);
            p.requestCommand ("Stop!");
            require (! p.audioCore().snapshot()[0].recording, "typed Stop waited for generation");
            p.requestCommand ("pitch");
            waitFor ([&] { return p.status().contains ("duration-preserving"); }, "pitch explanation");
            require (p.audioCore().selectedLayer() == 1, "unsupported effect changed selection");
            p.resetAll();
        }
        else if (test == 1) p.setStateInformation (empty.getData(), (int) empty.getSize());
        else if (test == 2) p.requestCommand ("cancel placement");
        release.signal();
        waitFor ([&] { return ! p.generating(); }, "generation stalled");
        require (p.audioCore().snapshot()[0].empty == (test != 3), "incorrect late placement");
    }
    require (submitted == 4, "duplicate submission");
    runBlocks (p, 1, 128, 0);
    auto track = p.audioCore().snapshot()[0];
    require (track.peak > 0 && track.playheadPct == 50.0, "meter or playhead");
    p.requestCommand ("bars");
    waitFor ([&] { return p.status().contains ("host tempo"); }, "missing host tempo");
    p.requestCommand ("bad layer");
    waitFor ([&] { return p.status().contains ("single plug-in layer"); }, "out of range");
    require (p.audioCore().selectedLayer() == 1, "invalid target or tempo changed selection");
    p.requestCommand ("clear layer 1");
    require (! p.audioCore().snapshot()[0].empty, "missing confirmation");
    p.requestCommand ("confirm clear layer 1");
    require (p.audioCore().snapshot()[0].empty, "confirmation did not clear");
    p.requestCommand ("undo");
    require (! p.audioCore().snapshot()[0].empty, "typed undo");
    p.requestCommand ("clear layer 1");
    p.requestCommand ("redo");
    p.requestCommand ("undo");
    p.requestCommand ("confirm clear layer 1");
    require (! p.audioCore().snapshot()[0].empty, "stale confirmation");

    struct Host : juce::AudioPlayHead
    {
        juce::Optional<PositionInfo> getPosition() const override
        {
            PositionInfo pos;
            pos.setBpm (120.0);
            pos.setTimeSignature (TimeSignature { 3, 4 });
            return pos;
        }
    } host;
    p.setPlayHead (&host);
    runBlocks (p, 1, 128, 0);
    p.requestCommand ("bars");
    waitFor ([&] { return p.audioCore().snapshot()[1].recording; }, "bar capture");
    runBlocks (p, 564, 128, 0.25f);
    require (duration (p, 2) == 1.5 && ! p.audioCore().snapshot()[1].recording, "3/4 bar length");
    p.setPlayHead (nullptr);

    // C6: Transient poll errors/401s retry up to 5 times before failing, and recover if the daemon answers.
    {
        std::atomic<int> polls { 0 };
        OramDaemonClient recovering ([&] (const juce::String& path, const juce::var&) -> juce::var
        {
            if (path == "/plugin/generate?wait=false")
                return juce::JSON::parse (R"({"job_id":"retry-ok","status":"ok"})");
            if (path == "/jobs/retry-ok")
            {
                const int attempt = ++polls;
                if (attempt <= 2) return {}; // transient timeout / connection drop
                if (attempt == 3) return juce::JSON::parse (R"({"_http_status":401})");
                auto response = juce::JSON::parse (R"({"job_id":"retry-ok","terminal":true,"status":"ok","sound":{"id":"ok"}})");
                response["sound"].getDynamicObject()->setProperty ("path", sample.getFile().getFullPathName());
                return response;
            }
            return {};
        });
        const auto res = recovering.pluginGenerate ("rain", 1.0, "local", "auto", [] { return false; });
        require (res.ok && polls.load() == 4, "transient poll failures did not recover");
    }
    {
        std::atomic<int> polls { 0 };
        OramDaemonClient failing ([&] (const juce::String& path, const juce::var&) -> juce::var
        {
            if (path == "/plugin/generate?wait=false")
                return juce::JSON::parse (R"({"job_id":"retry-fail","status":"ok"})");
            if (path == "/jobs/retry-fail")
            {
                ++polls;
                return {};
            }
            return {};
        });
        const auto res = failing.pluginGenerate ("rain", 1.0, "local", "auto", [] { return false; });
        require (! res.ok && polls.load() == 5 && res.message.contains ("Lost job connection"),
                 "persistent poll failure did not exhaust retries");
    }
}

static void checkTransport (const juce::File& fixture)
{
    const auto cases = juce::JSON::parse (fixture);
    require (cases.isArray() && cases.size() > 0, "missing transport fixture");
    OramAudioProcessor processor;
    processor.prepareToPlay (48000, 128);
    for (const auto& entry : *cases.getArray())
    {
        const auto command = entry.getProperty ("text", {}).toString();
        const auto stop = entry.getProperty ("action", {}).toString() == "stop_recording";
        if (stop)
        {
            processor.startRecordingSelected (false);
            runBlocks (processor, 1, 128, 0.125f);
            require (processor.audioCore().snapshot()[0].recording, "active take");
        }
        processor.requestCommand (command);
        auto state = processor.audioCore().snapshot()[0];
        require (stop ? ! state.recording && ! state.empty : state.muted,
                 "plug-in transport: " + command.toStdString());
        if (! stop)
            processor.audioCore().toggleMuteSelected();
    }
}

int main (int argc, char** argv)
{
    const juce::ScopedJuceInitialiser_GUI juce;
    try
    {
        checkEditor();
        checkUndoRedo();
        checkHostStateRoundTrip();
        checkParsedEffects();
        checkDaemonJobs();
        if (argc >= 3)
            checkTransport (juce::File (argv[2]));
        if (argc >= 2)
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
