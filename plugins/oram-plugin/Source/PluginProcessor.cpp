#include "PluginProcessor.h"

#include "PluginEditor.h"

#include <cmath>
#include <utility>
#include <vector>

namespace
{
constexpr uint32_t processorStateMagic = 0x4f525053; // ORPS
constexpr uint32_t processorStateVersion = 1;
constexpr size_t historyLimit = 48;
constexpr size_t historyByteLimit = 256u * 1024u * 1024u;
void limitHistory (std::vector<OramAudioCore::HistoryEntry>& stack)
{
    size_t bytes = 0;
    size_t keep = 0;
    for (auto it = stack.rbegin(); it != stack.rend(); ++it)
    {
        bytes += it->bytes();
        if (keep >= historyLimit || (keep > 0 && bytes > historyByteLimit))
            break;
        ++keep;
    }
    stack.erase(stack.begin(), stack.end() - (std::ptrdiff_t) keep);
}
}

class OramAudioProcessor::GenerateJob final : public juce::ThreadPoolJob
{
public:
    GenerateJob (
        OramAudioProcessor& owner,
        juce::String promptText,
        juce::String providerName,
        juce::String modelName,
        double duration)
        : juce::ThreadPoolJob ("ORAM generate"),
          processor (owner),
          prompt (std::move (promptText)),
          provider (std::move (providerName)),
          model (std::move (modelName)),
          durationSeconds (duration), epoch (owner.generationEpoch.load())
    {
    }

    JobStatus runJob() override
    {
        const auto detached = [this] { return shouldExit() || processor.generationEpoch.load() != epoch; };
        auto client = processor.daemonClient;
        const auto result = client.pluginGenerate (prompt, durationSeconds, provider, model, detached);
        if (detached()) return jobHasFinished;
        int assignedLayer = 0;
        const auto placed = result.ok && processor.importAudioFile (result.path, assignedLayer, epoch);
        const juce::ScopedLock lock (processor.publicationLock);
        if (! detached())
        {
            if (! result.ok)
                processor.setStatus (result.message.isNotEmpty() ? result.message : "generation failed");
            else if (placed)
                processor.setStatus ("generated " + result.soundId + " -> plug-in L" + juce::String (assignedLayer));
            else
                processor.setStatus ("saved in ORAM library, no plug-in placement");
        }
        return jobHasFinished;
    }

private:
    OramAudioProcessor& processor;
    juce::String prompt;
    juce::String provider;
    juce::String model;
    double durationSeconds = 8.0;
    const uint64_t epoch;
};

class OramAudioProcessor::CommandJob final : public juce::ThreadPoolJob
{
public:
    CommandJob (OramAudioProcessor& owner, juce::String commandText)
        : juce::ThreadPoolJob ("ORAM command"), processor (owner), command (std::move (commandText)), epoch (owner.commandEpoch.load())
    {
    }

    JobStatus runJob() override
    {
        auto client = processor.daemonClient;
        auto response = client.parseCommand (command);
        const juce::ScopedLock lock (processor.publicationLock);
        const auto name = response["action"].getProperty ("action", {}).toString();
        // Only starting a take competes with Stop. Parsing, resampling and
        // DSP edits must never hold the transport lock.
        std::unique_lock<std::mutex> transport (processor.transportLock, std::defer_lock);
        if (name == "record" || name == "overdub") transport.lock();
        if (shouldExit() || processor.commandEpoch.load() != epoch)
            return jobHasFinished;

        auto action = response.getProperty ("action", juce::var());
        if (! action.isObject())
        {
            processor.setStatus ("command parse failed");
            return jobHasFinished;
        }

        processor.applyAction (action);

        return jobHasFinished;
    }

private:
    OramAudioProcessor& processor;
    juce::String command;
    const uint64_t epoch;
};

OramAudioProcessor::OramAudioProcessor (OramDaemonClient::Transport transport)
    : AudioProcessor (BusesProperties()
        .withInput ("Input", juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      daemonClient (std::move (transport)),
      parameterState (*this, nullptr, "ORAM", createParameterLayout())
{
    formatManager.registerBasicFormats();
    if (daemonClient.loadMetadata())
        setStatus ("daemon connected");
}

OramAudioProcessor::~OramAudioProcessor()
{
    invalidateJobs();
    commandPool.removeAllJobs (true, -1);
    backgroundPool.removeAllJobs (true, -1);
}

juce::AudioProcessorValueTreeState::ParameterLayout OramAudioProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "input_monitor", 1 },
        "Input Monitor",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.01f),
        1.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "loop_level", 1 },
        "Loop Level",
        juce::NormalisableRange<float> (0.0f, 2.0f, 0.01f),
        1.0f));
    return { params.begin(), params.end() };
}

juce::String OramAudioProcessor::generationModelForProvider (const juce::String& provider)
{
    if (provider == "elevenlabs")
        return "elevenlabs-sfx";
    if (provider == "stability")
        return "stability-stable-audio-3";
    if (provider == "local")
        return "stable-audio-3-local";
    return "auto";
}

void OramAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    barSeconds.store (0);
    core.prepare (sampleRate, samplesPerBlock, getTotalNumOutputChannels());
    // cache the atomic pointers so processBlock avoids a String-keyed APVTS
    // lookup on every block
    inputMonitorParam = parameterState.getRawParameterValue ("input_monitor");
    loopLevelParam = parameterState.getRawParameterValue ("loop_level");
}

void OramAudioProcessor::releaseResources() { barSeconds.store (0); }

bool OramAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto mainOut = layouts.getMainOutputChannelSet();
    const auto mainIn = layouts.getMainInputChannelSet();
    if (mainIn.isDisabled() || mainIn != mainOut)
        return false;

    return mainOut == juce::AudioChannelSet::mono()
        || mainOut == juce::AudioChannelSet::stereo();
}

void OramAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    double bar = 0;
    if (auto* host = getPlayHead())
        if (auto position = host->getPosition())
            if (auto bpm = position->getBpm(); bpm && *bpm > 0)
            {
                const auto signature = position->getTimeSignature().orFallback (juce::AudioPlayHead::TimeSignature { 4, 4 });
                if (signature.denominator > 0)
                    bar = 240.0 * signature.numerator / (signature.denominator * *bpm);
            }
    barSeconds.store (bar, std::memory_order_relaxed);
    const auto totalInputChannels = getTotalNumInputChannels();
    const auto totalOutputChannels = getTotalNumOutputChannels();
    for (auto channel = totalInputChannels; channel < totalOutputChannels; ++channel)
        buffer.clear (channel, 0, buffer.getNumSamples());

    const auto inputMonitor = inputMonitorParam != nullptr ? inputMonitorParam->load() : 1.0f;
    const auto loopLevel = loopLevelParam != nullptr ? loopLevelParam->load() : 1.0f;
    core.process (buffer, inputMonitor, loopLevel);
}

juce::AudioProcessorEditor* OramAudioProcessor::createEditor()
{
    return new OramAudioProcessorEditor (*this);
}

void OramAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    juce::MemoryOutputStream stream (destData, false);
    stream.writeInt ((int) processorStateMagic);
    stream.writeInt ((int) processorStateVersion);
    auto xmlText = juce::String();
    if (auto xml = parameterState.copyState().createXml())
        xmlText = xml->toString();
    stream.writeString (xmlText);
    core.writeStateToStream (stream);
}

void OramAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    const juce::ScopedLock publish (publicationLock);
    juce::MemoryInputStream stream (data, (size_t) sizeInBytes, false);
    if ((uint32_t) stream.readInt() != processorStateMagic)
    {
        if (auto xml = getXmlFromBinary (data, sizeInBytes))
            if (xml->hasTagName (parameterState.state.getType()))
            {
                invalidateJobs();
                parameterState.replaceState (juce::ValueTree::fromXml (*xml));
            }
        return;
    }

    // accept this version or older so a project saved by a newer build isn't
    // silently dropped; the core reader already range-checks its own version
    if ((uint32_t) stream.readInt() > processorStateVersion)
        return;

    const auto xml = juce::parseXML (stream.readString());
    if (xml == nullptr || !xml->hasTagName(parameterState.state.getType()))
        return;
    const auto parameters = juce::ValueTree::fromXml (*xml);
    if (!parameters.isValid() || !core.readStateFromStream(stream))
        return;
    invalidateJobs();
    parameterState.replaceState (parameters);

    {
        const juce::ScopedLock lock (historyLock);
        undoStack.clear();
        redoStack.clear();
    }
}

void OramAudioProcessor::selectLayer (int oneBasedLayer)
{
    core.selectLayer (oneBasedLayer);
}

void OramAudioProcessor::startRecordingSelected (bool shouldOverdub, double duration)
{
    OramAudioCore::HistoryEntry entry;
    if (! core.startRecordingSelected (shouldOverdub, duration, &entry))
    {
        setStatus ("already recording");
        return;
    }
    pushUndo (std::move (entry));
    setStatus (shouldOverdub ? "overdubbing layer " + juce::String (core.selectedLayer())
                             : "recording layer " + juce::String (core.selectedLayer()));
}

void OramAudioProcessor::stopRecording()
{
    const std::lock_guard<std::mutex> transport (transportLock);
    ++commandEpoch;
    core.stopRecording();
    setStatus ("recording stopped");
}

void OramAudioProcessor::clearSelectedLayer()
{
    OramAudioCore::HistoryEntry entry;
    if (! core.clearSelectedLayer (&entry))
    {
        setStatus ("layer " + juce::String (core.selectedLayer()) + " is already empty");
        return;
    }
    pushUndo (std::move (entry));
    setStatus ("cleared layer " + juce::String (core.selectedLayer()));
}

void OramAudioProcessor::undo()
{
    const juce::ScopedLock lock (historyLock);
    if (undoStack.empty())
    {
        setStatus ("nothing to undo");
        return;
    }
    auto entry = std::move (undoStack.back());
    undoStack.pop_back();
    // applying swaps the entry with the live state: it now holds the redo step
    if (! core.applyHistory (entry))
    {
        setStatus ("undo failed");
        return;
    }
    redoStack.push_back (std::move (entry));
    limitHistory (redoStack);
    setStatus ("undo");
}

void OramAudioProcessor::redo()
{
    const juce::ScopedLock lock (historyLock);
    if (redoStack.empty())
    {
        setStatus ("nothing to redo");
        return;
    }
    auto entry = std::move (redoStack.back());
    redoStack.pop_back();
    if (! core.applyHistory (entry))
    {
        setStatus ("redo failed");
        return;
    }
    undoStack.push_back (std::move (entry));
    limitHistory (undoStack);
    setStatus ("redo");
}

bool OramAudioProcessor::canUndo() const
{
    const juce::ScopedLock lock (historyLock);
    return ! undoStack.empty();
}

bool OramAudioProcessor::canRedo() const
{
    const juce::ScopedLock lock (historyLock);
    return ! redoStack.empty();
}

void OramAudioProcessor::invalidateJobs()
{
    const juce::ScopedLock publish (publicationLock);
    ++generationEpoch;
    ++commandEpoch;
    pendingClear = 0;
}

void OramAudioProcessor::resetAll()
{
    const juce::ScopedLock publish (publicationLock);
    invalidateJobs();
    OramAudioCore::HistoryEntry entry;
    if (core.resetAll (&entry))
        pushUndo (std::move (entry));
    setStatus ("reset plugin audio");
}

void OramAudioProcessor::toggleReversePlaybackSelected()
{
    pushControlsUndo();
    const auto enabled = ! core.selectedPlaybackReverse();
    core.setSelectedPlaybackReverse (enabled);
    setStatus (enabled ? "reverse playback on" : "reverse playback off");
}

bool OramAudioProcessor::setLoopRegion (double start, double end, bool enabled)
{
    auto controls = core.captureControls();
    if (! core.setSelectedLoopRegion (start, end, enabled))
    {
        setStatus ("Choose a loop end after the start");
        return false;
    }
    pushUndo (std::move (controls));
    setStatus (enabled ? "set loop region" : "cleared loop region");
    return true;
}

void OramAudioProcessor::setSelectedLoopFades (float fadeInPct, float fadeOutPct)
{
    pushControlsUndo();
    core.setSelectedLoopFades (fadeInPct, fadeOutPct);
    setStatus ("set loop fades");
}

void OramAudioProcessor::requestGenerate (
    const juce::String& prompt,
    const juce::String& provider,
    const juce::String& model,
    double durationSeconds)
{
    auto trimmed = prompt.trim();
    if (trimmed.isEmpty())
        return;

    const juce::ScopedLock publish (publicationLock);
    if (backgroundPool.getNumJobs() > 0)
    {
        setStatus ("busy: a render is already pending");
        return;
    }
    setStatus ("generating for plug-in · type cancel placement to keep in library only");
    const auto providerName = provider.isNotEmpty() ? provider : "local";
    const auto modelName = model.isNotEmpty() ? model : generationModelForProvider (providerName);
    backgroundPool.addJob (
        new GenerateJob (*this, trimmed, providerName, modelName, juce::jlimit (0.5, 120.0, durationSeconds)),
        true);
}

void OramAudioProcessor::requestCommand (const juce::String& text)
{
    auto trimmed = text.trim();
    if (trimmed.isEmpty())
        return;

    auto words = juce::StringArray::fromTokens (trimmed.toLowerCase().trimCharactersAtEnd (".!?"), " \t\n\r", "");
    words.removeEmptyStrings();
    if (words.isEmpty()) return;
    const auto local = words.joinIntoString (" ");
    if (local == "stop" || local == "stop recording" || local == "stop overdub"
        || local == "stop it" || local == "stop that" || local == "stop the take")
    {
        stopRecording();
        return;
    }
    const juce::ScopedLock publish (publicationLock);
    if (local == "undo") return undo();
    if (local == "redo") return redo();
    if (local == "reset") return resetAll();
    const auto silence = (local == "stop all" || local.startsWith ("stop all ")) ? juce::String ("stop all") : words[0];
    const auto suffix = local.substring (silence.length()).trim();
    if ((silence == "kill" || silence == "silence" || silence == "stop all")
        && (suffix.isEmpty() || suffix == "audio" || suffix == "sound" || suffix == "sounds" || suffix == "all"))
    {
        invalidateJobs();
        core.silenceAll();
        return setStatus ("silenced plug-in audio");
    }
    if (local == "cancel placement")
    {
        ++generationEpoch;
        return setStatus ("placement cancelled, daemon can still save to library");
    }
    const bool confirm = local.startsWith ("confirm clear");
    const auto clear = confirm ? local.substring (8) : local;
    if (clear == "clear" || clear.startsWith ("clear layer "))
    {
        const auto number = clear.fromFirstOccurrenceOf ("layer ", false, false).trim();
        const int slot = clear == "clear" ? core.selectedLayer()
            : (number.containsOnly ("0123456789") ? number.getIntValue() : 0);
        return confirmClear (slot, confirm);
    }
    if (commandPool.getNumJobs() > 0)
        return setStatus ("busy: another command is pending");
    setStatus ("parsing plug-in command...");
    commandPool.addJob (new CommandJob (*this, trimmed), true);
}

juce::String OramAudioProcessor::status() const
{
    const juce::ScopedLock lock (statusLock);
    return statusText;
}

void OramAudioProcessor::setStatus (const juce::String& message)
{
    const juce::ScopedLock lock (statusLock);
    statusText = message;
}

bool OramAudioProcessor::applyAction (const juce::var& action)
{
    const auto actionName = action.getProperty ("action", juce::var()).toString();
    const auto reject = [this] (juce::String reason) { setStatus (reason); return false; };
    if (actionName == "undo") { undo(); return true; }
    if (actionName == "redo") { redo(); return true; }
    static const juce::StringArray supported { "record", "overdub", "stop_recording", "select_layer", "clear_layer",
        "mute_layer", "solo_layer", "set_volume", "set_pan", "kill_audio", "generate_layer", "set_loop_region", "apply_effect" };
    if (! supported.contains (actionName)) return reject ("unsupported command for plug-in");
    if (actionName == "apply_effect")
    {
        const auto effect = action.getProperty ("effect", {}).toString();
        static const juce::StringArray effects { "reverse", "speed", "lowpass", "highpass", "bandpass", "reverb", "spatial_far",
                                                "fade_in", "fade_out", "trim_start", "trim_end" };
        if (effect == "pitch") return reject ("duration-preserving pitch is unavailable in the native engine");
        if (! effects.contains (effect)) return reject ("unsupported plug-in effect: " + effect);
    }

    const auto raw = action.getProperty ("target", "selected").toString();
    const int target = raw == "selected" ? core.selectedLayer()
        : (raw.containsOnly ("0123456789") ? raw.getIntValue() : 0);
    if (actionName != "generate_layer" && (target < 1 || target > OramAudioCore::maxLayers))
        return reject ("choose a single plug-in layer 1–4");
    if (actionName == "clear_layer")
    {
        confirmClear (target, (bool) action.getProperty ("confirmed", false));
        return true;
    }
    if (actionName == "record" || actionName == "overdub")
    {
        const int bars = (int) action.getProperty ("bars", 0);
        const double seconds = bars > 0 ? bars * barSeconds.load() : (double) action.getProperty ("duration", 0.0);
        if (bars > 0 && seconds <= 0.0) return reject ("host tempo unavailable, specify seconds");
        if (! std::isfinite (seconds) || seconds < 0.0 || seconds > OramAudioCore::maxRecordSeconds)
            return reject ("duration outside plug-in recording range");
        for (const auto& layer : core.snapshot())
            if (layer.recording) return reject ("already recording");
        core.selectLayer (target);
        startRecordingSelected (actionName == "overdub" || (bool) action.getProperty ("overdub", false), seconds);
        return true;
    }
    if (actionName != "generate_layer" && raw != "selected") core.selectLayer (target);

    if (actionName == "select_layer")
    {
        setStatus ("selected layer " + juce::String (core.selectedLayer()));
        return true;
    }

    if (actionName == "stop_recording")
    {
        stopRecording();
        return true;
    }

    if (actionName == "mute_layer")
    {
        pushControlsUndo();
        const auto desired = action.getProperty("state", {});
        if (desired.isVoid() || (bool) desired != core.snapshot()[(size_t) core.selectedLayer() - 1].muted)
            core.toggleMuteSelected();
        setStatus ("toggled mute on layer " + juce::String (core.selectedLayer()));
        return true;
    }

    if (actionName == "solo_layer")
    {
        pushControlsUndo();
        core.toggleSoloSelected();
        setStatus ("toggled solo on layer " + juce::String (core.selectedLayer()));
        return true;
    }

    if (actionName == "set_volume")
    {
        pushControlsUndo();
        const auto volume = action.getProperty("volume", {});
        const auto delta = (float)(double)action.getProperty("delta", 0.0);
        const float current = core.snapshot()[(size_t) core.selectedLayer() - 1].volume;
        core.setSelectedVolume(volume.isVoid() ? current + delta : (float)(double)volume);
        setStatus ("set volume on layer " + juce::String (core.selectedLayer()));
        return true;
    }

    if (actionName == "set_pan")
    {
        pushControlsUndo();
        core.setSelectedPan ((float) (double) action.getProperty ("pan", juce::var (0.0)));
        setStatus ("set pan on layer " + juce::String (core.selectedLayer()));
        return true;
    }

    if (actionName == "kill_audio")
    {
        invalidateJobs();
        core.silenceAll();
        setStatus("silenced audio");
        return true;
    }

    if (actionName == "generate_layer")
    {
        const auto provider = action.getProperty ("provider", juce::var()).toString();
        const auto engine = action.getProperty ("engine", juce::var()).toString();
        const auto duration = (double) action.getProperty ("duration", juce::var (8.0));
        requestGenerate (action.getProperty ("prompt", juce::var()).toString(), provider, engine, duration);
        return true;
    }

    if (actionName == "set_loop_region")
    {
        const auto enabled = (bool) action.getProperty ("enabled", juce::var (true));
        const auto duration = core.snapshot()[(size_t) core.selectedLayer() - 1].durationSeconds;
        const auto pct = [&] (const char* secondsKey, const char* percentKey, double fallback)
        {
            const auto seconds = action.getProperty (secondsKey, {});
            const auto percent = action.getProperty (percentKey, {});
            if (! seconds.isVoid() && duration > 0.0)
                return (double) seconds * 100.0 / duration;
            return percent.isVoid() ? fallback : (double) percent;
        };
        return setLoopRegion (pct ("start_seconds", "start_pct", 0.0),
                              pct ("end_seconds", "end_pct", 100.0), enabled);
    }

    if (actionName == "apply_effect")
    {
        const auto effect = action.getProperty ("effect", juce::var()).toString();
        const auto parameters = action.getProperty ("parameters", juce::var());
        // /actions/parse serializes unspecified fields as JSON null. JUCE's
        // getProperty fallback only handles absent keys, and casts null to 0.
        const auto number = [&] (const char* key, double fallback)
        {
            const auto value = parameters.getProperty (key, {});
            return value.isVoid() ? fallback : (double) value;
        };

        if (effect == "reverse")
            return applyAudioEdit ("reverse", [this] (auto* entry) { return core.reverseSelected (entry); });
        if (effect == "speed")
        {
            const auto speed = (float) number ("speed", 1.0);
            return applyAudioEdit (effect, [this, speed] (auto* entry) { return core.changeSelectedSpeed (speed, entry); });
        }
        if (effect == "lowpass" || effect == "highpass" || effect == "bandpass")
        {
            using Filter = OramAudioCore::Filter;
            const auto type = effect == "lowpass" ? Filter::lowpass : effect == "highpass" ? Filter::highpass : Filter::bandpass;
            const auto cutoff = (float) number ("cutoff_hz", type == Filter::lowpass ? 2000.0 : type == Filter::highpass ? 4000.0 : 800.0);
            const auto q = (float) number ("q", 0.0);
            return applyAudioEdit (effect, [this, type, cutoff, q] (auto* entry) { return core.filterSelected (type, cutoff, q, entry); });
        }
        if (effect == "reverb" || effect == "spatial_far")
        {
            using Decay = OramAudioCore::Decay;
            const auto distant = effect == "spatial_far";
            const auto wet = (float) number ("wet", distant ? 0.6 : 0.4);
            const auto width = (float) number ("width", (bool) parameters["narrow"] ? 0.3 : 1.0);
            const auto room = parameters["decay"].toString();
            const auto decay = distant || room == "long" ? Decay::longRoom : room == "short" ? Decay::shortRoom : Decay::medium;
            return applyAudioEdit (effect, [this, wet, decay, width, distant] (auto* entry)
            {
                return core.reverbSelected (wet, entry, decay, width, distant);
            });
        }
        if (effect == "fade_in" || effect == "fade_out")
        {
            const auto seconds = number ("fade_seconds", 1.0);
            const auto fadeIn = effect == "fade_in";
            return applyAudioEdit (effect, [this, fadeIn, seconds] (auto* entry) { return core.fadeSelected (fadeIn, seconds, entry); });
        }
        if (effect == "trim_start" || effect == "trim_end")
        {
            auto duration = parameters.getProperty ("trim_seconds", {});
            if (duration.isVoid())
                duration = parameters.getProperty ("seconds", {});
            const auto seconds = duration.isVoid() ? std::nullopt : std::optional<double> ((double) duration);
            const auto trimStart = effect == "trim_start";
            return applyAudioEdit (effect, [this, trimStart, seconds] (auto* entry) { return core.trimSelected (trimStart, seconds, entry); });
        }

        return false;
    }

    return false;
}

void OramAudioProcessor::confirmClear (int slot, bool confirm)
{
    if (slot < 1 || slot > OramAudioCore::maxLayers)
        return setStatus ("choose a single plug-in layer 1–4");
    const auto layer = core.snapshot()[(size_t) slot - 1];
    const auto now = juce::Time::getMillisecondCounterHiRes();
    const auto valid = pendingClear == slot && layer.revision == pendingRevision && now <= clearDeadline;
    pendingClear = 0;
    if (layer.empty || layer.recording) return setStatus ("cannot clear an empty or recording layer");
    if (valid)
    {
        core.selectLayer (slot);
        return clearSelectedLayer();
    }
    if (confirm) return setStatus ("clear confirmation expired or layer changed");
    pendingClear = slot;
    pendingRevision = layer.revision;
    clearDeadline = now + 5000.0;
    setStatus ("repeat or type confirm clear layer " + juce::String (slot) + " within 5 s");
}

bool OramAudioProcessor::importAudioFile (const juce::String& path, int& assignedLayer, uint64_t epoch)
{
    auto file = juce::File (path);
    if (! file.existsAsFile())
        return false;

    std::unique_ptr<juce::AudioFormatReader> reader (formatManager.createReaderFor (file));
    if (reader == nullptr)
        return false;

    if (! std::isfinite (reader->sampleRate) || reader->sampleRate <= 0 || reader->sampleRate > 768000.0
        || reader->lengthInSamples <= 0 || (double) reader->lengthInSamples > reader->sampleRate * OramAudioCore::maxRecordSeconds
        || reader->numChannels == 0 || reader->numChannels > 32)
        return false;
    juce::AudioBuffer<float> imported ((int) std::min (reader->numChannels, 2u), (int) reader->lengthInSamples);
    if (! reader->read (&imported, 0, (int) reader->lengthInSamples, 0, true, true))
        return false;
    OramAudioCore::HistoryEntry entry;
    const juce::ScopedLock publish (publicationLock);
    if (generationEpoch.load() != epoch) return false;
    assignedLayer = core.loadAudioToFirstEmpty (imported, reader->sampleRate, &entry);
    if (assignedLayer > 0)
        pushUndo (std::move (entry));
    return assignedLayer > 0;
}

template <typename Edit>
bool OramAudioProcessor::applyAudioEdit (const juce::String& label, Edit&& edit)
{
    // the core hands back the touched layer's previous buffer, so the undo
    // step costs nothing extra and nothing is kept when the edit was a no-op
    OramAudioCore::HistoryEntry entry;
    const auto layer = juce::String (core.selectedLayer());
    if (! edit (&entry))
    {
        setStatus (label + ": layer " + layer + " is empty, recording or changed meanwhile");
        return true;
    }
    pushUndo (std::move (entry));
    setStatus (label + " layer " + layer);
    return true;
}

void OramAudioProcessor::pushUndo (OramAudioCore::HistoryEntry entry)
{
    if (entry.isEmpty())
        return;
    const juce::ScopedLock lock (historyLock);
    undoStack.push_back (std::move (entry));
    limitHistory (undoStack);
    redoStack.clear();
}

void OramAudioProcessor::pushControlsUndo()
{
    pushUndo (core.captureControls());
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new OramAudioProcessor();
}
