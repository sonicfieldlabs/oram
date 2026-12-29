#pragma once

// JUCE first (see OramAudioCore.h).
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "OramAudioCore.h"
#include "OramDaemonClient.h"

class OramAudioProcessor final : public juce::AudioProcessor
{
public:
    explicit OramAudioProcessor (OramDaemonClient::Transport transport = {});
    ~OramAudioProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& parameters() noexcept { return parameterState; }
    OramAudioCore& audioCore() noexcept { return core; }

    void selectLayer (int oneBasedLayer);
    void startRecordingSelected (bool overdub, double duration = 0.0);
    void stopRecording();
    void clearSelectedLayer();
    void undo();
    void redo();
    bool canUndo() const;
    bool canRedo() const;
    void resetAll();
    void toggleReversePlaybackSelected();
    bool setLoopRegion (double start, double end, bool enabled);
    void setSelectedLoopFades (float fadeInPct, float fadeOutPct);
    bool generating() const { return backgroundPool.getNumJobs() > 0; }
    void requestGenerate (
        const juce::String& prompt,
        const juce::String& provider,
        const juce::String& model,
        double durationSeconds);
    void requestCommand (const juce::String& text);

    juce::String status() const;
    void setStatus (const juce::String& message);

private:
    class GenerateJob;
    class CommandJob;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    static juce::String generationModelForProvider (const juce::String& provider);
    bool applyAction (const juce::var& action);
    void confirmClear (int slot, bool confirm);
    void invalidateJobs();
    bool importAudioFile (const juce::String& path, int& assignedLayer, uint64_t epoch);
    void pushUndo (OramAudioCore::HistoryEntry entry);
    void pushControlsUndo();
    template <typename Edit>
    bool applyAudioEdit (const juce::String& label, Edit&& edit);

    OramAudioCore core;
    OramDaemonClient daemonClient;
    juce::AudioFormatManager formatManager;

    juce::AudioProcessorValueTreeState parameterState;
    std::atomic<float>* inputMonitorParam = nullptr;
    std::atomic<float>* loopLevelParam = nullptr;
    mutable juce::CriticalSection statusLock;
    juce::String statusText = "daemon not connected";
    // Undo/redo hold per-layer HistoryEntry steps; applying one swaps it with
    // the live state, so moving it to the other stack is the whole operation.
    mutable juce::CriticalSection historyLock;
    std::vector<OramAudioCore::HistoryEntry> undoStack;
    std::vector<OramAudioCore::HistoryEntry> redoStack;

    juce::CriticalSection publicationLock;
    std::mutex transportLock;
    std::atomic<uint64_t> generationEpoch { 0 }, commandEpoch { 0 };
    std::atomic<double> barSeconds { 0 };
    int pendingClear = 0;
    uint64_t pendingRevision = 0;
    double clearDeadline = 0;
    // Destroy pools before any state that a job might still access.
    juce::ThreadPool backgroundPool { 1 }, commandPool { 1 };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (OramAudioProcessor)
};
