#pragma once

#include <juce_core/juce_core.h>

class OramDaemonClient
{
public:
    using Transport = std::function<juce::var (const juce::String&, const juce::var&)>;
    explicit OramDaemonClient (Transport transport = {}) : send (std::move (transport)) {}

    struct GenerateResult
    {
        bool ok = false;
        juce::String status;
        juce::String soundId;
        juce::String path;
        juce::String message;
    };

    bool loadMetadata();
    bool isConfigured() const noexcept { return port > 0; }

    GenerateResult pluginGenerate (
        const juce::String& prompt,
        double durationSeconds,
        const juce::String& provider,
        const juce::String& model,
        const std::function<bool()>& detached);
    juce::var parseCommand (const juce::String& text);

private:
    juce::URL endpoint (const juce::String& path) const;
    Transport send;
    juce::var request (const juce::String& path, const juce::var& body = {}, int* outStatusCode = nullptr) const;
    juce::String authHeaders() const;

    juce::String host = "127.0.0.1";
    int port = 0;
    juce::String authToken;
};
