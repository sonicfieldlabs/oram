#include "OramDaemonClient.h"

namespace
{
juce::File metadataFile()
{
    return juce::File::getSpecialLocation (juce::File::userHomeDirectory)
        .getChildFile ("Library")
        .getChildFile ("Application Support")
        .getChildFile ("ORAM")
        .getChildFile ("oram-daemon.json");
}

juce::String stringFromObject (const juce::var& object, const juce::Identifier& key)
{
    if (auto* dynamicObject = object.getDynamicObject())
        if (dynamicObject->hasProperty (key))
            return dynamicObject->getProperty (key).toString();
    return {};
}

int intFromObject (const juce::var& object, const juce::Identifier& key)
{
    if (auto* dynamicObject = object.getDynamicObject())
        if (dynamicObject->hasProperty (key))
            return (int) dynamicObject->getProperty (key);
    return 0;
}

juce::var objectProperty (const juce::var& object, const juce::Identifier& key)
{
    if (auto* dynamicObject = object.getDynamicObject())
        if (dynamicObject->hasProperty (key))
            return dynamicObject->getProperty (key);
    return {};
}
}

bool OramDaemonClient::loadMetadata()
{
    if (send) return true;
    auto file = metadataFile();
    if (! file.existsAsFile())
        return false;

    auto parsed = juce::JSON::parse (file);
    if (! parsed.isObject())
        return false;

    host = stringFromObject (parsed, "host");
    port = intFromObject (parsed, "port");

    const auto auth = objectProperty (parsed, "auth");
    if (auth.isObject())
        authToken = stringFromObject (auth, "token");
    else
        authToken.clear();

    if (host.isEmpty())
        host = "127.0.0.1";

    return port > 0;
}

OramDaemonClient::GenerateResult OramDaemonClient::pluginGenerate (
    const juce::String& prompt,
    double durationSeconds,
    const juce::String& provider,
    const juce::String& model,
    const std::function<bool()>& detached)
{
    if (! loadMetadata())
        return { false, "offline", {}, {}, "ORAM daemon metadata not found" };

    auto* body = new juce::DynamicObject();
    body->setProperty ("prompt", prompt);
    body->setProperty ("duration", durationSeconds);
    body->setProperty ("model", model.isNotEmpty() ? model : "auto");
    body->setProperty ("provider", provider.isNotEmpty() ? provider : "auto");
    body->setProperty ("tags", juce::Array<juce::var>());

    juce::var payload (body);
    if (detached()) return {};
    auto response = request ("/plugin/generate?wait=false", payload);
    const auto job = stringFromObject (response, "job_id");
    if (job.isNotEmpty() && stringFromObject (response, "status") == "ok")
    {
        const auto deadline = juce::Time::getMillisecondCounterHiRes() + 1860000.0;
        constexpr int maxPollFailures = 5;
        int consecutiveFailures = 0;
        const auto sleepInterruptible = [&detached] (int totalMs)
        {
            int remaining = totalMs;
            while (remaining > 0 && ! detached())
            {
                const int step = juce::jmin (remaining, 50);
                juce::Thread::sleep (step);
                remaining -= step;
            }
        };

        while (! (bool) objectProperty (response, "terminal"))
        {
            if (detached()) return {}; // Daemon still saves to the library.
            if (juce::Time::getMillisecondCounterHiRes() > deadline)
                return { false, "timeout", {}, {}, "Timed out waiting. Check the ORAM library." };

            int statusCode = 0;
            auto poll = request ("/jobs/" + job, {}, &statusCode);
            if (statusCode == 401)
                loadMetadata();

            if (statusCode == 404)
                return { false, "offline", {}, {}, "Lost job connection. Check the ORAM library." };

            if (stringFromObject (poll, "job_id") != job)
            {
                ++consecutiveFailures;
                if (consecutiveFailures >= maxPollFailures)
                    return { false, "offline", {}, {}, "Lost job connection. Check the ORAM library." };
                const int baseMs = send ? 10 : 250;
                const int backoffMs = juce::jmin (send ? 80 : 2000, baseMs * (1 << (consecutiveFailures - 1)));
                sleepInterruptible (backoffMs);
                continue;
            }

            consecutiveFailures = 0;
            response = poll;
            if (! (bool) objectProperty (response, "terminal"))
                sleepInterruptible (send ? 10 : 250);
        }
    }
    GenerateResult result;
    result.status = stringFromObject (response, "status");
    result.message = stringFromObject (response, "message");
    result.ok = result.status == "ok";

    const auto sound = objectProperty (response, "sound");
    if (sound.isObject())
    {
        result.soundId = stringFromObject (sound, "id");
        result.path = stringFromObject (sound, "path");
    }

    if (! result.ok && result.message.isEmpty())
        result.message = stringFromObject (response, "error");

    if (result.path.isEmpty())
    {
        result.ok = false;
        if (result.message.isEmpty())
            result.message = "Unknown generation result. Check the ORAM library.";
    }
    return result;
}

juce::var OramDaemonClient::parseCommand (const juce::String& text)
{
    if (! loadMetadata())
        return {};

    auto* body = new juce::DynamicObject();
    body->setProperty ("text", text);
    return request ("/actions/parse", juce::var (body));
}

juce::URL OramDaemonClient::endpoint (const juce::String& path) const
{
    return juce::URL ("http://" + host + ":" + juce::String (port) + path);
}

juce::var OramDaemonClient::request (const juce::String& path, const juce::var& body, int* outStatusCode) const
{
    if (send)
    {
        auto result = send (path, body);
        if (outStatusCode != nullptr)
            *outStatusCode = intFromObject (result, "_http_status");
        return result;
    }
    auto statusCode = 0;
    auto url = endpoint (path);
    auto headers = authHeaders();
    if (! body.isVoid())
    {
        url = url.withPOSTData (juce::JSON::toString (body, true));
        headers << "Idempotency-Key: " << juce::Uuid().toString() << "\r\n";
    }
    auto stream = url.createInputStream (
        juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress)
            .withConnectionTimeoutMs (4000)
            .withExtraHeaders (headers)
            .withStatusCode (&statusCode));

    if (outStatusCode != nullptr)
        *outStatusCode = statusCode;

    if (stream == nullptr || statusCode < 200 || statusCode >= 500)
        return {};

    return juce::JSON::parse (stream->readEntireStreamAsString());
}

juce::String OramDaemonClient::authHeaders() const
{
    auto headers = juce::String ("Content-Type: application/json\r\n");
    if (authToken.isNotEmpty())
        headers << "Authorization: Bearer " << authToken << "\r\n";
    return headers;
}
