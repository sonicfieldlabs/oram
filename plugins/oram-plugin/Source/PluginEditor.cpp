#include "PluginEditor.h"

namespace
{
constexpr auto margin = 18;
constexpr auto rowHeight = 30;

juce::Colour backgroundColour() { return juce::Colour::fromRGB (20, 20, 20); }
juce::Colour panelColour() { return juce::Colour::fromRGB (32, 32, 32); }
juce::Colour textColour() { return juce::Colour::fromRGB (232, 232, 232); }
juce::Colour mutedTextColour() { return juce::Colour::fromRGB (150, 150, 150); }
juce::Colour accentColour() { return juce::Colour::fromRGB (182, 182, 182); }

bool isEditingSlider (const juce::Slider& slider)
{
    if (slider.isMouseButtonDown())
        return true;
    for (auto* child : slider.getChildren())
        if (auto* label = dynamic_cast<juce::Label*> (child))
            if (label->isBeingEdited())
                return true;
    if (auto* focused = juce::Component::getCurrentlyFocusedComponent())
        if (slider.isParentOf (focused) && dynamic_cast<juce::TextEditor*> (focused) != nullptr)
            return true;
    return false;
}
}

OramAudioProcessorEditor::OramAudioProcessorEditor (OramAudioProcessor& p)
    : AudioProcessorEditor (&p), audioProcessor (p)
{
    setResizable (true, true);
    setResizeLimits (700, 520, 1400, 1040);
    setSize (760, 560);

    titleLabel.setText ("ORAM", juce::dontSendNotification);
    titleLabel.setJustificationType (juce::Justification::centredLeft);
    titleLabel.setColour (juce::Label::textColourId, textColour());
    titleLabel.setFont (juce::FontOptions (26.0f, juce::Font::bold));
    addAndMakeVisible (titleLabel);

    taglineLabel.setText ("Plug-in layers · ORAM library", juce::dontSendNotification);
    taglineLabel.setJustificationType (juce::Justification::centredLeft);
    taglineLabel.setColour (juce::Label::textColourId, mutedTextColour());
    taglineLabel.setFont (juce::FontOptions (12.0f));
    addAndMakeVisible (taglineLabel);

    statusLabel.setText (audioProcessor.status(), juce::dontSendNotification);
    statusLabel.setJustificationType (juce::Justification::centredRight);
    statusLabel.setColour (juce::Label::textColourId, mutedTextColour());
    addAndMakeVisible (statusLabel);

    for (int i = 1; i <= OramAudioCore::maxLayers; ++i)
        layerSelector.addItem ("Layer " + juce::String (i), i);
    layerSelector.setSelectedId (1);
    layerSelector.onChange = [this]
    {
        audioProcessor.selectLayer (layerSelector.getSelectedId());
        refreshLayerLabels();
    };
    addAndMakeVisible (layerSelector);

    undoButton.onClick = [this] { audioProcessor.undo(); };
    redoButton.onClick = [this] { audioProcessor.redo(); };
    recordButton.onClick = [this] { audioProcessor.startRecordingSelected (false); };
    overdubButton.onClick = [this] { audioProcessor.startRecordingSelected (true); };
    stopButton.onClick = [this] { audioProcessor.stopRecording(); };
    clearButton.onClick = [this] { audioProcessor.clearSelectedLayer(); };
    resetButton.onClick = [this]
    {
        const auto now = juce::Time::getMillisecondCounterHiRes();
        if (resetArmedUntilMs > now)
        {
            resetArmedUntilMs = 0.0;
            resetButton.setButtonText ("Reset");
            audioProcessor.resetAll();
        }
        else
        {
            resetArmedUntilMs = now + 5000.0;
            resetButton.setButtonText ("Confirm?");
            audioProcessor.setStatus ("click Reset again within 5 s to clear all layers");
        }
    };
    resetButton.setTooltip ("Click twice within 5 s to clear all plug-in layers");
    reversePlaybackButton.setColour (juce::TextButton::buttonOnColourId, accentColour().darker (0.45f));
    reversePlaybackButton.onClick = [this] { audioProcessor.toggleReversePlaybackSelected(); };
    fadeInLabel.setText ("In", juce::dontSendNotification);
    fadeOutLabel.setText ("Out", juce::dontSendNotification);
    addAndMakeVisible (fadeInLabel);
    addAndMakeVisible (fadeOutLabel);
    for (auto* slider : { &fadeInSlider, &fadeOutSlider })
    {
        configureSlider (*slider);
        slider->setRange (0.0, 100.0, 0.1);
        slider->setTextValueSuffix ("%");
        slider->setTitle (slider == &fadeInSlider ? "Loop fade in" : "Loop fade out");
        const auto commit = [this]
        {
            if (layerSelector.getSelectedId() == audioProcessor.audioCore().selectedLayer())
                audioProcessor.setSelectedLoopFades ((float) fadeInSlider.getValue(), (float) fadeOutSlider.getValue());
        };
        slider->onDragEnd = commit;
        slider->onValueChange = [slider, commit] { if (! slider->isMouseButtonDown()) commit(); };
        addAndMakeVisible (*slider);
    }
    layerSelector.setTitle ("Selected plug-in layer");
    promptEditor.setTitle ("Local sound prompt");
    commandEditor.setTitle ("Plug-in command");
    durationSlider.setTitle ("Generated duration in seconds");
    inputMonitorSlider.setTitle ("Input monitor");
    loopLevelSlider.setTitle ("Layer output level");
    startLabel.setText ("Start", juce::dontSendNotification);
    endLabel.setText ("End", juce::dontSendNotification);
    addAndMakeVisible (startLabel);
    addAndMakeVisible (endLabel);
    for (auto* slider : { &loopStart, &loopEnd })
    {
        configureSlider (*slider);
        slider->setRange (0.0, 100.0, 0.01);
        slider->setTextValueSuffix ("%");
        slider->setTitle (slider == &loopStart ? "Loop start" : "Loop end");
        const auto commit = [this, slider]
        {
            const auto slot = layerSelector.getSelectedId();
            if (slot < 1 || slot != audioProcessor.audioCore().selectedLayer())
                return;
            const auto layer = audioProcessor.audioCore().snapshot()[(size_t) slot - 1];
            if (layer.revision != displayedRevision || layer.empty || layer.recording)
                return;
            const auto start = slider == &loopStart ? loopStart.getValue() : layer.loopEnabled ? layer.loopStartPct : 0;
            const auto end = slider == &loopEnd ? loopEnd.getValue() : layer.loopEnabled ? layer.loopEndPct : 100;
            audioProcessor.setLoopRegion (start, end, true);
        };
        slider->onDragEnd = commit;
        slider->onValueChange = [slider, commit] { if (! slider->isMouseButtonDown()) commit(); };
        addAndMakeVisible (*slider);
    }
    fullLoop.onClick = [this] { audioProcessor.setLoopRegion (0, 100, false); };
    fullLoop.setTitle ("Restore full take");
    addAndMakeVisible (fullLoop);
    cancelPlacement.onClick = [this] { audioProcessor.requestCommand ("cancel placement"); };
    cancelPlacement.setTooltip ("The daemon may still finish and save the render to the ORAM library.");
    generateButton.setTooltip ("Generate locally. Save in ORAM and import to a free plug-in layer.");
    generateButton.onClick = [this]
    {
        audioProcessor.requestGenerate (
            promptEditor.getText(),
            {},
            {},
            durationSlider.getValue());
    };
    commandButton.onClick = [this] { audioProcessor.requestCommand (commandEditor.getText()); };

    for (auto* button : {
             &undoButton,
             &redoButton,
             &recordButton,
             &overdubButton,
             &stopButton,
             &clearButton,
             &resetButton,
             &reversePlaybackButton,
             &cancelPlacement,
             &generateButton,
             &commandButton })
        addAndMakeVisible (*button);

    promptEditor.setMultiLine (false);
    promptEditor.setReturnKeyStartsNewLine (false);
    promptEditor.setTextToShowWhenEmpty ("describe a sound to generate", mutedTextColour());
    promptEditor.setColour (juce::TextEditor::backgroundColourId, panelColour());
    promptEditor.setColour (juce::TextEditor::textColourId, textColour());
    promptEditor.setColour (juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    promptEditor.onReturnKey = [this] { generateButton.triggerClick(); };
    addAndMakeVisible (promptEditor);

    durationSlider.setSliderStyle (juce::Slider::LinearHorizontal);
    durationSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 64, 22);
    durationSlider.setRange (0.5, 60.0, 0.5);
    durationSlider.setValue (8.0, juce::dontSendNotification);
    durationSlider.setColour (juce::Slider::trackColourId, accentColour());
    durationSlider.setColour (juce::Slider::backgroundColourId, panelColour());
    durationLabel.setText ("Duration", juce::dontSendNotification);
    durationLabel.setColour (juce::Label::textColourId, mutedTextColour());
    addAndMakeVisible (durationLabel);
    addAndMakeVisible (durationSlider);

    commandEditor.setMultiLine (false);
    commandEditor.setReturnKeyStartsNewLine (false);
    commandEditor.setTextToShowWhenEmpty ("type an ORAM command", mutedTextColour());
    commandEditor.setColour (juce::TextEditor::backgroundColourId, panelColour());
    commandEditor.setColour (juce::TextEditor::textColourId, textColour());
    commandEditor.setColour (juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    commandEditor.onReturnKey = [this] { commandButton.triggerClick(); };
    addAndMakeVisible (commandEditor);

    configureSlider (inputMonitorSlider);
    configureSlider (loopLevelSlider);
    inputMonitorLabel.setText ("Input", juce::dontSendNotification);
    loopLevelLabel.setText ("Loops", juce::dontSendNotification);
    for (auto* label : { &inputMonitorLabel, &loopLevelLabel })
    {
        label->setColour (juce::Label::textColourId, mutedTextColour());
        addAndMakeVisible (*label);
    }
    addAndMakeVisible (inputMonitorSlider);
    addAndMakeVisible (loopLevelSlider);
    inputMonitorAttachment = std::make_unique<SliderAttachment> (audioProcessor.parameters(), "input_monitor", inputMonitorSlider);
    loopLevelAttachment = std::make_unique<SliderAttachment> (audioProcessor.parameters(), "loop_level", loopLevelSlider);

    for (auto& label : layerLabels)
    {
        label.setColour (juce::Label::backgroundColourId, panelColour());
        label.setColour (juce::Label::textColourId, textColour());
        label.setJustificationType (juce::Justification::centredLeft);
        addAndMakeVisible (label);
    }

    refreshLayerLabels();
    startTimerHz (12);
}

OramAudioProcessorEditor::~OramAudioProcessorEditor()
{
    stopTimer();
}

void OramAudioProcessorEditor::paint (juce::Graphics& g)
{
    g.fillAll (backgroundColour());
    g.setColour (juce::Colour::fromRGB (58, 58, 58));
    g.drawRect (getLocalBounds(), 1);
}

void OramAudioProcessorEditor::resized()
{
    auto bounds = getLocalBounds().reduced (margin);
    auto header = bounds.removeFromTop (44);
    auto titleArea = header.removeFromLeft (220);
    titleLabel.setBounds (titleArea.removeFromTop (27));
    taglineLabel.setBounds (titleArea);
    statusLabel.setBounds (header);

    bounds.removeFromTop (10);
    auto controls = bounds.removeFromTop (rowHeight);
    layerSelector.setBounds (controls.removeFromLeft (120));
    controls.removeFromLeft (8);
    undoButton.setBounds (controls.removeFromLeft (68));
    controls.removeFromLeft (6);
    redoButton.setBounds (controls.removeFromLeft (68));
    controls.removeFromLeft (6);
    recordButton.setBounds (controls.removeFromLeft (82));
    controls.removeFromLeft (6);
    overdubButton.setBounds (controls.removeFromLeft (82));
    controls.removeFromLeft (6);
    stopButton.setBounds (controls.removeFromLeft (72));
    controls.removeFromLeft (6);
    clearButton.setBounds (controls.removeFromLeft (72));
    controls.removeFromLeft (6);
    resetButton.setBounds (controls.removeFromLeft (72));

    bounds.removeFromTop (8);
    auto playbackControls = bounds.removeFromTop (rowHeight);
    reversePlaybackButton.setBounds (playbackControls.removeFromLeft (132));
    playbackControls.removeFromLeft (6);
    auto fadeIn = playbackControls.removeFromLeft (playbackControls.getWidth() / 2);
    fadeInLabel.setBounds (fadeIn.removeFromLeft (32));
    fadeInSlider.setBounds (fadeIn.reduced (4, 0));
    fadeOutLabel.setBounds (playbackControls.removeFromLeft (36));
    fadeOutSlider.setBounds (playbackControls);

    bounds.removeFromTop (8);
    auto markers = bounds.removeFromTop (rowHeight);
    fullLoop.setBounds (markers.removeFromRight (64));
    auto start = markers.removeFromLeft (markers.getWidth() / 2);
    startLabel.setBounds (start.removeFromLeft (48));
    loopStart.setBounds (start.reduced (4, 0));
    endLabel.setBounds (markers.removeFromLeft (40));
    loopEnd.setBounds (markers.reduced (4, 0));
    bounds.removeFromTop (8);
    auto sliderRow = bounds.removeFromTop (56);
    auto inputArea = sliderRow.removeFromLeft ((sliderRow.getWidth() - 16) / 2);
    sliderRow.removeFromLeft (16);
    inputMonitorLabel.setBounds (inputArea.removeFromTop (18));
    inputMonitorSlider.setBounds (inputArea);
    loopLevelLabel.setBounds (sliderRow.removeFromTop (18));
    loopLevelSlider.setBounds (sliderRow);

    bounds.removeFromTop (8);
    const auto footerHeight = 3 * rowHeight + 26;
    const auto labelHeight = (bounds.getHeight() - footerHeight) / OramAudioCore::maxLayers - 8;
    for (auto& label : layerLabels)
    {
        label.setBounds (bounds.removeFromTop (labelHeight));
        bounds.removeFromTop (8);
    }

    bounds.removeFromTop (6);
    auto promptRow = bounds.removeFromTop (rowHeight);
    generateButton.setBounds (promptRow.removeFromRight (110));
    promptRow.removeFromRight (8);
    promptEditor.setBounds (promptRow);

    bounds.removeFromTop (10);
    auto generationOptions = bounds.removeFromTop (rowHeight);
    durationLabel.setBounds (generationOptions.removeFromLeft (70));
    cancelPlacement.setBounds (generationOptions.removeFromRight (148));
    durationSlider.setBounds (generationOptions);

    bounds.removeFromTop (10);
    auto commandRow = bounds.removeFromTop (rowHeight);
    commandButton.setBounds (commandRow.removeFromRight (110));
    commandRow.removeFromRight (8);
    commandEditor.setBounds (commandRow);
}

void OramAudioProcessorEditor::timerCallback()
{
    statusLabel.setText (audioProcessor.status(), juce::dontSendNotification);
    refreshLayerLabels();
}

void OramAudioProcessorEditor::configureSlider (juce::Slider& slider)
{
    slider.setSliderStyle (juce::Slider::LinearHorizontal);
    slider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 70, 22);
    slider.setColour (juce::Slider::trackColourId, accentColour());
    slider.setColour (juce::Slider::backgroundColourId, panelColour());
    slider.setColour (juce::Slider::textBoxTextColourId, textColour());
    slider.setColour (juce::Slider::textBoxBackgroundColourId, panelColour());
}

void OramAudioProcessorEditor::refreshLayerLabels()
{
    const auto snapshot = audioProcessor.audioCore().snapshot();
    const auto selected = audioProcessor.audioCore().selectedLayer();
    const auto& current = snapshot[(size_t) selected - 1];
    const auto busy = audioProcessor.generating();
    if (resetArmedUntilMs > 0.0 && juce::Time::getMillisecondCounterHiRes() > resetArmedUntilMs)
    {
        resetArmedUntilMs = 0.0;
        resetButton.setButtonText ("Reset");
    }
    undoButton.setEnabled (audioProcessor.canUndo());
    redoButton.setEnabled (audioProcessor.canRedo());
    generateButton.setEnabled (! busy && promptEditor.getText().trim().isNotEmpty());
    cancelPlacement.setEnabled (busy);
    generateButton.setTooltip (busy ? "A render is pending" : "Enter a prompt for local generation into a free plug-in layer");
    int recording = 0;
    for (const auto& layer : snapshot)
        if (layer.recording)
            recording = layer.slot;
    recordButton.setEnabled (recording == 0);
    overdubButton.setEnabled (recording == 0 && ! current.empty);
    stopButton.setEnabled (recording != 0);
    clearButton.setEnabled (recording == 0 && ! current.empty);
    reversePlaybackButton.setEnabled (! current.empty && ! current.recording);
    reversePlaybackButton.setToggleState (current.playbackReverse, juce::dontSendNotification);
    recordButton.setTooltip (recording ? "Stop the current take first" : "Record the selected plug-in layer");
    overdubButton.setTooltip (recording ? "Stop the current take first" :
                               current.empty ? "Choose a recorded layer first" : "Overdub the selected plug-in layer");
    stopButton.setTooltip (recording ? "Finish recording layer " + juce::String (recording) : "No active recording");
    fullLoop.setEnabled (current.loopEnabled && ! current.recording);
    const bool anyEditing = isEditingSlider (fadeInSlider) || isEditingSlider (fadeOutSlider)
        || isEditingSlider (loopStart) || isEditingSlider (loopEnd);
    const bool revisionOrSelectionChanged = (displayedRevision != current.revision) || (displayedSelectedLayer != selected);
    if (! anyEditing)
    {
        displayedRevision = current.revision;
        displayedSelectedLayer = selected;
        if (layerSelector.getSelectedId() != selected)
            layerSelector.setSelectedId (selected, juce::dontSendNotification);
        const auto syncSlider = [revisionOrSelectionChanged] (juce::Slider& slider, double target)
        {
            if (revisionOrSelectionChanged || std::abs (slider.getValue() - target) > 1e-4)
                slider.setValue (target, juce::dontSendNotification);
        };
        syncSlider (loopStart, current.loopEnabled ? current.loopStartPct : 0.0);
        syncSlider (loopEnd, current.loopEnabled ? current.loopEndPct : 100.0);
        syncSlider (fadeInSlider, current.loopFadeInPct);
        syncSlider (fadeOutSlider, current.loopFadeOutPct);
    }
    for (auto* control : { &fadeInSlider, &fadeOutSlider, &loopStart, &loopEnd })
    {
        control->setEnabled (! current.empty && ! current.recording);
        control->setTooltip (current.empty || current.recording ? "Choose a finished take to edit the loop"
                                                               : "Percentage of the full take");
    }
    for (size_t i = 0; i < snapshot.size(); ++i)
    {
        const auto& layer = snapshot[i];
        auto text = (layer.slot == selected ? "Selected L" : "Layer ") + juce::String (layer.slot) + "  ";
        if (layer.muted)
            text << "muted  ";
        if (layer.solo)
            text << "solo  ";
        if (layer.recording)
            text << "recording";
        else if (layer.empty)
            text << "empty";
        else
            text << juce::String (layer.durationSeconds, 2) << "s";
        if (layer.loopEnabled)
            text << "  loop " << juce::String (layer.loopStartPct, 0) << "-" << juce::String (layer.loopEndPct, 0) << "%";
        if (layer.loopFadeInPct > 0.0 || layer.loopFadeOutPct > 0.0)
            text << "  fade " << juce::String (layer.loopFadeInPct, 0) << "/" << juce::String (layer.loopFadeOutPct, 0) << "%";
        if (layer.playbackReverse)
            text << "  reverse";
        if (layer.slot == selected && ! layer.empty)
        {
            text << "  " << juce::String (layer.playheadPct, 1) << "%  "
                 << juce::Decibels::toString (juce::Decibels::gainToDecibels (layer.peak), 1);
        }
        if (layerLabels[i].getText() != text)
            layerLabels[i].setText (text, juce::dontSendNotification);
    }
}
