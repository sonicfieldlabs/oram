cmake_minimum_required(VERSION 3.22)

project(ORAM_PLUGIN VERSION 0.4.3)

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/CMakeLists.txt")
    add_subdirectory(JUCE)
    get_directory_property(ORAM_JUCE_VERSION DIRECTORY JUCE DEFINITION PROJECT_VERSION)
    if (NOT ORAM_JUCE_VERSION VERSION_EQUAL "8.0.17")
        message(FATAL_ERROR "ORAM requires JUCE 8.0.17")
    endif()
else()
    find_package(JUCE 8.0.17 EXACT CONFIG REQUIRED)
endif()

juce_add_plugin(ORAMPlugin
    COMPANY_NAME "Sonic Field Labs"
    BUNDLE_ID "com.sonicfieldlabs.oram.plugin"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    NEEDS_CURL TRUE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE Sflb
    PLUGIN_CODE Oram
    FORMATS AU VST3 Standalone
    PRODUCT_NAME "ORAM"
    VST3_CATEGORIES Fx Tools
    AU_MAIN_TYPE kAudioUnitType_Effect)

target_sources(ORAMPlugin
    PRIVATE
        Source/OramAudioCore.cpp
        Source/OramDaemonClient.cpp
        Source/PluginEditor.cpp
        Source/PluginProcessor.cpp)

target_compile_features(ORAMPlugin PRIVATE cxx_std_17)

target_compile_definitions(ORAMPlugin
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=1
        JUCE_VST3_CAN_REPLACE_VST2=0)

target_link_libraries(ORAMPlugin
    PRIVATE
        juce::juce_audio_utils
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)

option(ORAM_BUILD_TESTS "Build the native audio regression tests" OFF)
if (ORAM_BUILD_TESTS)
    enable_testing()
    add_executable(ORAMCoreTests Tests/CoreTests.cpp Source/OramAudioCore.cpp)
    target_compile_features(ORAMCoreTests PRIVATE cxx_std_17)
    target_compile_definitions(ORAMCoreTests PRIVATE JUCE_STANDALONE_APPLICATION=1 JUCE_USE_CURL=0)
    target_link_libraries(ORAMCoreTests PRIVATE juce::juce_audio_basics)
    add_test(NAME native_audio_core COMMAND ORAMCoreTests)
    if (APPLE)
        add_executable(ORAMAUSmoke Tests/AudioUnitSmoke.cpp)
        target_compile_features(ORAMAUSmoke PRIVATE cxx_std_17)
        target_link_libraries(ORAMAUSmoke PRIVATE "-framework AudioToolbox" "-framework CoreFoundation")
        add_dependencies(ORAMAUSmoke ORAMPlugin_AU)
        add_test(NAME staged_audio_unit COMMAND ORAMAUSmoke "$<TARGET_BUNDLE_DIR:ORAMPlugin_AU>")
    endif()
endif()
