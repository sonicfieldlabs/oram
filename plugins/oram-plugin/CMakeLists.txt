cmake_minimum_required(VERSION 3.22)

# the release version lives in the repository's pyproject.toml only
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/../../pyproject.toml" ORAM_VERSION_LINE
     REGEX "^version = \"[0-9]+\\.[0-9]+\\.[0-9]+\"" LIMIT_COUNT 1)
string(REGEX REPLACE "^version = \"([0-9.]+)\".*" "\\1" ORAM_VERSION "${ORAM_VERSION_LINE}")
if (NOT ORAM_VERSION)
    message(FATAL_ERROR "could not read the ORAM version from pyproject.toml")
endif()

project(ORAM_PLUGIN VERSION ${ORAM_VERSION})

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
    # The allocator hooks perturb timing. Leave them enabled for regression
    # tests and disable them only for the separate release stress run.
    option(ORAM_LOCK_AUDIT "Audit control publication for heap activity and hold times" ON)
    target_compile_definitions(ORAMCoreTests PRIVATE JUCE_STANDALONE_APPLICATION=1 JUCE_USE_CURL=0
        ORAM_LOCK_AUDIT=$<BOOL:${ORAM_LOCK_AUDIT}>)
    target_link_libraries(ORAMCoreTests PRIVATE juce::juce_audio_basics)
    add_test(NAME native_audio_core COMMAND ORAMCoreTests)
    foreach(stop IN ITEMS manual timed)
        add_test(NAME native_audio_core_${stop}_origin COMMAND ORAMCoreTests --${stop}-origin)
    endforeach()

    # Drives the real OramAudioProcessor (undo/redo, host state) from the
    # plugin's shared-code library, without loading a plugin format.
    add_executable(ORAMProcessorTests Tests/ProcessorTests.cpp)
    target_compile_features(ORAMProcessorTests PRIVATE cxx_std_17)
    target_include_directories(ORAMProcessorTests PRIVATE $<TARGET_PROPERTY:ORAMPlugin,INCLUDE_DIRECTORIES>)
    target_compile_definitions(ORAMProcessorTests PRIVATE $<TARGET_PROPERTY:ORAMPlugin,COMPILE_DEFINITIONS>)
    target_link_libraries(ORAMProcessorTests PRIVATE ORAMPlugin)
    set(host_take "${CMAKE_CURRENT_BINARY_DIR}/host-take.bin")
    add_test(NAME plugin_processor COMMAND ORAMProcessorTests "${host_take}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/fixtures/transport.json")
    set_tests_properties(plugin_processor PROPERTIES FIXTURES_SETUP host_take)
    if (APPLE)
        add_executable(ORAMAUSmoke Tests/AudioUnitSmoke.cpp)
        target_compile_features(ORAMAUSmoke PRIVATE cxx_std_17)
        target_link_libraries(ORAMAUSmoke PRIVATE "-framework AudioToolbox" "-framework CoreFoundation")
        add_dependencies(ORAMAUSmoke ORAMPlugin_AU)
        add_test(NAME staged_audio_unit COMMAND ORAMAUSmoke "$<TARGET_BUNDLE_DIR:ORAMPlugin_AU>" "${host_take}")

        add_executable(ORAMVST3Smoke Tests/VST3Smoke.cpp)
        target_compile_features(ORAMVST3Smoke PRIVATE cxx_std_17)
        target_compile_definitions(ORAMVST3Smoke PRIVATE JUCE_STANDALONE_APPLICATION=1 JUCE_USE_CURL=0 JUCE_PLUGINHOST_VST3=1)
        target_link_libraries(ORAMVST3Smoke PRIVATE juce::juce_audio_processors_headless)
        add_dependencies(ORAMVST3Smoke ORAMPlugin_VST3)
        add_test(NAME staged_vst3 COMMAND ORAMVST3Smoke "$<TARGET_BUNDLE_DIR:ORAMPlugin_VST3>" "${host_take}")
        set_tests_properties(staged_audio_unit staged_vst3 PROPERTIES FIXTURES_REQUIRED host_take)
    endif()
endif()
