#include "FaustProcessor.h"

#ifdef BUILD_DAWDREAMER_FAUST

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>

#include "faust/midi/RtMidi.cpp"

// libfaust DSP factory creation and deletion are not thread-safe, and the
// compile bindings release the GIL, so all compilation across every
// FaustProcessor instance is serialized with this process-wide mutex.
static std::mutex faustCompileMutex;

#ifdef WIN32
__declspec(selectany) std::list<GUI*> GUI::fGuiList;
__declspec(selectany) ztimedmap GUI::gTimedZoneMap;
#else
std::list<GUI*> GUI::fGuiList;
ztimedmap GUI::gTimedZoneMap;
#endif

#ifndef SAFE_DELETE
#define SAFE_DELETE(x)                                                                             \
    do                                                                                             \
    {                                                                                              \
        if (x)                                                                                     \
        {                                                                                          \
            delete x;                                                                              \
            x = NULL;                                                                              \
        }                                                                                          \
    } while (0)
#define SAFE_DELETE_ARRAY(x)                                                                       \
    do                                                                                             \
    {                                                                                              \
        if (x)                                                                                     \
        {                                                                                          \
            delete[] x;                                                                            \
            x = NULL;                                                                              \
        }                                                                                          \
    } while (0)
#define SAFE_RELEASE(x)                                                                            \
    do                                                                                             \
    {                                                                                              \
        if (x)                                                                                     \
        {                                                                                          \
            x->release();                                                                          \
            x = NULL;                                                                              \
        }                                                                                          \
    } while (0)
#define SAFE_ADD_REF(x)                                                                            \
    do                                                                                             \
    {                                                                                              \
        if (x)                                                                                     \
        {                                                                                          \
            x->add_ref();                                                                          \
        }                                                                                          \
    } while (0)
#define SAFE_REF_ASSIGN(lhs, rhs)                                                                  \
    do                                                                                             \
    {                                                                                              \
        SAFE_RELEASE(lhs);                                                                         \
        (lhs) = (rhs);                                                                             \
        SAFE_ADD_REF(lhs);                                                                         \
    } while (0)
#endif

#define COMPILE_FAUST                                                                              \
    if (!m_compileState)                                                                           \
    {                                                                                              \
        this->compile();                                                                           \
    }

FaustProcessor::FaustProcessor(std::string newUniqueName, double sampleRate, int samplesPerBlock)
    : ProcessorBase{newUniqueName}
{
    mySampleRate = sampleRate;

    m_factory = NULL;
    m_poly_factory = NULL;
    m_dsp = NULL;
    m_dsp_poly = NULL;
    m_ui = NULL;
    m_soundUI = NULL;
    m_numInputChannels = 0;
    m_numOutputChannels = 0;
    // auto import
    m_autoImport = "// FaustProcessor (DawDreamer) auto "
                   "import:\nimport(\"stdfaust.lib\");\n";
}

FaustProcessor::~FaustProcessor()
{
    {
        // clear() deletes DSP factories, which must not race a compile on
        // another thread.
        std::lock_guard<std::mutex> lock(faustCompileMutex);
        clear();
    }

    myMidiBufferQN.clear();
    myMidiBufferSec.clear();
    myRecordedMidiSequence.clear();
}

bool FaustProcessor::setAutomation(std::string& parameterName, nb::ndarray<float> input,
                                   std::uint32_t ppqn)
{
    COMPILE_FAUST
    return ProcessorBase::setAutomation(parameterName, input, ppqn);
}

bool FaustProcessor::canApplyBusesLayout(const juce::AudioProcessor::BusesLayout& layout)
{
    return (layout.getMainInputChannels() == m_numInputChannels) &&
           (layout.getMainOutputChannels() == m_numOutputChannels);
}

void FaustProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    COMPILE_FAUST
}

void FaustProcessor::processBlock(juce::AudioSampleBuffer& buffer, juce::MidiBuffer& midiBuffer)
{
    // todo: Faust should be able to use the incoming midiBuffer too.
    auto posInfo = getPlayHead()->getPosition();

    const bool isPlaying = posInfo->getIsPlaying();
    if (!isPlaying)
    {
        ProcessorBase::processBlock(buffer, midiBuffer);
        return;
    }

    if (!m_compileState)
    {
        throw std::runtime_error("Faust Processor called processBlock but it wasn't compiled.");
    }

    if (m_compileState == kMono || m_compileState == kSignalMono)
    {
        if (m_dsp != NULL)
        {
            m_dsp->compute(buffer.getNumSamples(), (float**)buffer.getArrayOfReadPointers(),
                           (float**)buffer.getArrayOfWritePointers());
        }
        else
        {
            throw std::runtime_error("Faust Processor: m_dsp is null");
        }
    }
    else if (m_dsp_poly)
    {
        auto start = *posInfo->getTimeInSamples();

        auto pulseStart = std::floor(*posInfo->getPpqPosition() * PPQN);
        auto pulseStep = (*posInfo->getBpm() * PPQN) / (mySampleRate * 60.);

        // Render in BLOCKS, cut at the MIDI events (and at the control-rate stride), so keyOn/keyOff
        // still land on their exact sample -- but m_dsp_poly->compute() receives a REAL BLOCK.
        //
        // This used to call compute(1, ...) once per sample. Faust's poly engine frees a RELEASED
        // voice when its level falls below VOICE_STOP_LEVEL (-90 dB), and it computes that level as
        //     fLevel = sqrt(sumSquares / (count * numOutputs))
        // With count == 1 that is not an RMS -- it is the value of a SINGLE SAMPLE. And every
        // periodic waveform passes through zero. So a releasing voice was killed the first time its
        // waveform crossed near zero, at full volume, mid-tail.
        //
        // Measured (aifi, 2026-07-13), authored release 1.3 s, note-off at t = 1.000 s:
        //     sawtooth   died at 1.137 s   (still sounding at -9.6 dBFS)
        //     sine       died at 1.246 s
        //     square     rang to 2.298 s   <- a square NEVER approaches zero, so it survived
        //     square+DC  died at 1.001 s   <- it sits AT zero half of every cycle: killed instantly
        // The square wave surviving its full release is the proof: the bug is the zero crossing, and
        // the cause is the one-sample compute. Every Faust note ever rendered through this host had
        // its release amputated at a point determined by its waveform and phase.
        //
        // `dynamic_voices = false` cannot fix it: it skips the level check but never returns a voice
        // to the free pool, so the engine steals voices out of their tails and the render loses
        // determinism.
        //
        // Blocks also make this far cheaper: a per-sample compute pays the poly-engine's whole
        // per-call overhead 44,100 times a second.
        const int numSamples = buffer.getNumSamples();

        if (chunkInBuffer.getNumSamples() < numSamples)
            chunkInBuffer.setSize(std::max(1, m_numInputChannels), numSamples, false, true, true);
        if (chunkOutBuffer.getNumSamples() < numSamples)
            chunkOutBuffer.setSize(std::max(1, m_numOutputChannels), numSamples, false, true, true);

        auto chunkReadPtrs = (float**)chunkInBuffer.getArrayOfReadPointers();
        auto chunkWritePtrs = (float**)chunkOutBuffer.getArrayOfWritePointers();
        const int midiChannel = 0;
        int chan = 0;

        for (int i = 0; i < numSamples; /* i advances by the chunk length, below */)
        {
            {
                myIsMessageBetweenSec =
                    myMidiMessagePositionSec >= start && myMidiMessagePositionSec < start + 1;
                while (myIsMessageBetweenSec && myMidiEventsDoRemainSec)
                {
                    // steps for saving midi to file output
                    auto messageCopy = MidiMessage(myMidiMessageSec);
                    messageCopy.setTimeStamp((*posInfo->getTimeInSamples() + i) *
                                             (2400. / mySampleRate));
                    if (!(messageCopy.isEndOfTrackMetaEvent() || messageCopy.isTempoMetaEvent()))
                    {
                        myRecordedMidiSequence.addEvent(messageCopy);
                    }

                    // steps for playing MIDI
                    if (myMidiMessageSec.isNoteOn())
                    {
                        MapUI* exprVoice =
                            m_dsp_poly->keyOn(midiChannel, myMidiMessageSec.getNoteNumber(),
                                              myMidiMessageSec.getVelocity());
                        applyNoteExpression(exprVoice, myMidiMessageSec.getVelocity(),
                                            (long long)start);
                        applyNoteBend(exprVoice, myMidiMessageSec.getNoteNumber(),
                                      (long long)start);
                    }
                    else if (myMidiMessageSec.isNoteOff())
                    {
                        m_dsp_poly->keyOff(midiChannel, myMidiMessageSec.getNoteNumber(),
                                           myMidiMessageSec.getVelocity());
                    }

                    myMidiEventsDoRemainSec =
                        myMidiIteratorSec.getNextEvent(myMidiMessageSec, myMidiMessagePositionSec);
                    myIsMessageBetweenSec =
                        myMidiMessagePositionSec >= start && myMidiMessagePositionSec < start + 1;
                }
            }

            {
                myIsMessageBetweenQN = myMidiMessagePositionQN >= pulseStart &&
                                       myMidiMessagePositionQN < pulseStart + 1;
                while (myIsMessageBetweenQN && myMidiEventsDoRemainQN)
                {
                    // steps for saving midi to file output
                    auto messageCopy = MidiMessage(myMidiMessageQN);
                    messageCopy.setTimeStamp((*posInfo->getTimeInSamples() + i) *
                                             (2400. / mySampleRate));
                    if (!(messageCopy.isEndOfTrackMetaEvent() || messageCopy.isTempoMetaEvent()))
                    {
                        myRecordedMidiSequence.addEvent(messageCopy);
                    }

                    // steps for playing MIDI
                    if (myMidiMessageQN.isNoteOn())
                    {
                        MapUI* exprVoice =
                            m_dsp_poly->keyOn(midiChannel, myMidiMessageQN.getNoteNumber(),
                                              myMidiMessageQN.getVelocity());
                        applyNoteExpression(exprVoice, myMidiMessageQN.getVelocity(),
                                            (long long)start);
                        applyNoteBend(exprVoice, myMidiMessageQN.getNoteNumber(),
                                      (long long)start);
                    }
                    else if (myMidiMessageQN.isNoteOff())
                    {
                        m_dsp_poly->keyOff(midiChannel, myMidiMessageQN.getNoteNumber(),
                                           myMidiMessageQN.getVelocity());
                    }

                    myMidiEventsDoRemainQN =
                        myMidiIteratorQN.getNextEvent(myMidiMessageQN, myMidiMessagePositionQN);

                    myIsMessageBetweenQN = myMidiMessagePositionQN >= pulseStart &&
                                           myMidiMessagePositionQN < pulseStart + 1;
                }
            }

            // per-note expression envelope + pitch bend: modulate each active voice at control rate.
            // The chunk length below is clamped to the stride, so `i` always lands on a stride boundary
            // while expression is live -- the control rate is unchanged from the per-sample loop.
            const bool exprLive = (m_noteExprDynamic || m_bendEnabled);
            if (exprLive && (i % kNoteExprStride == 0))
            {
                updateNoteExpression((long long)start);
                updateNoteBend((long long)start);
            }

            // How many samples may we compute in ONE call? Up to the next thing that must happen on an
            // exact sample: the next MIDI event (either clock), or the next control-rate boundary,
            // and never past mydsp_poly's MIX_BUFFER_SIZE frames of mix buffer, whose bound
            // poly-dsp.h holds in an assert a release build drops.
            int n = std::min(numSamples - i, MIX_BUFFER_SIZE);

            if (myMidiEventsDoRemainSec)
            {
                const int d = (int)std::floor(myMidiMessagePositionSec - start);
                if (d > 0 && d < n) n = d;               // stop ON the event's sample
            }
            if (myMidiEventsDoRemainQN && pulseStep > 0.0)
            {
                const int d = (int)std::floor((myMidiMessagePositionQN - pulseStart) / pulseStep);
                if (d > 0 && d < n) n = d;
            }
            if (exprLive)
            {
                const int d = kNoteExprStride - (i % kNoteExprStride);
                if (d > 0 && d < n) n = d;
            }
            if (n < 1) n = 1;

            for (chan = 0; chan < m_numInputChannels; chan++)
            {
                chunkInBuffer.copyFrom(chan, 0, buffer, chan, i, n);
            }

            m_dsp_poly->compute(n, chunkReadPtrs, chunkWritePtrs);

            for (chan = 0; chan < m_numOutputChannels; chan++)
            {
                buffer.copyFrom(chan, i, chunkOutBuffer, chan, 0, n);
            }

            i += n;
            start += n;
            pulseStart += pulseStep * n;
        }
    }
    else
    {
        throw std::runtime_error("Faust Processor: dsp is null.");
    }

    ProcessorBase::processBlock(buffer, midiBuffer);
}

bool hasEnding(std::string const& fullString, std::string const& ending)
{
    if (fullString.length() >= ending.length())
    {
        return (0 ==
                fullString.compare(fullString.length() - ending.length(), ending.length(), ending));
    }
    else
    {
        return false;
    }
}

bool hasStart(std::string const& fullString, std::string const& start)
{
    return fullString.rfind(start, 0) == 0;
}

void FaustProcessor::automateParameters(AudioPlayHead::PositionInfo& posInfo, int numSamples)
{
    if (!m_ui)
    {
        return;
    }

    bool anyAutomation = false;
    int i = 0;
    for (auto* parameter : getParameters())
    {
        int faustIndex = m_map_juceIndex_to_faustIndex[i];
        auto theParameter = (AutomateParameterFloat*)parameter;

        bool hasAutomation = theParameter->isAutomated();
        anyAutomation |= hasAutomation;
        if (hasAutomation)
        {
            m_ui->setParamValue(faustIndex, theParameter->sample(posInfo));
        }
        i++;
    }

    // If polyphony is enabled and we're grouping voices,
    // several voices might share the same parameters in a group.
    // Therefore we have to call updateAllGuis to update all dependent parameters.
    if (anyAutomation && m_nvoices > 0 && m_groupVoices)
    {
        // When you want to access shared memory:
        guiUpdateMutex.Lock();
        // Have Faust update all GUIs.
        GUI::updateAllGuis();
        guiUpdateMutex.Unlock();
    }
}

void FaustProcessor::reset()
{
    if (m_dsp)
    {
        m_dsp->instanceClear();
    }

    if (m_dsp_poly)
    {
        m_dsp_poly->instanceClear();
        // aifi (2026-07-17): instanceClear zeroes DSP state, NOT control values — a voice
        // finishes a bend render holding its final bend on the voice param, and NoteBend::used
        // flags survive into the next render (a re-render without a fresh set_note_bends would
        // silently play every bend as 0; a bendless render on a warm engine could inherit stale
        // detune). Reset the flags, the active map, and every poly voice's bend param.
        m_activeBend.clear();
        for (auto& nbd : m_noteBends)
        {
            nbd.used = false;
        }
        if (m_bendEverSet)   // only an engine that ever bent can hold stale voice bend params (and only its DSP has the slider)
        {
            dsp_poly* bt = m_dsp_poly;
            if (auto* eff = dynamic_cast<dsp_poly_effect*>(bt))
            {
                bt = eff->getPolyDSP();
            }
            if (auto* poly = dynamic_cast<mydsp_poly*>(bt))
            {
                for (auto* voice : poly->fVoiceTable)
                {
                    voice->setParamValue(m_bendParam, FAUSTFLOAT(0.0));
                }
            }
        }
    }

    COMPILE_FAUST

    {
        // update all parameters once.

        juce::AudioPlayHead::PositionInfo posInfo;
        // It's important to initialize these.
        posInfo.setTimeInSamples(0);
        posInfo.setTimeInSeconds(0);
        posInfo.setPpqPosition(0);

        int i = 0;
        for (auto* parameter : getParameters())
        {
            int faustIndex = m_map_juceIndex_to_faustIndex[i];

            m_ui->setParamValue(faustIndex, ((AutomateParameterFloat*)parameter)->sample(posInfo));
            i++;
        }

        if (m_nvoices > 0 && m_groupVoices)
        {
            // When you want to access shared memory:
            guiUpdateMutex.Lock();
            // Have Faust update all GUIs.
            GUI::updateAllGuis();
            guiUpdateMutex.Unlock();
        }
    }

    myMidiIteratorQN = MidiBufferCursor(myMidiBufferQN);
    myMidiEventsDoRemainQN =
        myMidiIteratorQN.getNextEvent(myMidiMessageQN, myMidiMessagePositionQN);

    myMidiIteratorSec = MidiBufferCursor(myMidiBufferSec);
    myMidiEventsDoRemainSec =
        myMidiIteratorSec.getNextEvent(myMidiMessageSec, myMidiMessagePositionSec);

    myRecordedMidiSequence.clear();
    myRecordedMidiSequence.addEvent(juce::MidiMessage::midiStart());
    myRecordedMidiSequence.addEvent(juce::MidiMessage::timeSignatureMetaEvent(4, 4));
    myRecordedMidiSequence.addEvent(juce::MidiMessage::tempoMetaEvent(500 * 1000));
    myRecordedMidiSequence.addEvent(juce::MidiMessage::midiChannelMetaEvent(1));

    // per-note expression voices are per-render; drop any (stale, possibly
    // reallocated) voice pointers so each render starts from a clean map.
    m_activeExpr.clear();
    m_activeBend.clear();

    ProcessorBase::reset();
}

void FaustProcessor::clear()
{
    m_numInputChannels = 0;
    m_numOutputChannels = 0;

    // todo: do something with m_midi_handler
    if (m_dsp_poly)
    {
        m_midi_handler.removeMidiIn(m_dsp_poly);
        m_midi_handler.stopMidi();
    }

    SAFE_DELETE(m_soundUI);
    SAFE_DELETE(m_ui);

    if (m_dsp_poly)
    {
        delete m_dsp_poly;
        m_dsp_poly = NULL;
        // we don't need to delete m_dsp because m_dsp_poly would have done it
        // SAFE_DELETE(m_dsp);
    }
    else
    {
        delete m_dsp_poly;
        m_dsp_poly = NULL;
        SAFE_DELETE(m_dsp);
    }

    SAFE_DELETE(m_poly_factory);
    deleteDSPFactory(m_factory);
    m_factory = nullptr;

    m_compileState = kNotCompiled;
}

void FaustProcessor::setNumVoices(int numVoices)
{
    m_compileState = kNotCompiled;
    m_nvoices = std::max(0, numVoices);
}

int FaustProcessor::getNumVoices()
{
    return m_nvoices;
}

void FaustProcessor::setGroupVoices(bool groupVoices)
{
    m_compileState = kNotCompiled;
    m_groupVoices = groupVoices;
};

int FaustProcessor::getGroupVoices()
{
    return m_groupVoices;
};

void FaustProcessor::setDynamicVoices(bool dynamicVoices)
{
    m_compileState = kNotCompiled;
    m_dynamicVoices = dynamicVoices;
};

int FaustProcessor::getDynamicVoices()
{
    return m_dynamicVoices;
};

void FaustProcessor::setExposePolyParams(bool exposePolyParams)
{
    m_compileState = kNotCompiled;
    m_exposePolyParams = exposePolyParams;
};

bool FaustProcessor::getExposePolyParams()
{
    return m_exposePolyParams;
};

bool FaustProcessor::setDSPString(const std::string& code)
{
    m_compileState = kNotCompiled;

    if (code.empty())
    {
        throw std::runtime_error("DSP string is empty.");
    }

    // save
    m_code = code;

    return true;
}

std::string FaustProcessor::getTarget()
{
#if __APPLE__
    // on macOS, specifying the target like this helps us handle LLVM on both
    // x86_64 and arm64. Crucially, LLVM must have been compiled separately for
    // each architecture. A different libfaust must have also been compiled for
    // the corresponding LLVM architecture and the `LLVM_BUILD_UNIVERSAL`
    // preprocessor must have been set while building libfaust. Then the two
    // libfaust.2.dylib can get combined with `lipo x86_64.libfaust.2.dylib
    // arm64.libfaust.2.dylib -create -output libfaust.2.dylib`
    auto target = getDSPMachineTarget();
#else
    auto target = std::string("");
#endif
    return target;
}

bool FaustProcessor::compile()
{
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    m_compileState = kNotCompiled;

    // clean up
    clear();

    // arguments

    auto pathToFaustLibraries = getPathToFaustLibraries();

    if (pathToFaustLibraries.empty())
    {
        throw std::runtime_error("FaustProcessor::compile(): Error for path for faust libraries: " +
                                 pathToFaustLibraries);
    }

    FaustArgvBuilder args;
    args.add("-I");
    args.add(pathToFaustLibraries);
    args.add("-I");
    args.add(pathToFaustLibraries + "/dx7");

    for (const auto& p : m_faustLibrariesPaths)
    {
        args.add("-I");
        args.add(p);
    }

    args.add(m_compileFlags);

    auto theCode = m_autoImport + "\n" + m_code;

    std::string m_errorString;

    auto target = getTarget();

    // create new factory
    bool is_polyphonic = m_nvoices > 0;
    if (is_polyphonic)
    {
        m_poly_factory = createPolyDSPFactoryFromString(
            "dawdreamer", theCode, args.argc(), args.argv(), target, m_errorString, m_llvmOptLevel);
    }
    else
    {
        m_factory = createDSPFactoryFromString("dawdreamer", theCode, args.argc(), args.argv(),
                                               target, m_errorString, m_llvmOptLevel);
    }

    // check for error
    if (!m_errorString.empty())
    {
        // output error
        clear();
        throw std::runtime_error("FaustProcessor::compile(): " + m_errorString +
                                 ". Check the faustlibraries path: " + pathToFaustLibraries);
    }

    // check if factory was created
    if (is_polyphonic && !m_poly_factory)
    {
        clear();
        throw std::runtime_error("FaustProcessor::compile(): Failed to create poly DSP factory (no "
                                 "error message). Check the faustlibraries path: " +
                                 pathToFaustLibraries);
    }
    if (!is_polyphonic && !m_factory)
    {
        clear();
        throw std::runtime_error("FaustProcessor::compile(): Failed to create DSP factory (no "
                                 "error message). Check the faustlibraries path: " +
                                 pathToFaustLibraries);
    }

    return initFromFactory();
}

bool FaustProcessor::compileFromBitcode(const std::string& bitcode)
{
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    m_compileState = kNotCompiled;
    clear();

    std::string error_msg;
    m_factory = readDSPFactoryFromBitcode(bitcode, getTarget(), error_msg, m_llvmOptLevel);

    if (!m_factory)
    {
        throw std::runtime_error("FaustProcessor::compileFromBitcode(): Failed to restore factory "
                                 "from bitcode: " +
                                 error_msg);
    }

    return initFromFactory();
}

void FaustProcessor::refuseDoubleFlag(const std::vector<std::string>& flags, const char* where)
{
    // Faust's LLVM backend compiles -double code for double sample buffers, and every compute
    // here, poly voice and mono DSP alike, hands it float buffers. libfaust refuses -quad and
    // -fx for LLVM itself.
    for (const auto& flag : flags)
    {
        if (flag == "-double" || flag == "--double-precision-floats")
        {
            throw std::runtime_error(
                std::string("FaustProcessor ") + where + ": '" + flag +
                "' compiles the DSP for double sample buffers, and FaustProcessor computes every "
                "DSP on float buffers, so it would render wrong audio. Drop the flag.");
        }
    }
}

// A poly factory's machine code: the process object file, the effect object file when the
// voice declares an effect, and a one-line marker naming which, so a restore can tell an
// entry with no effect from one that lost its effect file.
static const char* kMachineProcess = "_machine_process.o";
static const char* kMachineEffect = "_machine_effect.o";
static const char* kMachinePolyMarker = "_machine_poly.txt";

static void writeMachineFile(dsp_factory* factory, const std::string& file,
                             const std::string& target)
{
    std::error_code ec;
    if (!writeDSPFactoryToMachineFile(static_cast<llvm_dsp_factory*>(factory), file, target) ||
        !std::filesystem::is_regular_file(file, ec) || std::filesystem::file_size(file, ec) == 0)
    {
        throw std::runtime_error("FaustProcessor::writeMachineCode: could not write " + file);
    }
}

void FaustProcessor::writeMachineCode(const std::string& path)
{
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    // Precondition: compiled. getTarget() MUST match at write- and read-time
    // (native object code is not portable across CPUs - key any cache on it).
    if (m_nvoices > 0)
    {
        if (!m_poly_factory)
        {
            throw std::runtime_error(
                "FaustProcessor::writeMachineCode: no poly factory - compile first.");
        }
        const auto target = getTarget();
        const bool hasEffect = m_poly_factory->fEffectFactory != nullptr;
        if (hasEffect)
        {
            writeMachineFile(m_poly_factory->fEffectFactory, path + kMachineEffect, target);
        }
        writeMachineFile(m_poly_factory->fProcessFactory, path + kMachineProcess, target);
        const std::string marker = path + kMachinePolyMarker;
        std::ofstream out(marker, std::ios::trunc);
        out << (hasEffect ? "effect" : "no effect") << "\n";
        out.close();
        if (!out)
        {
            throw std::runtime_error("FaustProcessor::writeMachineCode: could not write " + marker);
        }
    }
    else
    {
        if (!m_factory)
        {
            throw std::runtime_error(
                "FaustProcessor::writeMachineCode: no factory - compile first.");
        }
        if (!writeDSPFactoryToMachineFile(m_factory, path, getTarget()))
        {
            throw std::runtime_error(
                "FaustProcessor::writeMachineCode: writeDSPFactoryToMachineFile "
                "failed: " + path);
        }
    }
}

bool FaustProcessor::compileFromMachineCode(const std::string& path)
{
    // Mirror compileFromBitcode, POLY-AWARE (the bitcode path is mono-only and
    // NULL-derefs if forced poly - this path branches on m_nvoices explicitly).
    // num_voices must be set BEFORE calling so the poly/mono path matches the
    // saved factory.
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    m_compileState = kNotCompiled;
    clear();

    std::string error_msg;
    auto target = getTarget();

    if (m_nvoices > 0)
    {
        // The marker writeMachineCode wrote says whether the entry holds an effect, so a
        // missing effect file refuses where readPolyDSPFactoryFromMachineFile would build a
        // factory without the effect.
        const std::string marker = path + kMachinePolyMarker;
        std::ifstream in(marker);
        std::string line;
        if (!in || !std::getline(in, line) || (line != "effect" && line != "no effect"))
        {
            throw std::runtime_error(
                "FaustProcessor::compileFromMachineCode (poly): " + marker +
                " is missing or unreadable, so the entry cannot say whether the voice has an "
                "effect. Write it again with write_machine_code.");
        }
        const bool hasEffect = line == "effect";
        const std::string effectFile = path + kMachineEffect;
        std::error_code ec;
        const bool effectOnDisk = std::filesystem::exists(effectFile, ec);
        if (hasEffect != effectOnDisk)
        {
            throw std::runtime_error(std::string("FaustProcessor::compileFromMachineCode (poly): ") +
                                     marker + " names " + (hasEffect ? "an effect" : "no effect") +
                                     " and " + effectFile + (effectOnDisk ? " exists." : " is missing."));
        }
        llvm_dsp_factory* process =
            readDSPFactoryFromMachineFile(path + kMachineProcess, target, error_msg);
        if (!process)
        {
            throw std::runtime_error(
                "FaustProcessor::compileFromMachineCode (poly) failed: " + error_msg);
        }
        llvm_dsp_factory* effect = nullptr;
        if (hasEffect)
        {
            effect = readDSPFactoryFromMachineFile(effectFile, target, error_msg);
            if (!effect)
            {
                deleteDSPFactory(process);
                throw std::runtime_error(
                    "FaustProcessor::compileFromMachineCode (poly) effect failed: " + error_msg);
            }
        }
        m_poly_factory = new llvm_dsp_poly_factory(process, effect);
    }
    else
    {
        m_factory = readDSPFactoryFromMachineFile(path, target, error_msg);
        if (!m_factory)
        {
            throw std::runtime_error(
                "FaustProcessor::compileFromMachineCode (mono) failed: " + error_msg);
        }
    }

    return initFromFactory();
}

bool FaustProcessor::initFromFactory()
{
    // Create DSP instance from the factory (either mono or poly).
    // Called by compile() after creating the factory from source code,
    // and by setPickleState() after restoring the factory from bitcode.
    bool is_polyphonic = m_nvoices > 0;

    try
    {
        if (is_polyphonic)
        {
            m_dsp_poly =
                m_poly_factory->createPolyDSPInstance(m_nvoices, m_dynamicVoices, m_groupVoices);
            if (!m_dsp_poly)
            {
                clear();
                throw std::runtime_error(
                    "FaustProcessor::initFromFactory(): Cannot create Poly DSP instance.");
            }
            applyVelPower();
            applyVelCouplings();
            requireNoteTargets();
        }
        else
        {
            m_dsp = m_factory->createDSPInstance();
            if (!m_dsp)
            {
                clear();
                throw std::runtime_error(
                    "FaustProcessor::initFromFactory(): Cannot create DSP instance.");
            }
        }
    }
    catch (const std::exception& e)
    {
        clear();
        throw std::runtime_error(
            std::string("FaustProcessor::initFromFactory(): Exception creating DSP instance: ") +
            e.what());
    }
    catch (...)
    {
        clear();
        throw std::runtime_error(
            "FaustProcessor::initFromFactory(): Unknown exception creating DSP instance");
    }

    dsp* theDsp = is_polyphonic ? m_dsp_poly : m_dsp;

    try
    {
        int inputs = theDsp->getNumInputs();
        int outputs = theDsp->getNumOutputs();

        m_numInputChannels = inputs;
        m_numOutputChannels = outputs;

        setMainBusInputsAndOutputs(inputs, outputs);

        if (is_polyphonic)
        {
            m_midi_handler = rt_midi("my_midi");
            m_midi_handler.addMidiIn(m_dsp_poly);

            // nominal; processBlock grows these to the host's block size on the first call
            chunkInBuffer.setSize(std::max(1, m_numInputChannels), 1);
            chunkOutBuffer.setSize(std::max(1, m_numOutputChannels), 1);
        }

        m_ui = new APIUI();
        theDsp->buildUserInterface(m_ui);

        const int sr = (int)(mySampleRate + .5);

        m_soundUI = new MySoundUI(&m_SoundfileMap, m_faustAssetsPaths, sr);
        theDsp->buildUserInterface(m_soundUI);

        theDsp->init(sr);

        createParameterLayout();

        m_compileState = is_polyphonic ? kPoly : kMono;
    }
    catch (const std::exception& e)
    {
        clear();
        throw std::runtime_error(
            std::string(
                "FaustProcessor::initFromFactory(): Exception during DSP initialization: ") +
            e.what());
    }
    catch (...)
    {
        clear();
        throw std::runtime_error(
            "FaustProcessor::initFromFactory(): Unknown exception during DSP initialization");
    }

    return true;
}

bool FaustProcessor::compileSignals(std::vector<SigWrapper>& wrappers)
{
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    clear();

    auto pathToFaustLibraries = getPathToFaustLibraries();

    FaustArgvBuilder args;
    args.add("-I");
    args.add(pathToFaustLibraries);
    args.add("-I");
    args.add(pathToFaustLibraries + "/dx7");

    for (const auto& p : m_faustLibrariesPaths)
    {
        args.add("-I");
        args.add(p);
    }

    args.add(m_compileFlags);

    tvec signals;
    for (auto wrapper : wrappers)
    {
        signals.push_back(wrapper);
    }

    auto target = getTarget();
    std::string error_msg;

    m_factory = createDSPFactoryFromSignals("dawdreamer", signals, args.argc(), args.argv(), target,
                                            error_msg, m_llvmOptLevel);

    if (!m_factory)
    {
        clear();
        throw std::runtime_error("FaustProcessor: " + error_msg);
    }

    m_dsp = m_factory->createDSPInstance();
    if (!m_dsp)
    {
        throw std::runtime_error("FaustProcessor: m_dsp not created.");
    }

    // create new factory
    bool is_polyphonic = m_nvoices > 0;
    auto theDsp = m_dsp;
    if (is_polyphonic)
    {
        // Allocate polyphonic DSP
        m_dsp_poly = new mydsp_poly(m_dsp, m_nvoices, m_dynamicVoices, m_groupVoices);
        applyVelPower();
        applyVelCouplings();
        requireNoteTargets();
        theDsp = m_dsp_poly;
    }

    // get channels
    int inputs = theDsp->getNumInputs();
    int outputs = theDsp->getNumOutputs();

    m_numInputChannels = inputs;
    m_numOutputChannels = outputs;

    setMainBusInputsAndOutputs(inputs, outputs);

    // make new UI
    if (is_polyphonic)
    {
        m_midi_handler = rt_midi("my_midi");
        m_midi_handler.addMidiIn(m_dsp_poly);

        // nominal; processBlock grows these to the host's block size on the first call
        chunkInBuffer.setSize(std::max(1, m_numInputChannels), 1);
        chunkOutBuffer.setSize(std::max(1, m_numOutputChannels), 1);
    }

    m_ui = new APIUI();
    theDsp->buildUserInterface(m_ui);

    const int sr = (int)(mySampleRate + .5);

    m_soundUI = new MySoundUI(&m_SoundfileMap, m_faustAssetsPaths, sr);
    theDsp->buildUserInterface(m_soundUI);

    // init
    theDsp->init(sr);

    createParameterLayout();

    m_compileState = is_polyphonic ? kSignalPoly : kSignalMono;

    return true;
}

bool FaustProcessor::compileSignals(std::vector<SigWrapper>& wrappers,
                                    const std::vector<std::string>& in_argv)
{
    refuseDoubleFlag(in_argv, "compile_signals");
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    clear();

    auto pathToFaustLibraries = getPathToFaustLibraries();

    FaustArgvBuilder args;
    args.add("-I");
    args.add(pathToFaustLibraries);
    args.add("-I");
    args.add(pathToFaustLibraries + "/dx7");

    for (const auto& p : m_faustLibrariesPaths)
    {
        args.add("-I");
        args.add(p);
    }

    args.add(m_compileFlags);
    args.add(in_argv);

    tvec signals;
    for (auto wrapper : wrappers)
    {
        signals.push_back(wrapper);
    }

    auto target = getTarget();
    std::string error_msg;

    m_factory = createDSPFactoryFromSignals("dawdreamer", signals, args.argc(), args.argv(), target,
                                            error_msg, m_llvmOptLevel);

    if (!m_factory)
    {
        clear();
        throw std::runtime_error("FaustProcessor: " + error_msg);
    }

    m_dsp = m_factory->createDSPInstance();
    if (!m_dsp)
    {
        throw std::runtime_error("FaustProcessor: m_dsp not created.");
    }

    // create new factory
    bool is_polyphonic = m_nvoices > 0;
    auto theDsp = m_dsp;
    if (is_polyphonic)
    {
        // Allocate polyphonic DSP
        m_dsp_poly = new mydsp_poly(m_dsp, m_nvoices, m_dynamicVoices, m_groupVoices);
        applyVelPower();
        applyVelCouplings();
        requireNoteTargets();
        theDsp = m_dsp_poly;
    }

    // get channels
    int inputs = theDsp->getNumInputs();
    int outputs = theDsp->getNumOutputs();

    m_numInputChannels = inputs;
    m_numOutputChannels = outputs;

    setMainBusInputsAndOutputs(inputs, outputs);

    // make new UI
    if (is_polyphonic)
    {
        m_midi_handler = rt_midi("my_midi");
        m_midi_handler.addMidiIn(m_dsp_poly);

        // nominal; processBlock grows these to the host's block size on the first call
        chunkInBuffer.setSize(std::max(1, m_numInputChannels), 1);
        chunkOutBuffer.setSize(std::max(1, m_numOutputChannels), 1);
    }

    m_ui = new APIUI();
    theDsp->buildUserInterface(m_ui);

    const int sr = (int)(mySampleRate + .5);

    m_soundUI = new MySoundUI(&m_SoundfileMap, m_faustAssetsPaths, sr);
    theDsp->buildUserInterface(m_soundUI);

    // init
    theDsp->init(sr);

    createParameterLayout();

    m_compileState = is_polyphonic ? kSignalPoly : kSignalMono;

    return true;
}

bool FaustProcessor::compileBox(BoxWrapper& box)
{
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    clear();

    auto pathToFaustLibraries = getPathToFaustLibraries();

    FaustArgvBuilder args;
    args.add("-I");
    args.add(pathToFaustLibraries);
    args.add("-I");
    args.add(pathToFaustLibraries + "/dx7");

    for (const auto& p : m_faustLibrariesPaths)
    {
        args.add("-I");
        args.add(p);
    }

    args.add(m_compileFlags);

    auto target = this->getTarget();
    std::string error_msg;

    m_factory = createDSPFactoryFromBoxes("dawdreamer", box, args.argc(), args.argv(), target,
                                          error_msg, m_llvmOptLevel);

    if (!m_factory)
    {
        clear();
        throw std::runtime_error("FaustProcessor: " + error_msg);
    }

    m_dsp = m_factory->createDSPInstance();
    assert(m_dsp);

    // create new factory
    bool is_polyphonic = m_nvoices > 0;
    auto theDsp = m_dsp;
    if (is_polyphonic)
    {
        // Allocate polyphonic DSP
        m_dsp_poly = new mydsp_poly(m_dsp, m_nvoices, m_dynamicVoices, m_groupVoices);
        applyVelPower();
        applyVelCouplings();
        requireNoteTargets();
        theDsp = m_dsp_poly;
    }

    // get channels
    int inputs = theDsp->getNumInputs();
    int outputs = theDsp->getNumOutputs();

    m_numInputChannels = inputs;
    m_numOutputChannels = outputs;

    setMainBusInputsAndOutputs(inputs, outputs);

    // make new UI
    if (is_polyphonic)
    {
        m_midi_handler = rt_midi("my_midi");
        m_midi_handler.addMidiIn(m_dsp_poly);

        // nominal; processBlock grows these to the host's block size on the first call
        chunkInBuffer.setSize(std::max(1, m_numInputChannels), 1);
        chunkOutBuffer.setSize(std::max(1, m_numOutputChannels), 1);
    }

    m_ui = new APIUI();
    theDsp->buildUserInterface(m_ui);

    const int sr = (int)(mySampleRate + .5);

    m_soundUI = new MySoundUI(&m_SoundfileMap, m_faustAssetsPaths, sr);
    theDsp->buildUserInterface(m_soundUI);

    // init
    theDsp->init(sr);

    createParameterLayout();

    m_compileState = is_polyphonic ? kSignalPoly : kSignalMono;

    return true;
}

bool FaustProcessor::compileBox(BoxWrapper& box, const std::vector<std::string>& in_argv)
{
    refuseDoubleFlag(in_argv, "compile_box");
    std::lock_guard<std::mutex> lock(faustCompileMutex);

    clear();

    auto pathToFaustLibraries = getPathToFaustLibraries();

    FaustArgvBuilder args;
    args.add("-I");
    args.add(pathToFaustLibraries);
    args.add("-I");
    args.add(pathToFaustLibraries + "/dx7");

    for (const auto& p : m_faustLibrariesPaths)
    {
        args.add("-I");
        args.add(p);
    }

    args.add(m_compileFlags);
    args.add(in_argv);

    auto target = this->getTarget();
    std::string error_msg;

    m_factory = createDSPFactoryFromBoxes("dawdreamer", box, args.argc(), args.argv(), target,
                                          error_msg, m_llvmOptLevel);

    if (!m_factory)
    {
        clear();
        throw std::runtime_error("FaustProcessor: " + error_msg);
    }

    m_dsp = m_factory->createDSPInstance();
    assert(m_dsp);

    // create new factory
    bool is_polyphonic = m_nvoices > 0;
    auto theDsp = m_dsp;
    if (is_polyphonic)
    {
        // Allocate polyphonic DSP
        m_dsp_poly = new mydsp_poly(m_dsp, m_nvoices, m_dynamicVoices, m_groupVoices);
        applyVelPower();
        applyVelCouplings();
        requireNoteTargets();
        theDsp = m_dsp_poly;
    }

    // get channels
    int inputs = theDsp->getNumInputs();
    int outputs = theDsp->getNumOutputs();

    m_numInputChannels = inputs;
    m_numOutputChannels = outputs;

    setMainBusInputsAndOutputs(inputs, outputs);

    // make new UI
    if (is_polyphonic)
    {
        m_midi_handler = rt_midi("my_midi");
        m_midi_handler.addMidiIn(m_dsp_poly);

        // nominal; processBlock grows these to the host's block size on the first call
        chunkInBuffer.setSize(std::max(1, m_numInputChannels), 1);
        chunkOutBuffer.setSize(std::max(1, m_numOutputChannels), 1);
    }

    m_ui = new APIUI();
    theDsp->buildUserInterface(m_ui);

    const int sr = (int)(mySampleRate + .5);

    m_soundUI = new MySoundUI(&m_SoundfileMap, m_faustAssetsPaths, sr);
    theDsp->buildUserInterface(m_soundUI);

    // init
    theDsp->init(sr);

    createParameterLayout();

    m_compileState = is_polyphonic ? kSignalPoly : kSignalMono;

    return true;
}

bool FaustProcessor::setDSPFile(const std::string& path)
{
    m_compileState = kNotCompiled;

    if (!std::filesystem::exists(path.c_str()))
    {
        throw std::runtime_error("File not found: " + path);
    }

    if (path.empty())
    {
        throw std::runtime_error("Path to DSP file is empty.");
    }

    // open file
    std::ifstream fin(path.c_str());
    // check
    if (!fin.good())
    {
        // error
        throw std::runtime_error("FaustProcessor::setDSPFile(): ERROR opening file: '" + path +
                                 "'");
    }

    // clear code string
    m_code = "";
    // get it
    for (std::string line; std::getline(fin, line);)
    {
        m_code += line + '\n';
    }

    return true;
}

bool FaustProcessor::setParamWithIndex(const int index, float p)
{
    COMPILE_FAUST
    if (!m_ui)
    {
        throw std::runtime_error("No UI for FaustProcessor.");
    }

    auto it = m_map_juceIndex_to_parAddress.find(index);
    if (it == m_map_juceIndex_to_parAddress.end())
    {
        throw std::runtime_error("A parameter with index " + std::to_string(index) +
                                 " is not valid for this FaustProcessor.");
    }

    auto& parAddress = it->second;

    return this->setAutomationValByStr(parAddress, p);
}

float FaustProcessor::getParamWithIndex(const int index)
{
    COMPILE_FAUST
    if (!m_ui)
        return 0; // todo: better handling

    auto it = m_map_juceIndex_to_parAddress.find(index);
    if (it == m_map_juceIndex_to_parAddress.end())
    {
        return 0.; // todo: better handling
    }

    auto& parAddress = it->second;

    return this->getAutomationAtZero(parAddress);
}

float FaustProcessor::getParamWithPath(const std::string& n)
{
    COMPILE_FAUST
    if (!m_ui)
        return 0; // todo: better handling

    return this->getAutomationAtZero(n);
}

std::string FaustProcessor::code()
{
    return m_code;
}

void FaustProcessor::createParameterLayout()
{
    juce::AudioProcessorParameterGroup group;

    m_map_juceIndex_to_faustIndex.clear();
    m_map_juceIndex_to_parAddress.clear();

    int numParamsAdded = 0;

    for (int i = 0; i < m_ui->getParamsCount(); ++i)
    {
        auto parameterName = m_ui->getParamAddress(i);

        auto parnameString = std::string(parameterName);

        // Ignore the Panic button.
        if (hasEnding(parnameString, std::string("/Panic")))
        {
            continue;
        }

        // ignore the names of parameters which are reserved for controlling
        // polyphony:
        // https://faustdoc.grame.fr/manual/midi/#standard-polyphony-parameters
        // Note that an advanced user might want to not do this in order to
        // have much more control over the frequencies of individual voices,
        // like how MPE works.
        if (m_nvoices > 0)
        {
            // aifi Track 2: hidden by default because the poly engine drives these
            // via MIDI; expose_poly_params=True opts into seeing and driving them
            // directly (the MPE-style use the comment above invites).
            if (!m_exposePolyParams &&
                (hasEnding(parnameString, std::string("/freq")) ||
                 hasEnding(parnameString, std::string("/note")) ||
                 hasEnding(parnameString, std::string("/gain")) ||
                 hasEnding(parnameString, std::string("/gate")) ||
                 hasEnding(parnameString, std::string("/vel")) ||
                 hasEnding(parnameString, std::string("/velocity"))))
            {
                continue;
            }

            if (!m_groupVoices &&
                hasStart(parnameString, std::string("/Sequencer/DSP1/Polyphonic/Voices/")))
            {
                // If we aren't grouping voices, FAUST for some reason is still adding
                // the "grouped" parameters to the UI, so we have to ignore them. The
                // per-voice "ungrouped" parameters won't be skipped.
                continue;
            }
        }

        m_map_juceIndex_to_faustIndex[numParamsAdded] = i;
        m_map_juceIndex_to_parAddress[numParamsAdded] = parnameString;

        auto parameterLabel = m_ui->getParamLabel(i);
        group.addChild(std::make_unique<AutomateParameterFloat>(
            parameterName, parameterName,
            NormalisableRange<float>(m_ui->getParamMin(i), m_ui->getParamMax(i)),
            m_ui->getParamInit(i), parameterLabel));

        numParamsAdded += 1;
    }

    this->setParameterTree(std::move(group));

    int i = 0;
    for (auto* parameter : getParameters())
    {
        int j = m_map_juceIndex_to_faustIndex[i];
        // give it a valid single sample of automation.
        ProcessorBase::setAutomationValByIndex(i, m_ui->getParamInit(j));
        i++;
    }
}

nb::list FaustProcessor::getPluginParametersDescription()
{
    COMPILE_FAUST

    nb::list myList;

    if (m_compileState)
    {
        int i = 0;
        for (auto* parameter : getParameters())
        {
            std::string theName = parameter->getName(DAW_PARAMETER_MAX_NAME_LENGTH).toStdString();
            std::string label = parameter->getLabel().toStdString();

            auto it = m_map_juceIndex_to_faustIndex.find(i);
            if (it == m_map_juceIndex_to_faustIndex.end())
            {
                i++;
                continue;
            }

            int faustIndex = it->second;

            auto paramItemType = m_ui->getParamItemType(faustIndex);

            bool isDiscrete = (paramItemType == APIUI::kButton) ||
                              (paramItemType == APIUI::kCheckButton) ||
                              (paramItemType == APIUI::kNumEntry);

            float step = m_ui->getParamStep(faustIndex);

            long long numSteps =
                step <= std::numeric_limits<float>::min()
                    ? std::numeric_limits<long long>::max()
                    : (long long)((m_ui->getParamMax(faustIndex) - m_ui->getParamMin(faustIndex)) /
                                  step) +
                          1;

            // todo: It would be better for DawDreamer to store the discrete
            // parameters correctly, but we're still saving them all as
            // AutomateParameterFloat.
            // bool isDiscrete = parameter->isDiscrete();
            // int numSteps = processorParams->getNumSteps();

            nb::dict myDictionary;
            myDictionary["index"] = i;
            myDictionary["name"] = theName;
            myDictionary["numSteps"] = numSteps;
            myDictionary["isDiscrete"] = isDiscrete;
            myDictionary["label"] = label;

            myDictionary["min"] = m_ui->getParamMin(faustIndex);
            myDictionary["max"] = m_ui->getParamMax(faustIndex);
            myDictionary["step"] = step;
            myDictionary["value"] = this->getAutomationAtZero(theName);

            // aifi Track 2: forward the Faust-declared UI metadata + init + group
            // that the description used to drop. NOTE: APIUI::getMetadata(int)
            // (the map form) returns c_str() pointers into a LOCAL copy of the
            // metadata map - dangling the moment it returns. Use the two-arg key
            // lookup, which points into the live fMetaData store.
            myDictionary["init"] = m_ui->getParamInit(faustIndex);
            static const char* kMetaKeys[] = {"unit",    "scale",  "style", "midi",
                                              "tooltip", "hidden", "type"};
            for (const char* key : kMetaKeys)
            {
                const char* metaVal = m_ui->getMetadata(faustIndex, key);
                if (metaVal != nullptr)
                {
                    myDictionary[key] = std::string(metaVal);
                }
            }
            // group = the containing UI box (the full path minus the leaf label)
            std::string paramAddress(m_ui->getParamAddress(faustIndex));
            auto lastSlash = paramAddress.rfind('/');
            myDictionary["group"] = (lastSlash == std::string::npos)
                                        ? std::string("")
                                        : paramAddress.substr(0, lastSlash);

            myList.append(myDictionary);
            i++;
        }
    }
    else
    {
        throw std::runtime_error("ERROR: The Faust process isn't compiled.");
    }

    return myList;
}

int FaustProcessor::getNumMidiEvents()
{
    return myMidiBufferSec.getNumEvents() + myMidiBufferQN.getNumEvents();
};

bool FaustProcessor::loadMidi(const std::string& path, bool clearPrevious, bool isBeats,
                              bool allEvents)
{
    if (!std::filesystem::exists(path.c_str()))
    {
        throw std::runtime_error("File not found: " + path);
    }

    File file = File(path);
    FileInputStream fileStream(file);
    MidiFile midiFile;
    midiFile.readFrom(fileStream);

    if (clearPrevious)
    {
        myMidiBufferSec.clear();
        myMidiBufferQN.clear();
    }

    if (!isBeats)
    {
        midiFile.convertTimestampTicksToSeconds();

        for (int t = 0; t < midiFile.getNumTracks(); t++)
        {
            const MidiMessageSequence* track = midiFile.getTrack(t);
            for (int i = 0; i < track->getNumEvents(); i++)
            {
                MidiMessage& m = track->getEventPointer(i)->message;
                int sampleOffset = (int)(mySampleRate * m.getTimeStamp());
                if (allEvents || m.isNoteOff() || m.isNoteOn())
                {
                    myMidiBufferSec.addEvent(m, sampleOffset);
                }
            }
        }
    }
    else
    {
        auto timeFormat = midiFile.getTimeFormat(); // the ppqn (Ableton makes midi
                                                    // files with 96 ppqn)

        for (int t = 0; t < midiFile.getNumTracks(); t++)
        {
            const MidiMessageSequence* track = midiFile.getTrack(t);
            for (int i = 0; i < track->getNumEvents(); i++)
            {
                MidiMessage& m = track->getEventPointer(i)->message;

                if (allEvents || m.isNoteOff() || m.isNoteOn())
                {
                    // convert timestamp from its original time format to our high
                    // resolution PPQN
                    auto timeStamp = m.getTimeStamp() * PPQN / timeFormat;
                    myMidiBufferQN.addEvent(m, timeStamp);
                }
            }
        }
    }

    return true;
}

void FaustProcessor::clearMidi()
{
    myMidiBufferSec.clear();
    myMidiBufferQN.clear();
    m_activeExpr.clear();   // per-note expression state is per-render (warm cache calls this)
    m_activeBend.clear();   // per-note bend state is likewise per-render
}

bool FaustProcessor::addMidiNote(uint8 midiNote, uint8 midiVelocity, const double noteStart,
                                 const double noteLength, bool isBeats)
{
    if (midiNote > 255)
        midiNote = 255;
    if (midiNote < 0)
        midiNote = 0;
    if (midiVelocity > 255)
        midiVelocity = 255;
    if (midiVelocity < 0)
        midiVelocity = 0;
    if (noteLength <= 0)
    {
        throw std::runtime_error("The note length must be greater than zero.");
    }

    // Get the note on midiBuffer.
    MidiMessage onMessage = MidiMessage::noteOn(1, midiNote, midiVelocity);

    MidiMessage offMessage = MidiMessage::noteOff(1, midiNote, midiVelocity);

    if (!isBeats)
    {
        auto startTime = noteStart * mySampleRate;
        onMessage.setTimeStamp(startTime);
        offMessage.setTimeStamp(startTime + noteLength * mySampleRate);
        myMidiBufferSec.addEvent(onMessage, (int)onMessage.getTimeStamp());
        myMidiBufferSec.addEvent(offMessage, (int)offMessage.getTimeStamp());
    }
    else
    {
        auto startTime = noteStart * PPQN;
        onMessage.setTimeStamp(startTime);
        offMessage.setTimeStamp(startTime + noteLength * PPQN);
        myMidiBufferQN.addEvent(onMessage, (int)onMessage.getTimeStamp());
        myMidiBufferQN.addEvent(offMessage, (int)offMessage.getTimeStamp());
    }

    return true;
}

void FaustProcessor::saveMIDI(std::string& savePath)
{
    MidiFile file;

    // 30*80 = 2400, so that's why the MIDI messages had their
    // timestamp set to seconds*2400
    file.setSmpteTimeFormat(30, 80);

    File myFile(savePath);

    file.addTrack(myRecordedMidiSequence);

    juce::FileOutputStream stream(myFile);
    if (stream.openedOk())
    {
        // overwrite existing file.
        stream.setPosition(0);
        stream.truncate();
    }
    file.writeTo(stream);
}

using myaudiotype = nb::ndarray<float>;

void FaustProcessor::setSoundfiles(nb::dict d)
{
    m_compileState = kNotCompiled;

    m_SoundfileMap.clear();

    for (auto&& [potentialString, potentialListOfAudio] : d)
    {
        if (!nb::isinstance<nb::str>(potentialString))
        {
            throw std::runtime_error(
                "Error with FaustProcessor::setSoundfiles. Something was wrong with "
                "the keys of the dictionary.");
            return;
        }

        auto soundfileName = nb::cast<std::string>(potentialString);

        if (!nb::isinstance<nb::list>(potentialListOfAudio))
        {
            // todo: if it's audio, it's ok. Just use it.
            throw std::runtime_error("Error with FaustProcessor::setSoundfiles. The values of the "
                                     "dictionary must be lists of audio data.");
            return;
        }

        nb::list listOfAudio = nb::cast<nb::list>(potentialListOfAudio);

        for (nb::handle potentialAudio : listOfAudio)
        {
            // if (nb::isinstance<myaudiotype>(potentialAudio)) {

            // todo: safer casting?
            auto audioData = nb::cast<myaudiotype>(potentialAudio);

            float* input_ptr = (float*)audioData.data();

            AudioSampleBuffer buffer;

            int num_channels = (int)audioData.shape(0);
            int num_samples = (int)audioData.shape(1);

            buffer.setSize(num_channels, num_samples);

            // Get strides - nanobind returns ELEMENT strides, not byte strides
            size_t elem_stride_ch =
                audioData.stride(0); // stride for channel dimension (in elements)
            size_t elem_stride_sample =
                audioData.stride(1); // stride for sample dimension (in elements)

            // Check if C-contiguous (row-major): channels x samples
            bool is_c_contiguous = (elem_stride_sample == 1 && elem_stride_ch == num_samples);

            if (is_c_contiguous)
            {
                // Fast path for C-contiguous arrays
                for (int chan = 0; chan < num_channels; chan++)
                {
                    buffer.copyFrom(chan, 0, input_ptr, num_samples);
                    input_ptr += num_samples;
                }
            }
            else
            {
                // General path using strides (handles F-contiguous and other layouts)
                for (int chan = 0; chan < num_channels; chan++)
                {
                    float* chan_ptr = input_ptr + (chan * elem_stride_ch);
                    float* dest = buffer.getWritePointer(chan);
                    for (int samp = 0; samp < num_samples; samp++)
                    {
                        dest[samp] = chan_ptr[samp * elem_stride_sample];
                    }
                }
            }

            m_SoundfileMap[soundfileName].push_back(buffer);

            //}
            // else {
            //	std::cerr << "key's value's list didn't contain audio data." <<
            // std::endl;
            //}
        }
    }
}

double FaustProcessor::getVelPower()
{
    return m_velPower;
}

void FaustProcessor::setVelPower(double power)
{
    if (power <= 0.)
    {
        throw std::runtime_error("vel_power must be > 0.");
    }
    m_velPower = power;
    applyVelPower();
}

void FaustProcessor::applyVelPower()
{
    // Voices exist only after a poly compile; each compile site calls this again, so a
    // vel_power set before set_dsp_string still lands. 1.0 writes faust's stock vel/127
    // function back to every '/gain' voice, so a processor set to another power and then
    // to 1.0 plays the stock curve again.
    if (!m_dsp_poly)
    {
        return;
    }
    const double p = m_velPower;
    // The factory path (setDSPString -> initFromFactory) hands back a dsp_poly_effect
    // WRAPPING the mydsp_poly; the direct paths construct mydsp_poly itself. Unwrap,
    // and fail LOUD on an unknown shape — a silent return here would render every
    // composed dynamic on the stock linear curve while claiming vel_power was set.
    dsp_poly* target = m_dsp_poly;
    if (auto* eff = dynamic_cast<dsp_poly_effect*>(target))
    {
        target = eff->getPolyDSP();
    }
    auto* poly = dynamic_cast<mydsp_poly*>(target);
    if (!poly)
    {
        throw std::runtime_error(
            "FaustProcessor::applyVelPower: poly DSP is neither mydsp_poly nor a "
            "dsp_poly_effect wrapping one — vel_power cannot be applied.");
    }
    for (auto* voice : poly->fVoiceTable)
    {
        bool drivesGain = false;
        bool drivesVel = false;
        for (const auto& path : voice->fGainPath)
        {
            // only the '/gain' convention takes the normalized curve; a '/vel|/velocity'
            // slider receives RAW velocity for the DSP to shape itself (faust convention)
            if (path.size() >= 5 && path.compare(path.size() - 5, 5, "/gain") == 0)
            {
                drivesGain = true;
            }
            else if ((path.size() >= 4 && path.compare(path.size() - 4, 4, "/vel") == 0) ||
                     (path.size() >= 9 && path.compare(path.size() - 9, 9, "/velocity") == 0))
            {
                drivesVel = true;
            }
        }
        if (p == 1.0)
        {
            // dsp_voice::extractPaths' own '/gain' function; a voice that also declares a
            // '/vel|/velocity' slider never took a power curve and keeps faust's choice.
            if (drivesGain && !drivesVel)
            {
                voice->fVelFun = [](int velocity) { return double(velocity) / 127.0; };
            }
            continue;
        }
        if (drivesGain && drivesVel)
        {
            // aifi (2026-07-17): stock extractPaths funnels '/gain' AND '/vel|/velocity' into ONE
            // fGainPath driven by ONE fVelFun — a hybrid voice would get the pow curve on its
            // raw-velocity slider ([0,1]^p where the DSP expects 0..127 ≈ silence). No shipped
            // voice declares both; the first that does must fail LOUD, not render wrong.
            throw std::runtime_error(
                "FaustProcessor::applyVelPower: a voice declares BOTH a '/gain' and a "
                "'/vel|/velocity' slider — they share one velocity function, so the raw-velocity "
                "slider would silently receive the normalized pow curve. Rename one of the two.");
        }
        if (drivesGain)
        {
            voice->fVelFun = [p](int velocity)
            { return std::pow(double(velocity) / 127.0, p); };
        }
    }
}

void FaustProcessor::setVelCoupling(const std::string& param, double lo, double hi,
                                    double curve)
{
    if (param.empty())
    {
        throw std::runtime_error("FaustProcessor::setVelCoupling: parameter must not be empty.");
    }
    if (!(curve > 0.0))
    {
        throw std::runtime_error("FaustProcessor::setVelCoupling: curve must be > 0.");
    }
    // applyVelCouplings validates the whole table before it writes a voice, so a refused
    // coupling restores the table it found and the processor takes the next coupling.
    const auto previous = m_velCouplings;
    bool reconfigured = false;
    for (auto& coupling : m_velCouplings)
    {
        if (coupling.fPath == param)
        {
            // re-configuring an existing coupling is idempotent, never a duplicate
            coupling.fLo = lo;
            coupling.fHi = hi;
            coupling.fCurve = curve;
            reconfigured = true;
            break;
        }
    }
    if (!reconfigured)
    {
        m_velCouplings.push_back(dsp_voice::VelCoupling{param, lo, hi, curve});
    }
    try
    {
        applyVelCouplings();
    }
    catch (...)
    {
        m_velCouplings = previous;
        throw;
    }
}

void FaustProcessor::clearVelCouplings()
{
    m_velCouplings.clear();
    applyVelCouplings();
}

void FaustProcessor::applyVelCouplings()
{
    // Mirror applyVelPower: voices exist only after a poly compile; every compile
    // site re-applies, so a coupling set before set_dsp_string still lands. An
    // empty list still SYNCS (clears) the voices' coupling tables.
    auto* poly = voicePoly("applyVelCouplings");
    if (!poly)
    {
        return;
    }
    for (const auto& coupling : m_velCouplings)
    {
        requireVoiceParam(poly, coupling.fPath, "applyVelCouplings",
                          "the coupling would silently no-op. Fix the parameter name or "
                          "remove the coupling.");
    }
    for (auto* voice : poly->fVoiceTable)
    {
        voice->fVelCouplings = m_velCouplings;
    }
}

mydsp_poly* FaustProcessor::voicePoly(const char* caller)
{
    if (!m_dsp_poly)
    {
        return nullptr;
    }
    dsp_poly* target = m_dsp_poly;
    if (auto* eff = dynamic_cast<dsp_poly_effect*>(target))
    {
        target = eff->getPolyDSP();
    }
    auto* poly = dynamic_cast<mydsp_poly*>(target);
    if (!poly)
    {
        throw std::runtime_error(std::string("FaustProcessor::") + caller +
                                 ": poly DSP is neither mydsp_poly nor a dsp_poly_effect "
                                 "wrapping one - its voices cannot be reached.");
    }
    return poly;
}

void FaustProcessor::requireVoiceParam(mydsp_poly* poly, const std::string& param,
                                       const char* caller, const char* consequence)
{
    // MapUI::setParamValue prints one stderr line per write to a missing parameter and
    // returns, so a per-voice write the voice cannot take is refused here, loud.
    if (poly->fVoiceTable.empty())
    {
        return;
    }
    auto* v0 = poly->fVoiceTable[0];
    bool found = v0->getFullpathMap().count(param) > 0 ||
                 v0->getShortnameMap().count(param) > 0 || v0->getLabelMap().count(param) > 0;
    if (!found)
    {
        throw std::runtime_error(std::string("FaustProcessor::") + caller +
                                 ": no voice parameter matches '" + param +
                                 "' (full path, shortname, or label) - " + consequence);
    }
}

void FaustProcessor::requireNoteTargets()
{
    auto* poly = voicePoly("compile");
    if (!poly)
    {
        return;
    }
    if (m_noteExprEnabled)
    {
        requireVoiceParam(poly, m_noteExprParam, "compile", kNoteExprNoOp);
    }
    if (m_bendEnabled)
    {
        requireVoiceParam(poly, m_bendParam, "compile", kNoteBendsNoOp);
    }
}

#endif
