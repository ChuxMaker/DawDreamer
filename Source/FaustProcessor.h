#pragma once
#include "MidiSerialization.h"
#include "PickleVersion.h"
#include "ProcessorBase.h"

#ifdef BUILD_DAWDREAMER_FAUST
#include <faust/compiler/generator/libfaust.h>
#include <faust/compiler/utils/TMutex.h>
#include <faust/dsp/interpreter-dsp.h>
#include <faust/dsp/llvm-dsp.h>
#include <faust/dsp/poly-interpreter-dsp.h>
#include <faust/dsp/poly-llvm-dsp.h>
#include <faust/export.h>
#include <faust/gui/APIUI.h>
#include <faust/gui/MidiUI.h>
#include <faust/gui/SoundUI.h>
#include <faust/midi/rt-midi.h>

#include <cmath>
#include <map>
#include <unordered_map>

#include "FaustArgvBuilder.h"
#include "FaustSignalAPI.h"
#include "SoundfileCompatibility.h"

/*
A custom implementation of SoundUI. For a requested soundfile primitive in
Faust, we first try to find it in our Python dictionary of buffers. If it's not
found, we resort to using the parent's JuceReader implementation which is still
capable of loading wav files directly from the filesystem.
*/
class MySoundUI : public SoundUI
{
  private:
    std::map<std::string, std::vector<juce::AudioSampleBuffer>>* m_SoundfileMap;
    int m_sampleRate = -1;

  public:
    MySoundUI(std::map<std::string, std::vector<juce::AudioSampleBuffer>>* soundfileMap,
              const std::vector<std::string>& sound_directories, int sample_rate = -1,
              SoundfileReader* reader = nullptr, bool is_double = false)
        : SoundUI(sound_directories, sample_rate, reader, is_double)
    {
        jassert(soundfileMap);
        m_SoundfileMap = soundfileMap;
        m_sampleRate = sample_rate;
    }

    void addSoundfile(const char* label, const char* url, Soundfile** sf_zone)
    {
        // Parse the possible list
        std::string saved_url_real = std::string(label);
        if (fSoundfileMap.find(saved_url_real) != fSoundfileMap.end())
        {
            // Get the soundfile.
            *sf_zone = fSoundfileMap[saved_url_real].get();
            return;
        }

        if (m_SoundfileMap->find(saved_url_real) != m_SoundfileMap->end())
        {
            int total_length = 0;
            int numChannels = 1; // start with at least 1 channel. This may
                                 // increase due to code below.

            auto buffers = m_SoundfileMap->at(saved_url_real);

            for (auto& buffer : buffers)
            {
                total_length += buffer.getNumSamples();
                numChannels = std::max(numChannels, buffer.getNumChannels());
            }

            total_length += (MAX_SOUNDFILE_PARTS - buffers.size()) * BUFFER_SIZE;

            Soundfile* soundfile =
                new Soundfile(numChannels, total_length, MAX_CHAN, (int)buffers.size(), false);

            // Manually fill in the soundfile:
            // The following code is a modification of
            // SoundfileReader::createSoundfile and SoundfileReader::readFile

            int offset = 0;

            int i = 0;
            for (auto& buffer : buffers)
            {
                int numSamples = buffer.getNumSamples();

                soundfile->fLength[i] = numSamples;
                soundfile->fSR[i] = m_sampleRate;
                soundfile->fOffset[i] = offset;

                void* tmpBuffers = alloca(soundfile->fChannels * sizeof(float*));
                soundfile->getBuffersOffsetReal<float>(tmpBuffers, offset);

                for (int chan = 0; chan < buffer.getNumChannels(); chan++)
                {
                    for (int sample = 0; sample < numSamples; sample++)
                    {
                        // todo: don't assume float
                        // todo: use memcpy or similar to be faster
                        static_cast<float**>(soundfile->fBuffers)[chan][offset + sample] =
                            buffer.getSample(chan, sample);
                    }
                }

                offset += soundfile->fLength[i];
                i++;
            }

            // Complete with empty parts
            for (auto i = (int)buffers.size(); i < MAX_SOUNDFILE_PARTS; i++)
            {
                soundfile->emptyFile(i, offset);
            }

            // Only older Faust runtimes need duplicated channel pointers.
            dawdreamer::shareSoundfileBuffers(soundfile, numChannels, MAX_CHAN, 0);
            fSoundfileMap[saved_url_real] = std::shared_ptr<Soundfile>(soundfile);

            // Get the soundfile pointer
            *sf_zone = fSoundfileMap[saved_url_real].get();
            return;
        }

        // The requested sound url wasn't in our python dictionary, so use the
        // inherited method to load it from the filesystem.
        SoundUI::addSoundfile(label, url, sf_zone);
    }
};

template <typename Ch, typename Traits = std::char_traits<Ch>, typename Sequence = std::vector<Ch>>
struct basic_seqbuf : std::basic_streambuf<Ch, Traits>
{
    typedef std::basic_streambuf<Ch, Traits> base_type;
    typedef typename base_type::int_type int_type;
    typedef typename base_type::traits_type traits_type;

    virtual int_type overflow(int_type ch)
    {
        if (traits_type::eq_int_type(ch, traits_type::eof()))
            return traits_type::eof();
        c.push_back(traits_type::to_char_type(ch));
        return ch;
    }

    Sequence const& get_sequence() const { return c; }

  protected:
    Sequence c;
};

// convenient typedefs
typedef basic_seqbuf<char> seqbuf;

class FaustProcessor : public ProcessorBase
{
  public:
    FaustProcessor(std::string newUniqueName, double sampleRate, int samplesPerBlock);
    ~FaustProcessor();

    bool canApplyBusesLayout(const juce::AudioProcessor::BusesLayout& layout) override;
    void prepareToPlay(double sampleRate, int samplesPerBlock) override;

    int getTotalNumOutputChannels() override
    {
        if (!m_compileState)
        {
            this->compile();
        }
        return ProcessorBase::getTotalNumOutputChannels();
    }

    int getTotalNumInputChannels() override
    {
        if (!m_compileState)
        {
            this->compile();
        }
        return ProcessorBase::getTotalNumInputChannels();
    }

    void processBlock(juce::AudioSampleBuffer& buffer, juce::MidiBuffer& midiBuffer) override;

    bool acceptsMidi() const override { return false; } // todo: faust should be able to play MIDI.
    bool producesMidi() const override { return false; }

    void reset() override;

    void createParameterLayout();

    const juce::String getName() const override { return "FaustProcessor"; }

    void automateParameters(AudioPlayHead::PositionInfo& posInfo, int numSamples) override;
    bool setAutomation(std::string& parameterName, nb::ndarray<float> input,
                       std::uint32_t ppqn) override;

    // faust stuff
    void clear();
    bool compile();
    bool compileFromBitcode(const std::string& bitcode);

    // --- Machine-code factory cache (aifi Track 2; vendor/dawdreamer/
    // machine-code-cache.md). Persist the compiled factory as native object code
    // and reload it with NO LLVM codegen - the only cross-process byte-
    // deterministic (and recompile-free) cold path. Poly-aware: the poly factory
    // writes <path>_machine_process.o, <path>_machine_effect.o when the voice has an
    // effect, and <path>_machine_poly.txt naming which, which the restore checks.
    void writeMachineCode(const std::string& path);
    bool compileFromMachineCode(const std::string& path);
    bool initFromFactory();
    bool setDSPString(const std::string& code);
    bool setDSPFile(const std::string& path);
    bool setParamWithIndex(const int index, float p);
    float getParamWithIndex(const int index);
    float getParamWithPath(const std::string& n);
    std::string code();
    bool isCompiled() { return bool(m_compileState); };

    nb::list getPluginParametersDescription();

    bool getExposePolyParams();
    void setExposePolyParams(bool exposePolyParams);

    void setNumVoices(int numVoices);
    int getNumVoices();

    void setGroupVoices(bool groupVoices);
    int getGroupVoices();

    void setDynamicVoices(bool dynamicVoices);
    int getDynamicVoices();

    void setAutoImport(const std::string& s) { m_autoImport = s; }
    std::string getAutoImport() { return m_autoImport; }

    bool loadMidi(const std::string& path, bool clearPrevious, bool isBeats, bool allEvents);

    void clearMidi();

    int getNumMidiEvents();

    bool addMidiNote(const uint8 midiNote, const uint8 midiVelocity, const double noteStart,
                     const double noteLength, bool isBeats);

    void setSoundfiles(nb::dict);

    // --- Velocity->gain curve (aifi 2026-07-16) ------------------------------------
    // Faust's poly architecture maps a '/gain'-slider voice's velocity LINEARLY
    // (gain = vel/127, ~18 dB across the MIDI range) while acoustic instruments and
    // deep-sampled libraries span ~36 dB (amplitude ~ vel^2, the DLS convention).
    // vel_power sets gain = (vel/127)^p for '/gain' voices. A '/vel|/velocity'-named
    // slider keeps receiving RAW velocity (the faust convention for a DSP that shapes
    // its own response). Default 1.0 = stock faust behavior, byte-identical.
    double getVelPower();

    void setVelPower(double power);

    // --- Velocity->timbre couplings (aifi Track 2) ------------------------------
    // param = lo + (hi - lo) * (velocity/127)^curve, written to each voice INSIDE
    // dsp_voice::keyOn (fork faust patch: dsp_voice::fVelCouplings), so the
    // internal legato replay (keyOn(fNextNote, fNextVel)) and stolen-voice
    // restarts - which the host-side note-expression path never sees - get the
    // coupling too. Several couplings may target different parameters.
    void setVelCoupling(const std::string& param, double lo, double hi, double curve);
    void clearVelCouplings();

    // --- Per-note expression (Tier-A, aifi WS16) ---------------------------------
    // A per-voice parameter set from each note's velocity:
    //   base = lo + (hi - lo) * (velocity/127)^curve
    // written directly to the dsp_voice that keyOn() returns (a MapUI), so it is
    // genuinely per-note and bypasses the grouped UI -- the offline, deterministic,
    // fork-only path the stock wheel cannot do (it supersedes realize's running-gain
    // "win A" hack). With settle==1 or tau<=0 the value is STATIC (set once at
    // note-on). With tau>0 and settle!=1 it VARIES over the note's life (the envelope
    // / "deepen" step), modulated host-side per (control-rate) sample in processBlock:
    //   value(age) = base * (settle + (1 - settle) * exp(-age/tau))
    // settle<1 is a brightness DECAY (bright onset, mellows); settle>1 is a SWELL.
    // Default-off ⇒ byte-identical to stock.
    struct NoteExprState
    {
        double base;
        long long startSample;
    };
    static constexpr int kNoteExprStride = 64;   // control-rate update period (samples)

    void setNoteExpression(const std::string& param, double lo, double hi, double curve,
                           double settle, double tau)
    {
        // A compiled poly processor checks the parameter now; an uncompiled one at its compile.
        if (!param.empty())
        {
            if (auto* poly = voicePoly("setNoteExpression"))
            {
                requireVoiceParam(poly, param, "setNoteExpression", kNoteExprNoOp);
            }
        }
        m_noteExprParam = param;
        m_noteExprLo = lo;
        m_noteExprHi = hi;
        m_noteExprCurve = (curve > 0.0) ? curve : 1.0;
        m_noteExprSettle = settle;
        m_noteExprTau = tau;
        m_noteExprEnabled = !param.empty();
        m_noteExprDynamic = m_noteExprEnabled && tau > 0.0 && settle != 1.0;
        m_activeExpr.clear();
    }

    void clearNoteExpression()
    {
        m_noteExprEnabled = false;
        m_noteExprDynamic = false;
        m_activeExpr.clear();
    }

    // base (onset / static) expression value for a note's velocity.
    double noteExprBase(int velocity) const
    {
        double norm = double(velocity) / 127.0;
        if (norm < 0.0) norm = 0.0;
        if (norm > 1.0) norm = 1.0;
        double shaped = (m_noteExprCurve == 1.0) ? norm : std::pow(norm, m_noteExprCurve);
        return m_noteExprLo + (m_noteExprHi - m_noteExprLo) * shaped;
    }

    // Called at each keyOn with the voice keyOn returned + the absolute sample index.
    // Sets the onset value immediately (note start, amplitude ~0 -> no click) and, when
    // the envelope is dynamic, registers the voice so updateNoteExpression() can modulate
    // it over the note. Keyed by voice pointer (bounded by num_voices; a reused/stolen
    // voice's entry is overwritten by its next note).
    void applyNoteExpression(MapUI* voice, int velocity, long long sample)
    {
        if (!m_noteExprEnabled || voice == nullptr)
            return;
        double base = noteExprBase(velocity);
        voice->setParamValue(m_noteExprParam, FAUSTFLOAT(base));
        if (m_noteExprDynamic)
            m_activeExpr[voice] = NoteExprState{base, sample};
    }

    // Control-rate update of every active voice's expression param toward its settle
    // value. Called every kNoteExprStride samples from processBlock (the envelope is slow
    // vs audio rate, so control-rate stepping is inaudible and keeps render fast).
    void updateNoteExpression(long long sample)
    {
        if (!m_noteExprDynamic || m_activeExpr.empty())
            return;
        for (auto& kv : m_activeExpr)
        {
            double age = double(sample - kv.second.startSample) / mySampleRate;
            if (age < 0.0) age = 0.0;
            double env = m_noteExprSettle +
                         (1.0 - m_noteExprSettle) * std::exp(-age / m_noteExprTau);
            kv.first->setParamValue(m_noteExprParam, FAUSTFLOAT(kv.second.base * env));
        }
    }

    // ---- Per-note PITCH BEND (Tier-A, WS18 / ADR 0031 R3) ---------------------------
    // Each bending note carries its OWN breakpoint curve (t_seconds_from_onset, semitones).
    // At key-on the curve is matched to the starting note by (pitch, onset) and applied to
    // that voice's "bend" param at control rate over the note's life; a non-bending note
    // resets its voice's bend to 0 (so a reused/stolen voice never inherits a prior bend).
    // Default-off (no curves) ⇒ the "bend" param is never written ⇒ byte-identical render.
    // The voice DSP multiplies freq by 2^(bend/12); a voice with no "bend" param ignores it.
    struct NoteBend
    {
        int pitch = 0;
        long long startSample = 0;
        std::vector<std::pair<double, double>> points;   // (t_sec_from_onset, semitones)
        bool used = false;
    };
    struct ActiveBend
    {
        const NoteBend* bend = nullptr;
        long long startSample = 0;
    };

    void setNoteBends(nb::list bends)
    {
        std::vector<NoteBend> parsed;
        for (auto item : bends)
        {
            auto d = nb::cast<nb::dict>(item);
            NoteBend nbd;
            nbd.pitch = nb::cast<int>(d["pitch"]);
            nbd.startSample = (long long)std::llround(nb::cast<double>(d["start"]) * mySampleRate);
            for (auto pt : nb::cast<nb::list>(d["points"]))
            {
                auto pr = nb::cast<nb::list>(pt);
                nbd.points.emplace_back(nb::cast<double>(pr[0]), nb::cast<double>(pr[1]));
            }
            parsed.push_back(std::move(nbd));
        }
        // A compiled poly processor checks the 'bend' parameter now; an uncompiled one at its compile.
        if (!parsed.empty())
        {
            if (auto* poly = voicePoly("setNoteBends"))
            {
                requireVoiceParam(poly, m_bendParam, "setNoteBends", kNoteBendsNoOp);
            }
        }
        m_noteBends = std::move(parsed);
        m_activeBend.clear();
        m_bendEnabled = !m_noteBends.empty();
        m_bendEverSet = m_bendEverSet || m_bendEnabled;   // aifi: reset() clears voice bend params only on engines that ever bent (a bendless voice has no 'bend' slider — writing it logs errors)
    }

    void clearNoteBends()
    {
        m_noteBends.clear();
        m_activeBend.clear();
        m_bendEnabled = false;
    }

    // piecewise-linear interpolation of a bend curve at t seconds from onset (clamped).
    double bendValueAt(const NoteBend& nbd, double t) const
    {
        const auto& p = nbd.points;
        if (p.empty()) return 0.0;
        if (t <= p.front().first) return p.front().second;
        if (t >= p.back().first) return p.back().second;
        for (size_t k = 1; k < p.size(); ++k)
        {
            if (t <= p[k].first)
            {
                double t0 = p[k - 1].first, s0 = p[k - 1].second;
                double t1 = p[k].first, s1 = p[k].second;
                double a = (t1 > t0) ? (t - t0) / (t1 - t0) : 0.0;
                return s0 + (s1 - s0) * a;
            }
        }
        return p.back().second;
    }

    // at key-on: match this note to its bend curve (nearest unused same-pitch within a
    // 50 ms onset tolerance) and set the onset bend; a non-matching note resets bend to 0.
    void applyNoteBend(MapUI* voice, int pitch, long long sample)
    {
        if (!m_bendEnabled || voice == nullptr)
            return;
        NoteBend* match = nullptr;
        long long best = -1;
        const long long tol = (long long)(mySampleRate * 0.05);
        for (auto& nbd : m_noteBends)
        {
            if (nbd.used || nbd.pitch != pitch)
                continue;
            long long d = nbd.startSample - sample;
            if (d < 0) d = -d;
            if (d <= tol && (best < 0 || d < best)) { best = d; match = &nbd; }
        }
        if (match == nullptr)
        {
            voice->setParamValue(m_bendParam, FAUSTFLOAT(0.0));   // reset a reused voice
            m_activeBend.erase(voice);
            return;
        }
        match->used = true;
        voice->setParamValue(m_bendParam, FAUSTFLOAT(bendValueAt(*match, 0.0)));
        m_activeBend[voice] = ActiveBend{match, sample};
    }

    // control-rate update of every active bend voice (called from processBlock alongside
    // the note-expression envelope update).
    void updateNoteBend(long long sample)
    {
        if (!m_bendEnabled || m_activeBend.empty())
            return;
        for (auto& kv : m_activeBend)
        {
            double t = double(sample - kv.second.startSample) / mySampleRate;
            if (t < 0.0) t = 0.0;
            kv.first->setParamValue(m_bendParam, FAUSTFLOAT(bendValueAt(*kv.second.bend, t)));
        }
    }

    // The aifi fork's pickle fields, under the pickle state's one `aifi_ext` key with a version
    // of their own, so the state keeps upstream's pickle version: vel_power,
    // expose_poly_params, the velocity couplings, the per-note expression, and the bends.
    static constexpr int kAifiExtVersion = 1;

    nb::dict getAifiExtState()
    {
        nb::dict ext;
        ext["version"] = kAifiExtVersion;
        ext["vel_power"] = m_velPower;
        ext["expose_poly_params"] = m_exposePolyParams;
        nb::list couplings;
        for (const auto& c : m_velCouplings)
        {
            nb::dict d;
            d["parameter"] = c.fPath;
            d["lo"] = c.fLo;
            d["hi"] = c.fHi;
            d["curve"] = c.fCurve;
            couplings.append(d);
        }
        ext["vel_couplings"] = couplings;
        nb::dict expr;
        expr["parameter"] = m_noteExprEnabled ? m_noteExprParam : std::string();
        expr["lo"] = m_noteExprLo;
        expr["hi"] = m_noteExprHi;
        expr["curve"] = m_noteExprCurve;
        expr["settle"] = m_noteExprSettle;
        expr["tau"] = m_noteExprTau;
        ext["note_expression"] = expr;
        nb::list bends;
        for (const auto& nbd : m_noteBends)
        {
            nb::dict d;
            d["pitch"] = nbd.pitch;
            d["start"] = double(nbd.startSample) / mySampleRate;
            nb::list points;
            for (const auto& [t, semis] : nbd.points)
            {
                nb::list point;
                point.append(t);
                point.append(semis);
                points.append(point);
            }
            d["points"] = points;
            bends.append(d);
        }
        ext["note_bends"] = bends;
        return ext;
    }

    // Restores what getAifiExtState saved, ahead of the compile that applies and checks it.
    void setAifiExtState(nb::dict ext)
    {
        const int version = nb::cast<int>(ext["version"]);
        if (version != kAifiExtVersion)
        {
            throw std::runtime_error("FaustProcessor: the pickle's aifi_ext is version " +
                                     std::to_string(version) + ", and this build reads version " +
                                     std::to_string(kAifiExtVersion) + ".");
        }
        setVelPower(nb::cast<double>(ext["vel_power"]));
        setExposePolyParams(nb::cast<bool>(ext["expose_poly_params"]));
        m_velCouplings.clear();
        for (auto item : nb::cast<nb::list>(ext["vel_couplings"]))
        {
            auto d = nb::cast<nb::dict>(item);
            m_velCouplings.push_back(dsp_voice::VelCoupling{
                nb::cast<std::string>(d["parameter"]), nb::cast<double>(d["lo"]),
                nb::cast<double>(d["hi"]), nb::cast<double>(d["curve"])});
        }
        auto expr = nb::cast<nb::dict>(ext["note_expression"]);
        setNoteExpression(nb::cast<std::string>(expr["parameter"]), nb::cast<double>(expr["lo"]),
                          nb::cast<double>(expr["hi"]), nb::cast<double>(expr["curve"]),
                          nb::cast<double>(expr["settle"]), nb::cast<double>(expr["tau"]));
        setNoteBends(nb::cast<nb::list>(ext["note_bends"]));
    }

    nb::dict getPickleState()
    {
        nb::dict state;
        state["pickle_version"] = DawDreamerPickle::getVersion();
        state["unique_name"] = getUniqueName();
        state["sample_rate"] = mySampleRate;
        state["faust_code"] = m_code;
        state["auto_import"] = m_autoImport;

        // Convert library paths vector to list
        nb::list lib_paths;
        for (const auto& path : m_faustLibrariesPaths)
            lib_paths.append(path);
        state["library_paths"] = lib_paths;

        // Convert asset paths vector to list
        nb::list asset_paths;
        for (const auto& path : m_faustAssetsPaths)
            asset_paths.append(path);
        state["asset_paths"] = asset_paths;

        // Convert compile flags vector to list
        nb::list compile_flags;
        for (const auto& flag : m_compileFlags)
            compile_flags.append(flag);
        state["compile_flags"] = compile_flags;

        state["num_voices"] = m_nvoices;
        state["group_voices"] = m_groupVoices;
        state["dynamic_voices"] = m_dynamicVoices;
        state["llvm_opt_level"] = m_llvmOptLevel;
        state["aifi_ext"] = getAifiExtState();

        // Soundfiles
        nb::dict soundfiles;
        for (const auto& [name, buffers] : m_SoundfileMap)
        {
            nb::list buffer_list;
            for (auto& buffer : buffers)
            {
                // Need to make a non-const copy for bufferToPyArray
                juce::AudioSampleBuffer buf_copy(buffer);
                buffer_list.append(bufferToPyArray(buf_copy));
            }
            soundfiles[name.c_str()] = buffer_list;
        }
        state["soundfiles"] = soundfiles;

        // Parameters
        nb::dict params;
        for (auto* parameter : getParameters())
        {
            std::string name = parameter->getName(DAW_PARAMETER_MAX_NAME_LENGTH).toStdString();
            if (!name.empty())
            {
                // Cast to AutomateParameterFloat to access automation value
                auto* autoParam = (AutomateParameterFloat*)parameter;
                auto automation = autoParam->getAutomation();
                if (!automation.empty())
                {
                    params[name.c_str()] = automation[0];
                }
                else
                {
                    params[name.c_str()] = parameter->getValue();
                }
            }
        }
        state["parameters"] = params;

        // Serialize MIDI buffers using shared helper
        state["midi_qn"] = MidiSerialization::serializeMidiBuffer(myMidiBufferQN);
        state["midi_sec"] = MidiSerialization::serializeMidiBuffer(myMidiBufferSec);

        // Serialize compiled LLVM bitcode to avoid recompilation on unpickle.
        // Only supported for mono (non-polyphonic) factories.
        // Polyphonic factories fall back to recompilation from source.
        if (m_factory)
        {
            state["bitcode"] = writeDSPFactoryToBitcode(m_factory);
        }

        return state;
    }

    void setPickleState(nb::dict state)
    {
        // Check pickle version
        if (state.contains("pickle_version"))
        {
            int version = nb::cast<int>(state["pickle_version"]);
            if (!DawDreamerPickle::isCompatibleVersion(version))
            {
                throw std::runtime_error(DawDreamerPickle::getVersionErrorMessage(version));
            }
        }

        std::string name = nb::cast<std::string>(state["unique_name"]);
        double sample_rate = nb::cast<double>(state["sample_rate"]);
        int buffer_size = 512; // Default, will be updated by prepareToPlay

        // Use placement new to construct the object in-place
        new (this) FaustProcessor(name, sample_rate, buffer_size);

        // Set Faust code and configuration
        m_code = nb::cast<std::string>(state["faust_code"]);
        m_autoImport = nb::cast<std::string>(state["auto_import"]);

        // Library paths
        if (state.contains("library_paths"))
        {
            nb::list lib_paths = nb::cast<nb::list>(state["library_paths"]);
            m_faustLibrariesPaths.clear();
            for (nb::handle path : lib_paths)
                m_faustLibrariesPaths.push_back(nb::cast<std::string>(path));
        }

        // Asset paths
        if (state.contains("asset_paths"))
        {
            nb::list asset_paths = nb::cast<nb::list>(state["asset_paths"]);
            m_faustAssetsPaths.clear();
            for (nb::handle path : asset_paths)
                m_faustAssetsPaths.push_back(nb::cast<std::string>(path));
        }

        // Compile flags
        if (state.contains("compile_flags"))
        {
            nb::list compile_flags = nb::cast<nb::list>(state["compile_flags"]);
            std::vector<std::string> flags;
            for (nb::handle flag : compile_flags)
                flags.push_back(nb::cast<std::string>(flag));
            setCompileFlags(flags);
        }

        m_nvoices = nb::cast<int>(state["num_voices"]);
        m_groupVoices = nb::cast<bool>(state["group_voices"]);
        m_dynamicVoices = nb::cast<bool>(state["dynamic_voices"]);
        m_llvmOptLevel = nb::cast<int>(state["llvm_opt_level"]);
        // An upstream pickle carries no aifi_ext and restores the stock defaults.
        if (state.contains("aifi_ext"))
            setAifiExtState(nb::cast<nb::dict>(state["aifi_ext"]));

        // Restore from compiled LLVM bitcode if available (fast path),
        // otherwise fall back to full recompilation from source (slow path).
        if (state.contains("bitcode"))
        {
            std::string bitcode = nb::cast<std::string>(state["bitcode"]);
            std::string error_msg;
            m_factory = readDSPFactoryFromBitcode(bitcode, getTarget(), error_msg, m_llvmOptLevel);
            if (!m_factory)
            {
                throw std::runtime_error(
                    "FaustProcessor::setPickleState(): Failed to restore factory "
                    "from bitcode: " +
                    error_msg);
            }
            initFromFactory();
        }
        else if (!m_code.empty())
        {
            compile();
        }

        // Restore soundfiles
        if (state.contains("soundfiles"))
        {
            setSoundfiles(nb::cast<nb::dict>(state["soundfiles"]));
        }

        // Restore parameter values
        if (state.contains("parameters"))
        {
            nb::dict params = nb::cast<nb::dict>(state["parameters"]);
            for (auto item : params)
            {
                std::string param_name = nb::cast<std::string>(item.first);
                float param_value = nb::cast<float>(item.second);
                setAutomationVal(param_name.c_str(), param_value);
            }
        }

        // Restore MIDI buffers using shared helper
        if (state.contains("midi_qn"))
        {
            nb::bytes midi_qn_data = nb::cast<nb::bytes>(state["midi_qn"]);
            MidiSerialization::deserializeMidiBuffer(myMidiBufferQN, midi_qn_data);
        }

        if (state.contains("midi_sec"))
        {
            nb::bytes midi_sec_data = nb::cast<nb::bytes>(state["midi_sec"]);
            MidiSerialization::deserializeMidiBuffer(myMidiBufferSec, midi_sec_data);
        }
    }

    void setFaustLibrariesPath(std::string faustLibrariesPath)
    {
        m_faustLibrariesPaths.clear();
        m_faustLibrariesPaths.push_back(faustLibrariesPath);
    }

    void setFaustLibrariesPaths(std::vector<std::string> faustLibrariesPaths)
    {
        m_faustLibrariesPaths.clear();
        m_faustLibrariesPaths = faustLibrariesPaths;
    }

    std::string getFaustLibrariesPath()
    {
        if (!m_faustLibrariesPaths.empty())
        {
            return m_faustLibrariesPaths.at(0);
        }
        return "";
    }

    std::vector<std::string> getFaustLibrariesPaths() { return m_faustLibrariesPaths; }

    void setFaustAssetsPath(std::string faustAssetsPath)
    {
        m_faustAssetsPaths.clear();
        m_faustAssetsPaths.push_back(faustAssetsPath);
    }

    void setFaustAssetsPaths(std::vector<std::string> faustAssetsPath)
    {
        m_faustAssetsPaths.clear();
        m_faustAssetsPaths = faustAssetsPath;
    }

    std::string getFaustAssetsPath()
    {
        if (!m_faustAssetsPaths.empty())
        {
            return m_faustAssetsPaths.at(0);
        }
        return "";
    }

    std::vector<std::string> getFaustAssetsPaths() { return m_faustAssetsPaths; }

    void setCompileFlags(std::vector<std::string> compileFlags)
    {
        refuseDoubleFlag(compileFlags, "compile_flags");
        m_compileFlags = compileFlags;
    }

    // Throws, naming `where`, on -double or --double-precision-floats.
    static void refuseDoubleFlag(const std::vector<std::string>& flags, const char* where);

    std::vector<std::string> getCompileFlags() { return m_compileFlags; }

    void setLLVMOpt(int optLevel)
    {
        if (m_llvmOptLevel != optLevel)
        {
            m_compileState = kNotCompiled;
        }
        m_llvmOptLevel = optLevel;
    }

    int getLLVMOpt() { return m_llvmOptLevel; }

    std::map<std::string, std::vector<juce::AudioSampleBuffer>> m_SoundfileMap;

    void saveMIDI(std::string& savePath);

  private:
    double mySampleRate;

    enum CompileState
    {
        kNotCompiled,
        kMono,
        kPoly,
        kSignalMono,
        kSignalPoly
    };

    CompileState m_compileState = kNotCompiled;

  protected:
    llvm_dsp_factory* m_factory = nullptr;
    llvm_dsp_poly_factory* m_poly_factory = nullptr;

    dsp* m_dsp = nullptr;
    dsp_poly* m_dsp_poly = nullptr;

    APIUI* m_ui = nullptr;
    MySoundUI* m_soundUI = nullptr;

    rt_midi m_midi_handler;

    int m_numInputChannels = 0;
    int m_numOutputChannels = 0;

    double m_velPower = 1.0;
    bool m_exposePolyParams = false;

    void applyVelPower();

    std::vector<dsp_voice::VelCoupling> m_velCouplings;

    void applyVelCouplings();

    // The mydsp_poly behind m_dsp_poly, unwrapping the dsp_poly_effect the factory path
    // builds; nullptr before a poly compile. Throws on any other shape, naming `caller`.
    mydsp_poly* voicePoly(const char* caller);

    // Throws, naming `caller`, `param`, and `consequence`, unless voice 0 of `poly` has a
    // parameter `param` matches by full path, shortname, or label.
    void requireVoiceParam(mydsp_poly* poly, const std::string& param, const char* caller,
                           const char* consequence);

    // At each poly compile: the per-note expression's parameter and, with bends set, the
    // 'bend' parameter must be voice parameters.
    void requireNoteTargets();

    static constexpr const char* kNoteExprNoOp =
        "the per-note expression would silently no-op. Fix the parameter name or call "
        "clear_note_expression().";
    static constexpr const char* kNoteBendsNoOp =
        "the bends would silently no-op. Give the voice a 'bend' slider or call "
        "clear_note_bends().";

    std::string m_autoImport;
    std::string m_code;
    std::vector<std::string> m_faustLibrariesPaths;
    std::vector<std::string> m_faustAssetsPaths;
    std::vector<std::string> m_compileFlags;

    int m_nvoices = 0;
    bool m_dynamicVoices = true;
    bool m_groupVoices = true;
    int m_llvmOptLevel = -1;

    // Per-note expression (Tier-A, WS16). Default-off ⇒ stock-identical render path.
    bool m_noteExprEnabled = false;
    bool m_noteExprDynamic = false;     // tau>0 && settle!=1 -> modulate over each note
    std::string m_noteExprParam;
    double m_noteExprLo = 0.0;
    double m_noteExprHi = 1.0;
    double m_noteExprCurve = 1.0;
    double m_noteExprSettle = 1.0;      // asymptote multiplier (<1 decay, >1 swell)
    double m_noteExprTau = 0.0;         // envelope time constant (seconds); <=0 = static
    std::unordered_map<MapUI*, NoteExprState> m_activeExpr;   // active voices (<= num_voices)

    // Per-note pitch bend (WS18 / ADR 0031 R3). Default-off ⇒ byte-identical render path.
    bool m_bendEnabled = false;
    bool m_bendEverSet = false;   // aifi (2026-07-17): true once set_note_bends ever armed this engine — gates reset()'s per-voice bend-param zeroing
    std::string m_bendParam = "bend";
    std::vector<NoteBend> m_noteBends;
    std::unordered_map<MapUI*, ActiveBend> m_activeBend;

    MidiBuffer myMidiBufferQN;
    MidiBuffer myMidiBufferSec;

    MidiMessageSequence myRecordedMidiSequence; // for fetching by user later.

    MidiMessage myMidiMessageQN;
    MidiMessage myMidiMessageSec;

    int myMidiMessagePositionQN = -1;
    int myMidiMessagePositionSec = -1;

    MidiBufferCursor myMidiIteratorQN;
    MidiBufferCursor myMidiIteratorSec;

    bool myIsMessageBetweenQN = false;
    bool myIsMessageBetweenSec = false;

    bool myMidiEventsDoRemainQN = false;
    bool myMidiEventsDoRemainSec = false;

    // Scratch for the BLOCK-BETWEEN-MIDI-EVENTS render (see processBlock). These were one sample
    // wide, because processBlock called m_dsp_poly->compute(1, ...) per sample. That is what broke
    // the note RELEASE: Faust's poly engine frees a released voice when its level drops below
    // VOICE_STOP_LEVEL (-90 dB), and it computes that level as
    //     sqrt(sumSquares / (count * numOutputs))
    // -- so with count == 1 it is not an RMS at all, it is the value of ONE SAMPLE. A releasing
    // voice was therefore killed the first time its waveform passed near zero.
    juce::AudioSampleBuffer chunkInBuffer;
    juce::AudioSampleBuffer chunkOutBuffer;

    std::map<int, int> m_map_juceIndex_to_faustIndex;
    std::map<int, std::string> m_map_juceIndex_to_parAddress;

    TMutex guiUpdateMutex;

    // public libfaust API
  public:
    // The LLVM machine target every compile, bitcode read, and machine-code write and read
    // of this processor uses.
    std::string getTarget();

    bool compileSignals(std::vector<SigWrapper>& wrappers);
    bool compileSignals(std::vector<SigWrapper>& wrappers, const std::vector<std::string>& in_argv);

    bool compileBox(BoxWrapper& box);
    bool compileBox(BoxWrapper& box, const std::vector<std::string>& in_argv);
};

inline void create_bindings_for_faust_processor(nb::module_& m)
{
    using arg = nb::arg;
    using kw_only = nb::kw_only;

    auto returnPolicy = nb::rv_policy::take_ownership;

    // todo: for consistency, lookup these descriptions from source.cpp
    auto add_midi_description =
        "Add a single MIDI note whose note and velocity are integers between 0 "
        "and 127. By default, when `beats` is False, the start time and duration "
        "are measured in seconds, otherwise beats.";
    auto load_midi_description =
        "Load MIDI from a file. If `all_events` is True, then all events (not "
        "just Note On/Off) will be loaded. By default, when `beats` is False, "
        "notes will be converted to absolute times and will not be affected by "
        "the Render Engine's BPM. By default, `clear_previous` is True.";
    auto save_midi_description =
        "After rendering, you can save the MIDI to a file using absolute times "
        "(SMPTE format).";

    nb::class_<FaustProcessor, ProcessorBase> faustProcessor(m, "FaustProcessor");

    faustProcessor
        .def("set_dsp", &FaustProcessor::setDSPFile, arg("filepath"),
             "Set the FAUST box process with a file.")
        .def("set_dsp_string", &FaustProcessor::setDSPString, arg("faust_code"),
             "Set the FAUST box process with a string containing FAUST code.")
        .def("compile", &FaustProcessor::compile, nb::call_guard<nb::gil_scoped_release>(),
             "Compile the FAUST object. You must have already set a dsp file "
             "path or dsp string.")
        .def("compile_from_bitcode", &FaustProcessor::compileFromBitcode, arg("bitcode"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Restore a compiled FAUST object from LLVM bitcode, avoiding "
             "recompilation from source. Bitcode can be obtained from the "
             "processor's pickle state dict.")
        .def("write_machine_code", &FaustProcessor::writeMachineCode, arg("path"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Write the compiled factory to native object code (poly: "
             "<path>_machine_process.o, <path>_machine_effect.o when the voice has an "
             "effect, and <path>_machine_poly.txt naming which). Reloading it "
             "skips LLVM codegen entirely, so renders are byte-identical across "
             "processes. Raises when a file cannot be written.")
        .def("compile_from_machine_code", &FaustProcessor::compileFromMachineCode,
             arg("path"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Restore a factory from object code written by write_machine_code "
             "(no recompile, no codegen). Set num_voices BEFORE calling so the "
             "poly/mono path matches the saved factory; the machine target must "
             "match the writing machine. A poly restore raises when the marker is "
             "missing or the effect file it names is missing.")
        .def_prop_rw("auto_import", &FaustProcessor::getAutoImport, &FaustProcessor::setAutoImport,
                     "The auto import string. Default is `import(\"stdfaust.lib\");`")
        .def("get_parameters_description", &FaustProcessor::getPluginParametersDescription,
             "Get a list of dictionaries describing the parameters of the most "
             "recently compiled FAUST code.")
        .def("get_parameter", &FaustProcessor::getParamWithIndex, arg("param_index"))
        .def("get_parameter", &FaustProcessor::getParamWithPath, arg("parameter_path"))
        .def("set_parameter", &FaustProcessor::setParamWithIndex, arg("parameter_index"),
             arg("value"))
        .def("set_parameter", &FaustProcessor::setAutomationVal, arg("parameter_path"),
             arg("value"))
        .def_prop_ro("compiled", &FaustProcessor::isCompiled,
                     "Did the most recent DSP code compile?")
        .def_prop_ro("code", &FaustProcessor::code,
                     "Get the most recently compiled Faust DSP code.")
        .def_prop_ro("target", &FaustProcessor::getTarget,
                     "The LLVM machine target this processor compiles for, and writes and "
                     "reads machine code with. Machine code is valid only on its target.")
        .def_prop_rw("num_voices", &FaustProcessor::getNumVoices, &FaustProcessor::setNumVoices,
                     "The number of voices for polyphony. Set to zero to "
                     "disable polyphony. One or more enables polyphony.")
        .def_prop_rw("group_voices", &FaustProcessor::getGroupVoices,
                     &FaustProcessor::setGroupVoices,
                     "If grouped, all polyphonic voices will share the same parameters. "
                     "This parameter only matters if polyphony is enabled.")
        .def_prop_rw("dynamic_voices", &FaustProcessor::getDynamicVoices,
                     &FaustProcessor::setDynamicVoices,
                     "If enabled (default), voices are dynamically enabled and "
                     "disabled to save computation. This parameter only matters "
                     "if polyphony is enabled.")
        .def_prop_rw("expose_poly_params", &FaustProcessor::getExposePolyParams,
                     &FaustProcessor::setExposePolyParams,
                     "Expose the reserved per-voice polyphony parameters (freq/"
                     "note/gain/gate/vel/velocity) in the parameter tree instead "
                     "of hiding them - MPE-style per-voice introspection and "
                     "control. Default False (the stock layout, byte-identical). "
                     "Takes effect at the next compile, like num_voices.")
        .def_prop_rw("vel_power", &FaustProcessor::getVelPower,
                     &FaustProcessor::setVelPower,
                     "MIDI velocity -> gain exponent for polyphonic '/gain' voices: "
                     "gain = (velocity/127)^p. 1.0 (default) is faust's stock linear "
                     "mapping (~18 dB across the MIDI range); 2.0 matches acoustic "
                     "dynamics (~36 dB, the DLS convention). A '/vel' or '/velocity' "
                     "slider keeps receiving raw velocity regardless.")
        .def("set_vel_coupling", &FaustProcessor::setVelCoupling, arg("parameter"),
             arg("lo"), arg("hi"), arg("curve") = 1.0,
             "Couple MIDI velocity to a voice parameter at every key-on: "
             "`parameter` is set to lo + (hi - lo) * (velocity/127)^curve inside "
             "the Faust voice allocator, so legato transitions and stolen-voice "
             "restarts are covered. Call once per parameter to couple several. "
             "Polyphonic only; validated LOUD against the voice parameter maps "
             "when applied.")
        .def("clear_vel_couplings", &FaustProcessor::clearVelCouplings,
             "Remove every velocity->parameter coupling set by set_vel_coupling().")
        .def_prop_rw("faust_libraries_path", &FaustProcessor::getFaustLibrariesPath,
                     &FaustProcessor::setFaustLibrariesPath,
                     "Absolute path to directory containing your custom "
                     "\".lib\" files containing Faust code.")
        .def_prop_rw("faust_libraries_paths", &FaustProcessor::getFaustLibrariesPaths,
                     &FaustProcessor::setFaustLibrariesPaths,
                     "List of absolute paths to directories containing your custom "
                     "\".lib\" files containing Faust code.")
        .def_prop_rw("faust_assets_path", &FaustProcessor::getFaustAssetsPath,
                     &FaustProcessor::setFaustAssetsPath,
                     "Absolute path to directory containing audio files to be "
                     "used by Faust.")
        .def_prop_rw("faust_assets_paths", &FaustProcessor::getFaustAssetsPaths,
                     &FaustProcessor::setFaustAssetsPaths,
                     "List of absolute paths to directories containing audio files to be "
                     "used by Faust.")
        .def_prop_rw("compile_flags", &FaustProcessor::getCompileFlags,
                     &FaustProcessor::setCompileFlags,
                     "List of compilation flags. -double raises: FaustProcessor computes "
                     "every DSP on float buffers.")
        .def_prop_rw("opt_level", &FaustProcessor::getLLVMOpt, &FaustProcessor::setLLVMOpt,
                     "LLVM IR to IR optimization level (from -1 to 4, -1 means 'maximum "
                     "possible value' * since the maximum value may change with new LLVM "
                     "versions)")
        .def_prop_ro("n_midi_events", &FaustProcessor::getNumMidiEvents,
                     "The number of MIDI events stored in the buffer. \
		Note that note-ons and note-offs are counted separately.")
        .def("load_midi", &FaustProcessor::loadMidi, arg("filepath"), kw_only(),
             arg("clear_previous") = true, arg("beats") = false, arg("all_events") = true,
             load_midi_description)
        .def("clear_midi", &FaustProcessor::clearMidi, "Remove all MIDI notes.")
        .def("add_midi_note", &FaustProcessor::addMidiNote, arg("note"), arg("velocity"),
             arg("start_time"), arg("duration"), kw_only(), arg("beats") = false,
             add_midi_description)
        .def("set_note_expression", &FaustProcessor::setNoteExpression, arg("parameter"),
             kw_only(), arg("lo") = 0.0, arg("hi") = 1.0, arg("curve") = 1.0,
             arg("settle") = 1.0, arg("tau") = 0.0,
             "Per-note expression (Tier-A). At every note-on, set the named per-voice "
             "parameter (matched by path, shortname, or label) to a base value "
             "lo + (hi - lo) * (velocity/127)**curve, written directly to the voice that "
             "starts the note -- deterministic, genuinely per-voice expression (e.g. "
             "louder notes brighter) an offline render otherwise cannot do. With settle!=1 "
             "and tau>0 the value also varies over each note's life: "
             "base * (settle + (1 - settle) * exp(-age_seconds/tau)) -- settle<1 decays "
             "(bright onset, mellows), settle>1 swells. settle==1 or tau<=0 is static. "
             "Pass an empty parameter name, or call clear_note_expression(), to disable.")
        .def("clear_note_expression", &FaustProcessor::clearNoteExpression,
             "Disable per-note expression previously set by set_note_expression().")
        .def("set_note_bends", &FaustProcessor::setNoteBends, arg("bends"),
             "Per-note pitch bend (WS18). `bends` is a list of {'pitch': int, 'start': "
             "seconds, 'points': [[t_seconds_from_onset, semitones], ...]}. At each note-on "
             "the curve is matched to the starting note by (pitch, onset) and written to that "
             "voice's 'bend' param at control rate (piecewise-linear, clamped); notes without "
             "an entry set bend=0. The voice DSP must expose a 'bend' hslider (freq*2^(bend/12)). "
             "Per-render: re-set each render. Pass [] or call clear_note_bends() to disable.")
        .def("clear_note_bends", &FaustProcessor::clearNoteBends,
             "Disable per-note pitch bend previously set by set_note_bends().")
        .def("save_midi", &FaustProcessor::saveMIDI, arg("filepath"), save_midi_description)
        .def("set_soundfiles", &FaustProcessor::setSoundfiles, arg("soundfile_dict"),
             "Set the audio data that the FaustProcessor can use with the "
             "`soundfile` primitive.")

        .def("compile_signals",
             nb::overload_cast<std::vector<SigWrapper>&>(&FaustProcessor::compileSignals),
             arg("signals"), nb::call_guard<nb::gil_scoped_release>(), returnPolicy)
        .def("compile_signals",
             nb::overload_cast<std::vector<SigWrapper>&, const std::vector<std::string>&>(
                 &FaustProcessor::compileSignals),
             arg("signals"), arg("argv"), nb::call_guard<nb::gil_scoped_release>(), returnPolicy)
        .def("compile_box", nb::overload_cast<BoxWrapper&>(&FaustProcessor::compileBox), arg("box"),
             nb::call_guard<nb::gil_scoped_release>(), returnPolicy)
        .def("compile_box",
             nb::overload_cast<BoxWrapper&, const std::vector<std::string>&>(
                 &FaustProcessor::compileBox),
             arg("box"), arg("argv"), nb::call_guard<nb::gil_scoped_release>(), returnPolicy)

        .def("__getstate__", &FaustProcessor::getPickleState)
        .def("__setstate__", &FaustProcessor::setPickleState)

        .doc() = "A Faust Processor can compile and execute FAUST code. See "
                 "https://faust.grame.fr for more information.";
}

#endif
