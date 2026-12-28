#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

namespace {
struct Spec { const char* id; const char* name; float lo, hi, def; const char* unit; };
const Spec specs[] = {
  {"mix","Mix",0,100,25,"%"},           {"decay","Decay",0.6f,3.0f,1.3f,"s"},
  {"size","Room Size",0.6f,1.4f,1,"x"}, {"predelay","Pre-Delay",0,200,0,"ms"},
  {"distance","Mic Distance",1,12,4,"m"}, {"spread","Mic Spread",0.1f,4,1.5f,"m"},
  {"height","Mic Height",1,6,2.7f,"m"},  {"source","Source L/R",-4,4,0,"m"},
  {"lowcut","Low Cut",20,600,80,"Hz"},  {"highcut","High Cut",2000,20000,12000,"Hz"},
  {"output","Output",-24,12,0,"dB"} };

juce::AudioProcessorValueTreeState::ParameterLayout layout() {
    juce::AudioProcessorValueTreeState::ParameterLayout l;
    for (auto& s : specs)
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{s.id, 1}, s.name,
              juce::NormalisableRange<float>(s.lo, s.hi, 0.01f), s.def,
              juce::AudioParameterFloatAttributes().withLabel(s.unit)));
    return l;
}

// Synthesises a stereo room response: image-source early reflections plus a 3-band diffuse tail.
juce::AudioBuffer<float> makeIR(double fs, float rt, float size, float dist, float spread, float height, float srcX) {
    const float W = 11.6f * size, L = 18.3f * size, H = 8.5f * size, c = 343.0f;
    const int len = int(fs * (rt * 1.15f + 0.1f));
    juce::AudioBuffer<float> ir(2, len);
    ir.clear();
    const float sx = juce::jlimit(0.5f, W - 0.5f, W * 0.5f + srcX), sy = 3.0f * size, sz = 1.4f;
    const float my = juce::jmin(sy + dist, L - 0.5f), mz = juce::jmin(height, H - 0.5f);
    const float direct = std::sqrt(juce::square(sx - W * 0.5f) + juce::square(my - sy) + juce::square(mz - sz));
    auto image = [](int n, float s, float room, int& bounces) {
        const bool odd = (n & 1) != 0;
        bounces = std::abs(n);
        return odd ? (n + 1) * room - s : n * room + s;
    };
    for (int ch = 0; ch < 2; ++ch) {
        auto* d = ir.getWritePointer(ch);
        const float mx = juce::jlimit(0.2f, W - 0.2f, W * 0.5f + (ch == 0 ? -0.5f : 0.5f) * spread);
        juce::Random jitter(1931);
        const int N = 6;
        for (int i = -N; i <= N; ++i) for (int j = -N; j <= N; ++j) for (int k = -N; k <= N; ++k) {
            const float j1 = jitter.nextFloat() - 0.5f;
            const int order = std::abs(i) + std::abs(j) + std::abs(k);
            if (order == 0 || order > N) continue;
            int a, b, e;
            const float x = image(i, sx, W, a), y = image(j, sy, L, b), z = image(k, sz, H, e);
            const float r = std::sqrt(juce::square(x - mx) + juce::square(y - my) + juce::square(z - mz));
            const float pos = float(fs) * juce::jmax(0.0f, (r - direct) / c + j1 * 0.0008f);
            const int p = int(pos);
            if (p + 1 >= len) continue;
            const float g = std::pow(0.8f, float(a + b + e)) * direct / r;
            d[p] += g * (1.0f - (pos - p));
            d[p + 1] += g * (pos - p);
        }
        juce::Random noise(2024 + ch);
        const float critical = 0.057f * std::sqrt(W * L * H / rt);
        const float level = dist / critical * std::sqrt(3.0f * 13.8f / float(fs * rt));
        const float kLo = 1.0f - std::exp(-juce::MathConstants<float>::twoPi * 250.0f / float(fs));
        const float kHi = 1.0f - std::exp(-juce::MathConstants<float>::twoPi * 4000.0f / float(fs));
        float lo = 0, mid = 0;
        for (int n = 0; n < len; ++n) {
            const float t = float(n / fs), w = noise.nextFloat() * 2.0f - 1.0f;
            lo += kLo * (w - lo);
            mid += kHi * (w - mid);
            auto env = [t](float T) { return std::exp(-6.91f * t / T); };
            const float fade = juce::jlimit(0.0f, 1.0f, (t - 0.015f) / 0.06f);
            d[n] += level * fade * (lo * env(rt * 1.15f) + (mid - lo) * env(rt) + (w - mid) * env(rt * 0.6f));
        }
    }
    return ir;
}
}

class RoomTwo : public juce::AudioProcessor, private juce::Timer {
public:
    RoomTwo() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo())
                                               .withOutput("Out", juce::AudioChannelSet::stereo())),
                state(*this, nullptr, "STATE", layout()) { startTimerHz(5); }
    ~RoomTwo() override { stopTimer(); }

    void prepareToPlay(double sr, int block) override {
        juce::dsp::ProcessSpec s{sr, juce::uint32(block), 2};
        { const juce::ScopedLock lock(irLock); rate = sr; last.clear(); }
        rebuild();
        conv.prepare(s); delay.prepare(s); low.prepare(s); high.prepare(s); gain.prepare(s); mixer.prepare(s);
        low.setType(juce::dsp::StateVariableTPTFilterType::highpass);
        high.setType(juce::dsp::StateVariableTPTFilterType::lowpass);
        gain.setRampDurationSeconds(0.05);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
            && (b.getMainInputChannelSet() == juce::AudioChannelSet::mono()
             || b.getMainInputChannelSet() == juce::AudioChannelSet::stereo());
    }
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        if (getTotalNumInputChannels() == 1) buffer.copyFrom(1, 0, buffer, 0, 0, buffer.getNumSamples());
        juce::dsp::AudioBlock<float> block(buffer);
        juce::dsp::ProcessContextReplacing<float> ctx(block);
        mixer.setWetMixProportion(get("mix") / 100.0f);
        mixer.pushDrySamples(block);
        conv.process(ctx);
        delay.setDelay(get("predelay") * 0.001f * float(getSampleRate()));
        delay.process(ctx);
        low.setCutoffFrequency(get("lowcut"));
        high.setCutoffFrequency(juce::jmin(get("highcut"), float(getSampleRate()) * 0.45f));
        low.process(ctx);
        high.process(ctx);
        mixer.mixWetSamples(block);
        gain.setGainDecibels(get("output"));
        gain.process(ctx);
    }
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Room Two"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& m) override {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary(*xml, m);
    }
    void setStateInformation(const void* data, int n) override {
        if (auto xml = getXmlFromBinary(data, n)) state.replaceState(juce::ValueTree::fromXml(*xml));
    }
    juce::AudioProcessorValueTreeState state;

private:
    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }
    void timerCallback() override { rebuild(); }
    void rebuild() {
        const juce::ScopedLock lock(irLock);
        if (rate <= 0) return;
        std::vector<float> now;
        for (auto* id : {"decay", "size", "distance", "spread", "height", "source"}) now.push_back(get(id));
        if (now == last) return;
        last = now;
        conv.loadImpulseResponse(makeIR(rate, now[0], now[1], now[2], now[3], now[4], now[5]), rate,
            juce::dsp::Convolution::Stereo::yes, juce::dsp::Convolution::Trim::no,
            juce::dsp::Convolution::Normalise::yes);
    }
    juce::CriticalSection irLock;
    double rate = 0;
    std::vector<float> last;
    juce::dsp::Convolution conv;
    juce::dsp::DelayLine<float, juce::dsp::DelayLineInterpolationTypes::Linear> delay{96000};
    juce::dsp::StateVariableTPTFilter<float> low, high;
    juce::dsp::Gain<float> gain;
    juce::dsp::DryWetMixer<float> mixer;
};

class Editor : public juce::AudioProcessorEditor {
public:
    explicit Editor(RoomTwo& p) : AudioProcessorEditor(p) {
        for (int i = 0; i < count; ++i) {
            auto& k = knobs[i];
            k.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 18);
            k.setTextValueSuffix(juce::String(" ") + specs[i].unit);
            names[i].setText(specs[i].name, juce::dontSendNotification);
            names[i].setJustificationType(juce::Justification::centred);
            addAndMakeVisible(k);
            addAndMakeVisible(names[i]);
            links[i] = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(p.state, specs[i].id, k);
        }
        setSize(660, 420);
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff2b2a27));
        g.setColour(juce::Colour(0xffe8dcc0));
        g.setFont(24.0f);
        g.drawText("ROOM TWO", getLocalBounds().removeFromTop(50), juce::Justification::centred);
    }
    void resized() override {
        for (int i = 0; i < count; ++i) {
            juce::Rectangle<int> cell(10 + (i % 4) * 160, 55 + (i / 4) * 120, 160, 115);
            names[i].setBounds(cell.removeFromTop(20));
            knobs[i].setBounds(cell);
        }
    }
private:
    static constexpr int count = 11;
    juce::Slider knobs[count];
    juce::Label names[count];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> links[count];
};

juce::AudioProcessorEditor* RoomTwo::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new RoomTwo(); }
