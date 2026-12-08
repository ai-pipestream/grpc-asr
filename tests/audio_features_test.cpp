// The log-mel front end against torchaudio: the golden values below are
// transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=512,
// hop_length=160, f_min=0, f_max=8000, n_mels=64) followed by
// AmplitudeToDB(top_db=120) from torchaudio 2.11.1, on the signal
// synthetic_signal() builds. Needs no model.

#include "engine/audio_features.h"

#include <cmath>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"

using asr::engine::FbankConfig;
using asr::engine::FbankFrontend;
using asr::engine::LogMel;
using asr::engine::LogMelConfig;
using asr::engine::LogMelFrontend;

namespace {

// Three seconds at 16 kHz: a 440 Hz tone, a rising chirp and a quiet high
// tone, computed in double precision and stored as float like the reference.
std::vector<float> synthetic_signal(size_t samples) {
    std::vector<float> signal(samples);
    for (size_t i = 0; i < samples; i++) {
        const double t = static_cast<double>(i) / 16000.0;
        const double two_pi = 2.0 * std::numbers::pi;
        signal[i] = static_cast<float>(0.5 * std::sin(two_pi * 440.0 * t) +
                                       0.25 * std::sin(two_pi * (1000.0 + 1500.0 * t) * t) +
                                       0.01 * std::sin(two_pi * 3777.0 * t + 1.0));
    }
    return signal;
}

template <typename Run>
bool throws_invalid_argument(Run&& run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void verify_against_torchaudio() {
    const LogMelFrontend frontend(LogMelConfig{});
    const LogMel mel = frontend.compute(synthetic_signal(48000));
    require(mel.n_mels == 64 && mel.frames == 301,
            "48000 samples give 64 by 301, got " + std::to_string(mel.n_mels) + " by " +
                std::to_string(mel.frames));
    require(mel.data.size() == mel.n_mels * mel.frames, "the spectrogram is dense");

    struct Golden {
        size_t mel;
        size_t frame;
        double value;
    };
    const Golden golden[] = {
        {0, 0, 16.408789},    {0, 1, 6.148779},     {5, 10, -40.848412}, {17, 50, -38.750778},
        {31, 100, -76.111191}, {40, 3, -85.073334},  {63, 0, -9.974185},  {63, 300, 4.009263},
        {20, 300, 8.278797},  {10, 150, 21.995239},
    };
    for (const Golden& g : golden) {
        const double got = mel.at(g.mel, g.frame);
        // Float32 FFTs of different libraries agree to a few thousandths of
        // a decibel except far below the peak, where the last bits of a
        // 512-point transform are all that is left of the value.
        const double tolerance = g.value < -60.0 ? 0.5 : 0.02;
        require(std::abs(got - g.value) <= tolerance,
                "mel(" + std::to_string(g.mel) + ", " + std::to_string(g.frame) + ") is " +
                    std::to_string(got) + ", torchaudio says " + std::to_string(g.value));
    }

    double lowest = mel.data[0];
    double highest = mel.data[0];
    double sum = 0.0;
    for (const float value : mel.data) {
        lowest = std::min<double>(lowest, value);
        highest = std::max<double>(highest, value);
        sum += value;
    }
    const double mean = sum / static_cast<double>(mel.data.size());
    require(std::abs(highest - 34.92667) <= 0.01, "peak is " + std::to_string(highest));
    // top_db: nothing is more than 120 dB below the peak.
    require(std::abs(lowest - (highest - 120.0)) <= 1e-3, "floor is " + std::to_string(lowest));
    require(std::abs(mean - -48.601128) <= 0.05, "mean is " + std::to_string(mean));
}

// The values are speechbrain.lobes.features.Fbank(n_mels=80) from
// SpeechBrain 1.1.2 on the same signal.
void verify_fbank_against_speechbrain() {
    const FbankFrontend frontend(FbankConfig{});
    const LogMel mel = frontend.compute(synthetic_signal(48000));
    require(mel.n_mels == 80 && mel.frames == 301,
            "48000 samples give 80 by 301, got " + std::to_string(mel.n_mels) + " by " +
                std::to_string(mel.frames));

    struct Golden {
        size_t mel;
        size_t frame;
        double value;
    };
    const Golden golden[] = {
        {0, 0, 3.257827},     {5, 1, -5.798615},    {22, 37, -36.786026}, {63, 299, -22.611919},
        {79, 300, -2.690321}, {79, 0, -18.729855},  {30, 150, -39.070686}, {11, 100, -46.844193},
        {0, 150, -46.844193}, {40, 200, -46.844193},
    };
    for (const Golden& g : golden) {
        const double got = mel.at(g.mel, g.frame);
        require(std::fabs(got - g.value) < 0.01,
                "filterbank (" + std::to_string(g.mel) + ", " + std::to_string(g.frame) + ") is " +
                    std::to_string(got) + ", SpeechBrain gives " + std::to_string(g.value));
    }
    // The whole spectrogram, so that a filter or a frame that is off
    // anywhere shows: the sum of SpeechBrain's 24080 values.
    double sum = 0.0;
    for (const float value : mel.data) {
        sum += value;
    }
    require(std::fabs(sum - -695808.55) < 25.0,
            "the filterbank values sum to " + std::to_string(sum) + ", SpeechBrain's to -695808.55");

    require(FbankFrontend(FbankConfig{}).compute(synthetic_signal(100)).frames == 1,
            "a clip shorter than a hop is one frame");
    require(throws_invalid_argument([&] { (void)frontend.compute({}); }), "no samples are refused");
    require(throws_invalid_argument([] { FbankFrontend(FbankConfig{.n_fft = 401}); }),
            "an odd n_fft is refused");
    require(throws_invalid_argument([] { FbankFrontend(FbankConfig{.f_max = 9000.0}); }),
            "f_max above the Nyquist frequency is refused");
}

void verify_frame_counts() {
    const LogMelFrontend frontend(LogMelConfig{});
    for (const size_t samples : {size_t{257}, size_t{2560}, size_t{14080}, size_t{161920}}) {
        const LogMel mel = frontend.compute(synthetic_signal(samples));
        require(mel.frames == 1 + samples / 160,
                std::to_string(samples) + " samples give " + std::to_string(mel.frames) +
                    " frames");
        for (const float value : mel.data) {
            require(std::isfinite(value), "every value is finite");
        }
    }
    // Digital silence is finite too: log of the floor, not of zero.
    const LogMel silence = frontend.compute(std::vector<float>(16000, 0.0f));
    for (const float value : silence.data) {
        require(value == -100.0f, "silence is the -100 dB floor, got " + std::to_string(value));
    }
}

void verify_rejections() {
    const LogMelFrontend frontend(LogMelConfig{});
    require(frontend.min_samples() == 257, "a reflect-padded frame needs 257 samples");
    require(throws_invalid_argument([&] { (void)frontend.compute(synthetic_signal(256)); }),
            "256 samples cannot be reflect padded");
    require(throws_invalid_argument([&] { (void)frontend.compute({}); }), "no samples");

    LogMelConfig odd;
    odd.n_fft = 500;
    require(throws_invalid_argument([&] { LogMelFrontend bad(odd); }),
            "n_fft must be a power of two");
    LogMelConfig above_nyquist;
    above_nyquist.f_max = 9000.0;
    require(throws_invalid_argument([&] { LogMelFrontend bad(above_nyquist); }),
            "f_max above the Nyquist frequency");
    LogMelConfig inverted;
    inverted.f_min = 4000.0;
    inverted.f_max = 4000.0;
    require(throws_invalid_argument([&] { LogMelFrontend bad(inverted); }),
            "f_max must be above f_min");
    LogMelConfig no_bands;
    no_bands.n_mels = 0;
    require(throws_invalid_argument([&] { LogMelFrontend bad(no_bands); }), "no mel bands");
}

}  // namespace

int main() {
    try {
        verify_against_torchaudio();
        verify_fbank_against_speechbrain();
        verify_frame_counts();
        verify_rejections();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("audio-features-test: ok");
    return 0;
}
