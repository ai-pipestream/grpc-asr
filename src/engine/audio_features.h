#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace asr::engine {

// How the centres of the mel filters are spaced, and whether each filter is
// scaled to unit area.
enum class MelFilters {
    // The HTK mel scale, filters of unit height: torchaudio's defaults.
    kHtk,
    // Slaney's scale (linear below 1 kHz, logarithmic above) with each
    // filter divided by half its width in hertz: librosa's defaults, which
    // CLAP was trained on.
    kSlaney,
};

// Settings of a log-mel spectrogram as torchaudio computes it
// (transforms.MelSpectrogram followed by AmplitudeToDB), which is what the
// audio models served here were trained on.
struct LogMelConfig {
    size_t sample_rate = 16000;
    size_t n_fft = 512;       // also the window length; must be a power of two
    size_t hop = 160;
    size_t n_mels = 64;
    double f_min = 0.0;
    double f_max = 8000.0;
    // AmplitudeToDB(top_db): values more than this below the loudest value
    // of the clip are raised to that floor. Unset: no such floor.
    std::optional<double> top_db = 120.0;
    MelFilters filters = MelFilters::kHtk;
};

// A log-mel spectrogram: n_mels rows of `frames` values each, in decibels.
struct LogMel {
    size_t n_mels = 0;
    size_t frames = 0;
    // Row-major: value(mel, frame) = data[mel * frames + frame].
    std::vector<float> data;

    float at(size_t mel, size_t frame) const { return data[mel * frames + frame]; }
};

// Computes log-mel spectrograms of mono PCM, matching torchaudio's defaults
// for everything LogMelConfig does not name: a periodic Hann window, a
// centered STFT with reflect padding, the power spectrum, triangular mel
// filters (LogMelConfig::filters), and 10 * log10(max(power, 1e-10)).
//
// This runs on the CPU, like Whisper's own mel front end: it is signal
// processing over a few thousand samples, not model inference.
class LogMelFrontend {
  public:
    // Throws std::invalid_argument on a configuration that cannot be
    // computed (n_fft not a power of two, no mel bands, f_max not above
    // f_min or above the Nyquist frequency).
    explicit LogMelFrontend(const LogMelConfig& config);

    // 1 + samples / hop frames. `pcm` must hold more than n_fft / 2
    // samples, the least a reflect-padded frame needs; fewer throws
    // std::invalid_argument.
    LogMel compute(std::span<const float> pcm) const;

    const LogMelConfig& config() const { return config_; }

    // Fewest samples compute() accepts.
    size_t min_samples() const { return config_.n_fft / 2 + 1; }

  private:
    LogMelConfig config_;
    std::vector<float> window_;
    // n_mels sparse triangles over the n_fft / 2 + 1 frequency bins.
    struct Filter {
        size_t first_bin = 0;
        std::vector<float> weights;
    };
    std::vector<Filter> filters_;
    // Bit-reversal order and twiddle factors of the n_fft-point FFT.
    std::vector<size_t> bit_reverse_;
    std::vector<float> cos_;
    std::vector<float> sin_;
};

// Settings of the filterbank features SpeechBrain's Fbank computes, which
// is what the speaker models served here were trained on.
struct FbankConfig {
    size_t sample_rate = 16000;
    // The window length and the transform size: 25 ms at 16 kHz. Any
    // length; it need not be a power of two.
    size_t n_fft = 400;
    size_t hop = 160;
    size_t n_mels = 80;
    double f_min = 0.0;
    double f_max = 8000.0;
    // Values more than this below the loudest value of the clip are raised
    // to that floor.
    double top_db = 80.0;
};

// Computes log filterbank features of mono PCM as SpeechBrain does
// (speechbrain.lobes.features.Fbank with its defaults): a periodic Hamming
// window, a centered STFT with zero padding, the power spectrum, triangular
// filters whose centres are evenly spaced on the HTK mel scale and whose
// half width on both sides is the distance to the centre below, and
// 10 * log10(max(energy, 1e-10)) floored top_db below the clip's loudest
// value. These differ from torchaudio's log-mel (LogMelFrontend) in the
// window, the padding and the shape of the filters.
//
// This runs on the CPU, like the other front ends.
class FbankFrontend {
  public:
    // Throws std::invalid_argument on a configuration that cannot be
    // computed.
    explicit FbankFrontend(const FbankConfig& config);

    // 1 + samples / hop frames. Throws std::invalid_argument on no samples.
    LogMel compute(std::span<const float> pcm) const;

    const FbankConfig& config() const { return config_; }

  private:
    // The first n_fft / 2 + 1 bins of the transform of `frame`, as power.
    void power_spectrum(std::span<const double> frame, std::span<double> power) const;

    FbankConfig config_;
    std::vector<double> window_;
    struct Filter {
        size_t first_bin = 0;
        std::vector<float> weights;
    };
    std::vector<Filter> filters_;
    // cos and sin of 2 * pi * k / n_fft.
    std::vector<double> cos_;
    std::vector<double> sin_;
};

}  // namespace asr::engine
