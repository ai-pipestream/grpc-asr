#include "engine/audio_features.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace asr::engine {

namespace {

// HTK mel scale, as torchaudio's mel_scale="htk".
double hz_to_mel(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double mel_to_hz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

// Slaney's mel scale, as librosa's default and transformers'
// mel_scale="slaney": 200/3 Hz a mel below 1 kHz, logarithmic above.
constexpr double kSlaneyHzPerMel = 200.0 / 3.0;
constexpr double kSlaneyLogStartHz = 1000.0;
constexpr double kSlaneyLogStartMel = kSlaneyLogStartHz / kSlaneyHzPerMel;
// 27 / ln(6.4) mels per natural-log unit of frequency.
const double kSlaneyLogStep = 27.0 / std::log(6.4);

double slaney_hz_to_mel(double hz) {
    return hz < kSlaneyLogStartHz
               ? hz / kSlaneyHzPerMel
               : kSlaneyLogStartMel + std::log(hz / kSlaneyLogStartHz) * kSlaneyLogStep;
}

double slaney_mel_to_hz(double mel) {
    return mel < kSlaneyLogStartMel
               ? mel * kSlaneyHzPerMel
               : kSlaneyLogStartHz * std::exp((mel - kSlaneyLogStartMel) / kSlaneyLogStep);
}

}  // namespace

LogMelFrontend::LogMelFrontend(const LogMelConfig& config) : config_(config) {
    const size_t n_fft = config_.n_fft;
    if (n_fft < 4 || !std::has_single_bit(n_fft)) {
        throw std::invalid_argument("log-mel front end: n_fft must be a power of two, got " +
                                    std::to_string(n_fft));
    }
    if (config_.hop == 0 || config_.n_mels == 0 || config_.sample_rate == 0) {
        throw std::invalid_argument("log-mel front end: hop, n_mels and sample_rate must be set");
    }
    const double nyquist = static_cast<double>(config_.sample_rate) / 2.0;
    if (!(config_.f_min >= 0.0) || !(config_.f_max > config_.f_min) || config_.f_max > nyquist) {
        throw std::invalid_argument("log-mel front end: need 0 <= f_min < f_max <= " +
                                    std::to_string(nyquist) + " Hz");
    }

    // torch.hann_window(n_fft, periodic=True)
    window_.resize(n_fft);
    for (size_t i = 0; i < n_fft; i++) {
        window_[i] = static_cast<float>(
            0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * static_cast<double>(i) /
                                 static_cast<double>(n_fft)));
    }

    // torchaudio.functional.melscale_fbanks(norm=None, mel_scale="htk"),
    // or the same triangles on Slaney's scale with norm="slaney".
    const bool slaney = config_.filters == MelFilters::kSlaney;
    const size_t n_freqs = n_fft / 2 + 1;
    const double mel_min = slaney ? slaney_hz_to_mel(config_.f_min) : hz_to_mel(config_.f_min);
    const double mel_max = slaney ? slaney_hz_to_mel(config_.f_max) : hz_to_mel(config_.f_max);
    std::vector<double> points(config_.n_mels + 2);
    for (size_t i = 0; i < points.size(); i++) {
        const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) /
                                         static_cast<double>(config_.n_mels + 1);
        points[i] = slaney ? slaney_mel_to_hz(mel) : mel_to_hz(mel);
    }
    filters_.resize(config_.n_mels);
    for (size_t m = 0; m < config_.n_mels; m++) {
        const double lower = points[m];
        const double center = points[m + 1];
        const double upper = points[m + 2];
        // Slaney's normalization: each filter has the same area.
        const double height = slaney ? 2.0 / (upper - lower) : 1.0;
        Filter& filter = filters_[m];
        bool started = false;
        for (size_t bin = 0; bin < n_freqs; bin++) {
            const double hz = nyquist * static_cast<double>(bin) / static_cast<double>(n_freqs - 1);
            const double rising = (hz - lower) / (center - lower);
            const double falling = (upper - hz) / (upper - center);
            const double weight = std::max(0.0, std::min(rising, falling));
            if (weight <= 0.0) {
                if (started) {
                    break;
                }
                continue;
            }
            if (!started) {
                filter.first_bin = bin;
                started = true;
            }
            filter.weights.push_back(static_cast<float>(weight * height));
        }
    }

    const size_t bits = static_cast<size_t>(std::countr_zero(n_fft));
    bit_reverse_.resize(n_fft);
    for (size_t i = 0; i < n_fft; i++) {
        size_t reversed = 0;
        for (size_t bit = 0; bit < bits; bit++) {
            reversed |= ((i >> bit) & 1U) << (bits - 1 - bit);
        }
        bit_reverse_[i] = reversed;
    }
    cos_.resize(n_fft / 2);
    sin_.resize(n_fft / 2);
    for (size_t i = 0; i < n_fft / 2; i++) {
        const double angle = -2.0 * std::numbers::pi * static_cast<double>(i) /
                             static_cast<double>(n_fft);
        cos_[i] = static_cast<float>(std::cos(angle));
        sin_[i] = static_cast<float>(std::sin(angle));
    }
}

LogMel LogMelFrontend::compute(std::span<const float> pcm) const {
    const size_t n_fft = config_.n_fft;
    const size_t half = n_fft / 2;
    if (pcm.size() <= half) {
        throw std::invalid_argument("log-mel front end: " + std::to_string(pcm.size()) +
                                    " samples are fewer than the " + std::to_string(half + 1) +
                                    " a frame needs");
    }
    const size_t samples = pcm.size();
    LogMel mel;
    mel.n_mels = config_.n_mels;
    mel.frames = 1 + samples / config_.hop;
    mel.data.resize(mel.n_mels * mel.frames);

    // The sample at `index` of the signal padded by n_fft / 2 on each side
    // with its own reflection (torch.stft(center=True, pad_mode="reflect")).
    const auto padded = [&](size_t index) {
        if (index < half) {
            return pcm[half - index];
        }
        const size_t position = index - half;
        if (position < samples) {
            return pcm[position];
        }
        return pcm[2 * (samples - 1) - position];
    };

    std::vector<float> real(n_fft);
    std::vector<float> imag(n_fft);
    std::vector<float> power(half + 1);
    float loudest = -std::numeric_limits<float>::infinity();
    for (size_t frame = 0; frame < mel.frames; frame++) {
        const size_t start = frame * config_.hop;
        for (size_t i = 0; i < n_fft; i++) {
            real[bit_reverse_[i]] = padded(start + i) * window_[i];
            imag[bit_reverse_[i]] = 0.0f;
        }
        for (size_t size = 2; size <= n_fft; size <<= 1) {
            const size_t step = n_fft / size;
            for (size_t block = 0; block < n_fft; block += size) {
                for (size_t k = 0; k < size / 2; k++) {
                    const float wr = cos_[k * step];
                    const float wi = sin_[k * step];
                    const size_t even = block + k;
                    const size_t odd = even + size / 2;
                    const float tr = real[odd] * wr - imag[odd] * wi;
                    const float ti = real[odd] * wi + imag[odd] * wr;
                    real[odd] = real[even] - tr;
                    imag[odd] = imag[even] - ti;
                    real[even] += tr;
                    imag[even] += ti;
                }
            }
        }
        for (size_t bin = 0; bin <= half; bin++) {
            power[bin] = real[bin] * real[bin] + imag[bin] * imag[bin];
        }
        for (size_t m = 0; m < mel.n_mels; m++) {
            const Filter& filter = filters_[m];
            float energy = 0.0f;
            for (size_t i = 0; i < filter.weights.size(); i++) {
                energy += power[filter.first_bin + i] * filter.weights[i];
            }
            // AmplitudeToDB(stype="power"): 10 * log10(clamp(x, min=1e-10)).
            const float db = 10.0f * std::log10(std::max(energy, 1e-10f));
            mel.data[m * mel.frames + frame] = db;
            loudest = std::max(loudest, db);
        }
    }
    if (config_.top_db.has_value()) {
        const float floor = loudest - static_cast<float>(*config_.top_db);
        for (float& value : mel.data) {
            value = std::max(value, floor);
        }
    }
    return mel;
}

FbankFrontend::FbankFrontend(const FbankConfig& config) : config_(config) {
    const size_t n_fft = config_.n_fft;
    if (n_fft < 4 || n_fft > 65536 || n_fft % 2 != 0) {
        throw std::invalid_argument("filterbank front end: n_fft must be even and in [4, 65536], "
                                    "got " + std::to_string(n_fft));
    }
    if (config_.hop == 0 || config_.n_mels == 0 || config_.sample_rate == 0) {
        throw std::invalid_argument("filterbank front end: hop, n_mels and sample_rate must be set");
    }
    const double nyquist = static_cast<double>(config_.sample_rate) / 2.0;
    if (!(config_.f_min >= 0.0) || !(config_.f_max > config_.f_min) || config_.f_max > nyquist) {
        throw std::invalid_argument("filterbank front end: need 0 <= f_min < f_max <= " +
                                    std::to_string(nyquist) + " Hz");
    }

    const double two_pi = 2.0 * std::numbers::pi;
    window_.resize(n_fft);
    cos_.resize(n_fft);
    sin_.resize(n_fft);
    for (size_t i = 0; i < n_fft; i++) {
        const double angle = two_pi * static_cast<double>(i) / static_cast<double>(n_fft);
        // torch.hamming_window(n_fft), periodic.
        window_[i] = 0.54 - 0.46 * std::cos(angle);
        cos_[i] = std::cos(angle);
        sin_[i] = std::sin(angle);
    }

    // n_mels + 2 points evenly spaced in mel; filter m is centred on point
    // m + 1 and falls to zero one band away on either side, the band being
    // the distance to point m. The bins are those of the transform up to
    // half the sample rate.
    const size_t bins = n_fft / 2 + 1;
    const double mel_min = hz_to_mel(config_.f_min);
    const double mel_max = hz_to_mel(config_.f_max);
    const auto point = [&](size_t index) {
        return mel_to_hz(mel_min + (mel_max - mel_min) * static_cast<double>(index) /
                                       static_cast<double>(config_.n_mels + 1));
    };
    filters_.resize(config_.n_mels);
    for (size_t m = 0; m < config_.n_mels; m++) {
        const double centre = point(m + 1);
        const double band = centre - point(m);
        Filter& filter = filters_[m];
        bool started = false;
        for (size_t bin = 0; bin < bins; bin++) {
            const double hz = nyquist * static_cast<double>(bin) / static_cast<double>(bins - 1);
            const double slope = (hz - centre) / band;
            const double weight = std::max(0.0, std::min(slope + 1.0, 1.0 - slope));
            if (weight > 0.0) {
                if (!started) {
                    filter.first_bin = bin;
                    started = true;
                }
                filter.weights.resize(bin - filter.first_bin + 1, 0.0f);
                filter.weights.back() = static_cast<float>(weight);
            }
        }
    }
}

void FbankFrontend::power_spectrum(std::span<const double> frame, std::span<double> power) const {
    // A mixed-radix transform: n points are p interleaved sequences of
    // n / p points, p the smallest prime factor of n, each transformed the
    // same way and combined with n * p multiplications. 400 points are
    // 2 * 2 * 2 * 2 * 5 * 5.
    const size_t n_fft = config_.n_fft;
    struct Complex {
        double re = 0.0;
        double im = 0.0;
    };
    std::vector<Complex> scratch;
    const auto transform = [&](auto&& self, const double* in, size_t stride, size_t n,
                               Complex* out) -> void {
        if (n == 1) {
            out[0] = {in[0], 0.0};
            return;
        }
        size_t p = 2;
        while (n % p != 0) {
            p++;
        }
        const size_t m = n / p;
        std::vector<Complex> parts(n);
        for (size_t r = 0; r < p; r++) {
            self(self, in + r * stride, stride * p, m, parts.data() + r * m);
        }
        // out[k] = sum over r of exp(-2 pi i r k / n) * parts[r][k mod m].
        const size_t step = n_fft / n;
        for (size_t k = 0; k < n; k++) {
            Complex sum;
            for (size_t r = 0; r < p; r++) {
                const size_t turn = (r * k % n) * step;
                const Complex& part = parts[r * m + k % m];
                sum.re += part.re * cos_[turn] + part.im * sin_[turn];
                sum.im += part.im * cos_[turn] - part.re * sin_[turn];
            }
            out[k] = sum;
        }
    };
    scratch.resize(n_fft);
    transform(transform, frame.data(), 1, n_fft, scratch.data());
    for (size_t bin = 0; bin < power.size(); bin++) {
        power[bin] = scratch[bin].re * scratch[bin].re + scratch[bin].im * scratch[bin].im;
    }
}

LogMel FbankFrontend::compute(std::span<const float> pcm) const {
    if (pcm.empty()) {
        throw std::invalid_argument("filterbank front end: no samples");
    }
    const size_t n_fft = config_.n_fft;
    const size_t half = n_fft / 2;
    LogMel mel;
    mel.n_mels = config_.n_mels;
    mel.frames = 1 + pcm.size() / config_.hop;
    mel.data.resize(mel.n_mels * mel.frames);

    std::vector<double> frame(n_fft);
    std::vector<double> power(half + 1);
    float loudest = -std::numeric_limits<float>::infinity();
    for (size_t index = 0; index < mel.frames; index++) {
        // Centered: frame `index` starts half a window before sample
        // index * hop, and what lies outside the clip is zero.
        const size_t start = index * config_.hop;
        for (size_t i = 0; i < n_fft; i++) {
            const size_t position = start + i;
            const bool inside = position >= half && position - half < pcm.size();
            frame[i] = inside ? static_cast<double>(pcm[position - half]) * window_[i] : 0.0;
        }
        power_spectrum(frame, power);
        for (size_t m = 0; m < mel.n_mels; m++) {
            const Filter& filter = filters_[m];
            double energy = 0.0;
            for (size_t i = 0; i < filter.weights.size(); i++) {
                energy += power[filter.first_bin + i] * static_cast<double>(filter.weights[i]);
            }
            const float db = static_cast<float>(10.0 * std::log10(std::max(energy, 1e-10)));
            mel.data[m * mel.frames + index] = db;
            loudest = std::max(loudest, db);
        }
    }
    const float floor = loudest - static_cast<float>(config_.top_db);
    for (float& value : mel.data) {
        value = std::max(value, floor);
    }
    return mel;
}

}  // namespace asr::engine
