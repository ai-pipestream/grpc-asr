// The audio embedder over a stream of PCM at the model's own rate: where
// the windows fall for a hop, what a window carries, how the end of the
// audio is covered, what the trailer's summary adds up to, and what happens
// when the client goes away. Runs a CLAP audio tower authored by the test
// (synthetic_clap.h) on the CPU backend, so it needs no downloaded file.

#include "engine/audio_embedder.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"
#include "synthetic_clap.h"

namespace asrv1 = ai::pipestream::asr::v1;
using asr::engine::AudioEmbedder;
using asr::engine::AudioEmbeddingModel;
using asr::engine::AudioEmbeddingSettings;
using asr::engine::AudioEmbeddingTotals;
using asr::engine::parse_audio_embedding_options;

namespace {

// The synthetic model hears 48 kHz and its window is two seconds.
constexpr size_t kRate = 48000;
constexpr size_t kWindow = 2 * kRate;

std::vector<float> noise_and_tone(size_t samples) {
    std::vector<float> pcm(samples);
    uint32_t state = 12345;
    for (size_t i = 0; i < samples; i++) {
        state = state * 1664525U + 1013904223U;
        const float noise = static_cast<float>(state >> 8) / 16777216.0f - 0.5f;
        const double t = static_cast<double>(i) / static_cast<double>(kRate);
        // The tone moves so that windows differ from each other.
        pcm[i] = 0.1f * noise +
                 0.3f * static_cast<float>(std::sin(2.0 * std::numbers::pi * (300.0 + 700.0 * t) * t));
    }
    return pcm;
}

AudioEmbeddingSettings hop_of(uint32_t ms) {
    return {.hop_samples = ms * (kRate / 1000), .hop_ms = ms};
}

void verify_options(const AudioEmbeddingModel& model) {
    asrv1::AudioEmbeddingOptions options;
    AudioEmbeddingSettings settings;
    require(!parse_audio_embedding_options(options, model, &settings).has_value(),
            "defaults are valid");
    require(settings.hop_ms == 2000 && settings.hop_samples == kWindow,
            "the default hop is the model's window, in samples at the model's rate");
    options.set_hop_ms(1000);
    require(!parse_audio_embedding_options(options, model, &settings).has_value() &&
                settings.hop_ms == 1000 && settings.hop_samples == kRate,
            "the shortest hop is one second");
    options.set_hop_ms(2000);
    require(!parse_audio_embedding_options(options, model, &settings).has_value() &&
                settings.hop_samples == kWindow,
            "the longest hop is the window");
    for (const uint32_t bad : {1U, 999U, 2001U, 10000U, 4000000000U}) {
        options.set_hop_ms(bad);
        const auto reason = parse_audio_embedding_options(options, model, &settings);
        require(reason.has_value() && reason->contains("hop_ms " + std::to_string(bad)) &&
                    reason->contains("1000 to 2000"),
                "hop_ms " + std::to_string(bad) + " is refused with the range");
    }
    require(settings.hop_ms == 2000, "a refused request leaves the settings alone");
}

std::vector<asrv1::AudioEmbeddingWindow> run(AudioEmbeddingModel& model,
                                             AudioEmbeddingSettings settings,
                                             std::span<const float> pcm, size_t chunk,
                                             AudioEmbeddingTotals* totals,
                                             std::optional<uint32_t> channel = std::nullopt) {
    std::vector<asrv1::AudioEmbeddingWindow> windows;
    AudioEmbedder embedder(model, settings, channel,
                           [&](const asrv1::AudioEmbeddingWindow& window) {
                               windows.push_back(window);
                               return true;
                           });
    while (!pcm.empty()) {
        const size_t take = std::min(chunk, pcm.size());
        embedder.feed(pcm.first(take));
        pcm = pcm.subspan(take);
    }
    embedder.finish();
    embedder.finish();
    require(!embedder.stopped(), "a sink that accepts every window never stops the embedder");
    if (totals != nullptr) {
        *totals = embedder.totals();
    }
    return windows;
}

struct Span {
    uint64_t start_ms;
    uint64_t end_ms;
};

// The windows are the expected spans, each carrying what the model embeds
// for exactly those samples.
void require_windows(AudioEmbeddingModel& model, std::span<const float> pcm,
                     const std::vector<asrv1::AudioEmbeddingWindow>& windows,
                     std::span<const Span> expected, const std::string& what) {
    require(windows.size() == expected.size(),
            what + ": " + std::to_string(expected.size()) + " windows, got " +
                std::to_string(windows.size()));
    for (size_t i = 0; i < windows.size(); i++) {
        const asrv1::AudioEmbeddingWindow& window = windows[i];
        const std::string name = what + " window " + std::to_string(i);
        require(window.index() == i, name + " is numbered from 0");
        require(window.start_ms() == expected[i].start_ms &&
                    window.end_ms() == expected[i].end_ms,
                name + " covers " + std::to_string(window.start_ms()) + " to " +
                    std::to_string(window.end_ms()) + " ms, expected " +
                    std::to_string(expected[i].start_ms) + " to " +
                    std::to_string(expected[i].end_ms));
        require(window.model() == "synthetic", name + " names its model");
        const std::vector<float> values = model.embed(
            pcm.subspan(expected[i].start_ms * (kRate / 1000),
                        (expected[i].end_ms - expected[i].start_ms) * (kRate / 1000)));
        require(static_cast<size_t>(window.values_size()) == model.dimensions(),
                name + " has the model's dimensions");
        double squares = 0.0;
        for (size_t v = 0; v < values.size(); v++) {
            require(window.values(static_cast<int>(v)) == values[v],
                    name + " carries the model's embedding of its samples");
            squares += static_cast<double>(values[v]) * values[v];
        }
        require(std::abs(squares - 1.0) < 1e-5, name + " has unit length");
    }
}

void verify_tiled_windows(AudioEmbeddingModel& model) {
    // Three full windows and 0.4 s more: the fourth window ends with the
    // audio and reaches back a full window, over the third.
    const std::vector<float> pcm = noise_and_tone(3 * kWindow + 19200);
    AudioEmbeddingTotals totals;
    const auto windows = run(model, hop_of(2000), pcm, 4096, &totals);
    const Span expected[] = {{0, 2000}, {2000, 4000}, {4000, 6000}, {4400, 6400}};
    require_windows(model, pcm, windows, expected, "tiled");
    require(!windows[0].has_channel(), "a mixdown window names no channel");
    require(windows[0].SerializeAsString() != windows[1].SerializeAsString(),
            "different audio gives different embeddings");

    // The windows do not depend on how the PCM was chunked on the way in.
    for (const size_t chunk : {size_t{7}, size_t{4800}, kWindow, kWindow + 7, pcm.size()}) {
        const auto again = run(model, hop_of(2000), pcm, chunk, nullptr);
        require(again.size() == windows.size(),
                "same window count at chunk " + std::to_string(chunk));
        for (size_t i = 0; i < windows.size(); i++) {
            require(again[i].SerializeAsString() == windows[i].SerializeAsString(),
                    "window " + std::to_string(i) + " is the same at chunk " +
                        std::to_string(chunk));
        }
    }

    require(totals.windows == 4 && totals.embedded_ms == 6400,
            "totals: four windows over 6.4 s, the overlap counted once");
    asrv1::AudioEmbeddingSummary summary;
    totals.fill(model, hop_of(2000), &summary);
    require(summary.model() == "synthetic" && summary.window_count() == 4 &&
                summary.dimensions() == 8 && summary.embedded_duration_ms() == 6400 &&
                summary.hop_ms() == 2000 && summary.sample_rate_hz() == 48000,
            "the summary states the model, windows, dimensions, duration, hop and the rate "
            "the model heard");
}

void verify_ends(AudioEmbeddingModel& model) {
    // Audio that ends on a window boundary gets no extra window.
    const std::vector<float> exact = noise_and_tone(2 * kWindow);
    AudioEmbeddingTotals totals;
    auto windows = run(model, hop_of(2000), exact, 30000, &totals);
    const Span two[] = {{0, 2000}, {2000, 4000}};
    require_windows(model, exact, windows, two, "exact");
    require(totals.windows == 2 && totals.embedded_ms == 4000, "exact: totals");

    // One millisecond more is one more window, a full one, ending there.
    const std::vector<float> one_more = noise_and_tone(2 * kWindow + 48);
    windows = run(model, hop_of(2000), one_more, 30000, &totals);
    const Span three[] = {{0, 2000}, {2000, 4000}, {2001, 4001}};
    require_windows(model, one_more, windows, three, "one millisecond more");

    // Shorter than a window: one window as long as the audio, which the
    // model fills the way its publisher does.
    const std::vector<float> brief = noise_and_tone(14400);
    windows = run(model, hop_of(2000), brief, 100, &totals, 2);
    const Span whole[] = {{0, 300}};
    require_windows(model, brief, windows, whole, "shorter than a window");
    require(windows[0].has_channel() && windows[0].channel() == 2,
            "a per-channel embedder names its channel");
    require(totals.windows == 1 && totals.embedded_ms == 300, "short: totals");

    // Exactly one window.
    const std::vector<float> single = noise_and_tone(kWindow);
    windows = run(model, hop_of(1000), single, 1000, &totals);
    const Span one[] = {{0, 2000}};
    require_windows(model, single, windows, one, "exactly one window");

    // No audio: no window, and a summary that says so.
    windows = run(model, hop_of(2000), {}, 1, &totals);
    require(windows.empty() && totals.windows == 0 && totals.embedded_ms == 0,
            "no audio gives no window");
}

void verify_overlapping_windows(AudioEmbeddingModel& model) {
    // 4.5 s at a one-second hop: windows start every second while a full
    // one fits (0, 1000, 2000), then one more ends with the audio.
    const std::vector<float> pcm = noise_and_tone(2 * kWindow + 24000);
    AudioEmbeddingTotals totals;
    const auto windows = run(model, hop_of(1000), pcm, 7777, &totals);
    const Span expected[] = {{0, 2000}, {1000, 3000}, {2000, 4000}, {2500, 4500}};
    require_windows(model, pcm, windows, expected, "hop 1000");
    require(totals.windows == 4 && totals.embedded_ms == 4500,
            "overlapping windows count the audio once");

    AudioEmbeddingTotals both;
    both.merge(totals);
    both.merge(totals);
    require(both.windows == 8 && both.embedded_ms == 9000, "totals merge across channels");
}

void verify_client_gone(AudioEmbeddingModel& model) {
    const std::vector<float> pcm = noise_and_tone(3 * kWindow + 100);
    size_t delivered = 0;
    AudioEmbedder embedder(model, hop_of(2000), std::nullopt,
                           [&](const asrv1::AudioEmbeddingWindow&) {
                               delivered++;
                               return delivered < 2;
                           });
    embedder.feed(pcm);
    embedder.finish();
    require(embedder.stopped(), "a refused window stops the embedder");
    require(delivered == 2, "nothing is embedded after the client went away, got " +
                                std::to_string(delivered) + " windows");
}

}  // namespace

int main() {
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-audio-embedder-test-" +
                                        std::to_string(::getpid()));
    try {
        std::filesystem::create_directories(work);
        const asr::engine::HtsatConfig config = synthetic_clap_config();
        const std::string path = (work / "pytorch_model.bin").string();
        synthetic_torch::write_file(path, synthetic_clap_checkpoint(config));
        const asr::engine::AudioModelDevice cpu{.device = nullptr,
                                                .label = "CPU",
                                                .requirement = "GRPC_ASR_BACKEND=cpu"};
        AudioEmbeddingModel model("synthetic", path, cpu, 2, config);
        require(model.sample_rate() == kRate && model.window_samples() == kWindow &&
                    model.dimensions() == 8,
                "the synthetic model hears 48 kHz in two-second windows and gives 8 values");

        verify_options(model);
        verify_tiled_windows(model);
        verify_ends(model);
        verify_overlapping_windows(model);
        verify_client_gone(model);
    } catch (const std::exception& e) {
        std::filesystem::remove_all(work);
        std::println(stderr, "{}", e.what());
        return 1;
    }
    std::filesystem::remove_all(work);
    std::println("audio-embedder-test: ok");
    return 0;
}
