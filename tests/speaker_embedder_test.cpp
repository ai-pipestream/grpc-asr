// The speaker embedder over a stream of PCM: where the windows fall for a
// hop, what a window carries, how the end of the audio is covered, what the
// trailer's summary adds up to, and what happens when the client goes
// away. Runs an ECAPA model authored by the test (synthetic_ecapa.h) on the
// CPU backend, so it needs no downloaded file.

#include "engine/speaker_embedder.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"
#include "synthetic_ecapa.h"

namespace asrv1 = ai::pipestream::asr::v1;
using asr::engine::parse_speaker_embedding_options;
using asr::engine::SpeakerEmbedder;
using asr::engine::SpeakerEmbeddingModel;
using asr::engine::SpeakerEmbeddingSettings;
using asr::engine::SpeakerEmbeddingTotals;

namespace {

// The synthetic model's window: one second.
constexpr size_t kWindow = 16000;

std::vector<float> noise_and_tone(size_t samples) {
    std::vector<float> pcm(samples);
    uint32_t state = 12345;
    for (size_t i = 0; i < samples; i++) {
        state = state * 1664525U + 1013904223U;
        const float noise = static_cast<float>(state >> 8) / 16777216.0f - 0.5f;
        const double t = static_cast<double>(i) / 16000.0;
        // The tone moves so that windows differ from each other.
        pcm[i] = 0.1f * noise +
                 0.3f * static_cast<float>(std::sin(2.0 * std::numbers::pi * (200.0 + 90.0 * t) * t));
    }
    return pcm;
}

SpeakerEmbeddingSettings hop_of(uint32_t ms) {
    return {.hop_samples = ms * 16U, .hop_ms = ms};
}

void verify_options(const SpeakerEmbeddingModel& model) {
    asrv1::SpeakerEmbeddingOptions options;
    SpeakerEmbeddingSettings settings;
    require(!parse_speaker_embedding_options(options, model, &settings).has_value(),
            "defaults are valid");
    require(settings.hop_ms == 1000 && settings.hop_samples == kWindow,
            "the default hop is the model's window: the windows tile");
    options.set_hop_ms(250);
    require(!parse_speaker_embedding_options(options, model, &settings).has_value() &&
                settings.hop_ms == 250 && settings.hop_samples == 4000,
            "the shortest hop is a quarter second");
    options.set_hop_ms(1000);
    require(!parse_speaker_embedding_options(options, model, &settings).has_value() &&
                settings.hop_samples == kWindow,
            "the longest hop is the window");
    for (const uint32_t bad : {1U, 249U, 1001U, 3000U, 4000000000U}) {
        options.set_hop_ms(bad);
        const auto reason = parse_speaker_embedding_options(options, model, &settings);
        require(reason.has_value() && reason->contains("hop_ms " + std::to_string(bad)) &&
                    reason->contains("250 to 1000"),
                "hop_ms " + std::to_string(bad) + " is refused with the range");
    }
    require(settings.hop_ms == 1000, "a refused request leaves the settings alone");
}

std::vector<asrv1::SpeakerEmbeddingWindow> run(SpeakerEmbeddingModel& model,
                                               SpeakerEmbeddingSettings settings,
                                               std::span<const float> pcm, size_t chunk,
                                               SpeakerEmbeddingTotals* totals,
                                               std::optional<uint32_t> channel = std::nullopt) {
    std::vector<asrv1::SpeakerEmbeddingWindow> windows;
    SpeakerEmbedder embedder(model, settings, channel,
                             [&](const asrv1::SpeakerEmbeddingWindow& window) {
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
void require_windows(SpeakerEmbeddingModel& model, std::span<const float> pcm,
                     const std::vector<asrv1::SpeakerEmbeddingWindow>& windows,
                     std::span<const Span> expected, const std::string& what) {
    require(windows.size() == expected.size(),
            what + ": " + std::to_string(expected.size()) + " windows, got " +
                std::to_string(windows.size()));
    for (size_t i = 0; i < windows.size(); i++) {
        const asrv1::SpeakerEmbeddingWindow& window = windows[i];
        const std::string name = what + " window " + std::to_string(i);
        require(window.index() == i, name + " is numbered from 0");
        require(window.start_ms() == expected[i].start_ms &&
                    window.end_ms() == expected[i].end_ms,
                name + " covers " + std::to_string(window.start_ms()) + " to " +
                    std::to_string(window.end_ms()) + " ms, expected " +
                    std::to_string(expected[i].start_ms) + " to " +
                    std::to_string(expected[i].end_ms));
        require(window.model() == "synthetic", name + " names its model");
        const std::vector<float> values = model.embed(pcm.subspan(
            expected[i].start_ms * 16, (expected[i].end_ms - expected[i].start_ms) * 16));
        require(static_cast<size_t>(window.values_size()) == model.dimensions(),
                name + " has the model's dimensions");
        for (size_t v = 0; v < values.size(); v++) {
            require(window.values(static_cast<int>(v)) == values[v],
                    name + " carries the model's embedding of its samples");
        }
    }
}

void verify_tiled_windows(SpeakerEmbeddingModel& model) {
    // Three full windows and 0.4 s more: the fourth window ends with the
    // audio and reaches back a full window, over the third.
    const std::vector<float> pcm = noise_and_tone(3 * kWindow + 6400);
    SpeakerEmbeddingTotals totals;
    const auto windows = run(model, hop_of(1000), pcm, 4096, &totals);
    const Span expected[] = {{0, 1000}, {1000, 2000}, {2000, 3000}, {2400, 3400}};
    require_windows(model, pcm, windows, expected, "tiled");
    require(!windows[0].has_channel(), "a mixdown window names no channel");
    require(windows[0].SerializeAsString() != windows[1].SerializeAsString(),
            "different audio gives different embeddings");

    // The windows do not depend on how the PCM was chunked on the way in.
    for (const size_t chunk : {size_t{1}, size_t{1600}, kWindow, kWindow + 7, pcm.size()}) {
        const auto again = run(model, hop_of(1000), pcm, chunk, nullptr);
        require(again.size() == windows.size(),
                "same window count at chunk " + std::to_string(chunk));
        for (size_t i = 0; i < windows.size(); i++) {
            require(again[i].SerializeAsString() == windows[i].SerializeAsString(),
                    "window " + std::to_string(i) + " is the same at chunk " +
                        std::to_string(chunk));
        }
    }

    require(totals.windows == 4 && totals.embedded_ms == 3400,
            "totals: four windows over 3.4 s, the overlap counted once");
    asrv1::SpeakerEmbeddingSummary summary;
    totals.fill(model, hop_of(1000), &summary);
    require(summary.model() == "synthetic" && summary.window_count() == 4 &&
                summary.dimensions() == 8 && summary.embedded_duration_ms() == 3400 &&
                summary.hop_ms() == 1000,
            "the summary states the model, windows, dimensions, duration and hop");
}

void verify_ends(SpeakerEmbeddingModel& model) {
    // Audio that ends on a window boundary gets no extra window.
    const std::vector<float> exact = noise_and_tone(2 * kWindow);
    SpeakerEmbeddingTotals totals;
    auto windows = run(model, hop_of(1000), exact, 3000, &totals);
    const Span two[] = {{0, 1000}, {1000, 2000}};
    require_windows(model, exact, windows, two, "exact");
    require(totals.windows == 2 && totals.embedded_ms == 2000, "exact: totals");

    // One sample more is one more window, a full one, ending on that sample.
    const std::vector<float> one_more = noise_and_tone(2 * kWindow + 16);
    windows = run(model, hop_of(1000), one_more, 3000, &totals);
    const Span three[] = {{0, 1000}, {1000, 2000}, {1001, 2001}};
    require_windows(model, one_more, windows, three, "one millisecond more");

    // Shorter than a window: one window as long as the audio, which the
    // model repeats to fill its input.
    const std::vector<float> brief = noise_and_tone(4800);
    windows = run(model, hop_of(1000), brief, 1, &totals, 2);
    const Span whole[] = {{0, 300}};
    require_windows(model, brief, windows, whole, "shorter than a window");
    require(windows[0].has_channel() && windows[0].channel() == 2,
            "a per-channel embedder names its channel");
    require(totals.windows == 1 && totals.embedded_ms == 300, "short: totals");

    // Exactly one window.
    const std::vector<float> single = noise_and_tone(kWindow);
    windows = run(model, hop_of(250), single, 1, &totals);
    const Span one[] = {{0, 1000}};
    require_windows(model, single, windows, one, "exactly one window");

    // No audio: no window, and a summary that says so.
    windows = run(model, hop_of(1000), {}, 1, &totals);
    require(windows.empty() && totals.windows == 0 && totals.embedded_ms == 0,
            "no audio gives no window");
}

void verify_overlapping_windows(SpeakerEmbeddingModel& model) {
    // 2.1 s at a 250 ms hop: windows start every 250 ms while a full one
    // fits (0 to 1000), then one more ends with the audio.
    const std::vector<float> pcm = noise_and_tone(2 * kWindow + 1600);
    SpeakerEmbeddingTotals totals;
    const auto windows = run(model, hop_of(250), pcm, 777, &totals);
    const Span expected[] = {{0, 1000},    {250, 1250},  {500, 1500},
                             {750, 1750},  {1000, 2000}, {1100, 2100}};
    require_windows(model, pcm, windows, expected, "hop 250");
    require(totals.windows == 6 && totals.embedded_ms == 2100,
            "overlapping windows count the audio once");

    // A hop that divides the audio exactly ends on its last full window.
    const std::vector<float> even = noise_and_tone(2 * kWindow);
    const auto halves = run(model, hop_of(500), even, 5000, &totals);
    const Span by_half[] = {{0, 1000}, {500, 1500}, {1000, 2000}};
    require_windows(model, even, halves, by_half, "hop 500");

    SpeakerEmbeddingTotals both;
    both.merge(totals);
    both.merge(totals);
    require(both.windows == 6 && both.embedded_ms == 4000, "totals merge across channels");
}

void verify_client_gone(SpeakerEmbeddingModel& model) {
    const std::vector<float> pcm = noise_and_tone(3 * kWindow + 100);
    size_t delivered = 0;
    SpeakerEmbedder embedder(model, hop_of(1000), std::nullopt,
                             [&](const asrv1::SpeakerEmbeddingWindow&) {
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
                                       ("grpc-asr-speaker-embedder-test-" +
                                        std::to_string(::getpid()));
    try {
        std::filesystem::create_directories(work);
        const asr::engine::EcapaConfig config = synthetic_ecapa_config();
        const std::string path = (work / "embedding_model.ckpt").string();
        synthetic_torch::write_file(path, synthetic_ecapa_checkpoint(config));
        const asr::engine::AudioModelDevice cpu{.device = nullptr,
                                                .label = "CPU",
                                                .requirement = "GRPC_ASR_BACKEND=cpu"};
        SpeakerEmbeddingModel model("synthetic", path, cpu, 2, config);
        require(model.window_samples() == kWindow && model.dimensions() == 8,
                "the synthetic model has a one-second window and 8 values");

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
    std::println("speaker-embedder-test: ok");
    return 0;
}
