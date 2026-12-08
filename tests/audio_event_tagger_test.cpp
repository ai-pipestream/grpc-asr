// The audio event tagger over a stream of PCM: where the windows fall, what
// a window reports, what the trailer's summary adds up to, and what happens
// when the client goes away. Runs a CED model authored by the test
// (synthetic_ced.h) on the CPU backend, so it needs no downloaded file.

#include "engine/audio_event_tagger.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"
#include "synthetic_ced.h"

namespace asrv1 = ai::pipestream::asr::v1;
using asr::engine::AudioEventModel;
using asr::engine::AudioEventSettings;
using asr::engine::AudioEventTagger;
using asr::engine::AudioEventTotals;
using asr::engine::parse_audio_event_options;

namespace {

constexpr size_t kWindow = 161920;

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

void verify_options() {
    asrv1::AudioEventOptions options;
    AudioEventSettings settings;
    require(!parse_audio_event_options(options, 527, &settings).has_value(), "defaults are valid");
    require(settings.top_k == 10 && settings.min_score == 0.1f, "defaults are top 10 above 0.1");
    require(!parse_audio_event_options(options, 4, &settings).has_value() && settings.top_k == 4,
            "the default top_k is at most the class count");

    options.set_top_k(527);
    options.set_min_score(0.0f);
    require(!parse_audio_event_options(options, 527, &settings).has_value() &&
                settings.top_k == 527 && settings.min_score == 0.0f,
            "every class can be asked for, and an explicit 0 is kept");

    options.set_top_k(528);
    const auto too_many = parse_audio_event_options(options, 527, &settings);
    require(too_many.has_value() && too_many->contains("top_k"), "top_k above the class count");
    options.set_top_k(1);
    for (const float bad : {-0.01f, 1.01f, std::nanf("")}) {
        options.set_min_score(bad);
        const auto reason = parse_audio_event_options(options, 527, &settings);
        require(reason.has_value() && reason->contains("min_score"),
                "min_score " + std::to_string(bad) + " is refused");
    }
}

std::vector<asrv1::AudioEventWindow> run(AudioEventModel& model, AudioEventSettings settings,
                                         std::span<const float> pcm, size_t chunk,
                                         AudioEventTotals* totals,
                                         std::optional<uint32_t> channel = std::nullopt) {
    std::vector<asrv1::AudioEventWindow> windows;
    AudioEventTagger tagger(model, settings, channel, [&](const asrv1::AudioEventWindow& window) {
        windows.push_back(window);
        return true;
    });
    while (!pcm.empty()) {
        const size_t take = std::min(chunk, pcm.size());
        tagger.feed(pcm.first(take));
        pcm = pcm.subspan(take);
    }
    tagger.finish();
    require(!tagger.stopped(), "a sink that accepts every window never stops the tagger");
    if (totals != nullptr) {
        *totals = tagger.totals();
    }
    return windows;
}

void verify_windows(AudioEventModel& model) {
    // Two full windows and 1.5 s more.
    const std::vector<float> pcm = noise_and_tone(2 * kWindow + 24000);
    const AudioEventSettings everything{.top_k = 4, .min_score = 0.0f};
    AudioEventTotals totals;
    const auto windows = run(model, everything, pcm, 4096, &totals);

    require(windows.size() == 3, "347840 samples are three windows, got " +
                                     std::to_string(windows.size()));
    const uint64_t starts[] = {0, 10120, 20240};
    const uint64_t ends[] = {10120, 20240, 21740};
    for (size_t i = 0; i < windows.size(); i++) {
        const asrv1::AudioEventWindow& window = windows[i];
        require(window.index() == i, "windows are numbered from 0");
        require(window.start_ms() == starts[i] && window.end_ms() == ends[i],
                "window " + std::to_string(i) + " covers " + std::to_string(window.start_ms()) +
                    " to " + std::to_string(window.end_ms()) + " ms");
        require(window.model() == "synthetic", "the window names its model");
        require(!window.has_channel(), "a mixdown window names no channel");
        require(window.tags_size() == 4, "min_score 0 and top_k 4 report every class");

        // What the tagger reports is what the model scores for that span.
        const size_t begin = i * kWindow;
        const size_t length = std::min(kWindow, pcm.size() - begin);
        const std::vector<float> scores =
            model.score(std::span<const float>(pcm).subspan(begin, length));
        for (int t = 0; t < window.tags_size(); t++) {
            const asrv1::AudioEventTag& tag = window.tags(t);
            require(tag.class_index() < 4 && tag.label() == model.labels()[tag.class_index()],
                    "a tag carries its class index and label");
            require(tag.score() == scores[tag.class_index()], "a tag carries the model's score");
            if (t > 0) {
                const asrv1::AudioEventTag& before = window.tags(t - 1);
                require(before.score() > tag.score() ||
                            (before.score() == tag.score() &&
                             before.class_index() < tag.class_index()),
                        "tags are ordered by score, then class index");
            }
        }
    }

    // The windows do not depend on how the PCM was chunked on the way in.
    for (const size_t chunk : {size_t{1600}, kWindow, kWindow + 7, pcm.size()}) {
        const auto again = run(model, everything, pcm, chunk, nullptr);
        require(again.size() == windows.size(), "same window count at chunk " +
                                                    std::to_string(chunk));
        for (size_t i = 0; i < windows.size(); i++) {
            require(again[i].SerializeAsString() == windows[i].SerializeAsString(),
                    "window " + std::to_string(i) + " is the same at chunk " +
                        std::to_string(chunk));
        }
    }

    // Totals: every window counted, every millisecond tagged once.
    require(totals.windows == 3 && totals.tagged_ms == 21740, "totals cover the audio");
    asrv1::AudioEventSummary summary;
    totals.fill(model, &summary);
    require(summary.model() == "synthetic" && summary.window_count() == 3 &&
                summary.tagged_duration_ms() == 21740,
            "the summary states the model, windows and duration");
    require(summary.classes_size() == 4, "every class was reported in some window");
    for (int c = 0; c < summary.classes_size(); c++) {
        const asrv1::AudioEventClassSummary& entry = summary.classes(c);
        float max_score = 0.0f;
        double weighted = 0.0;
        for (const asrv1::AudioEventWindow& window : windows) {
            for (const asrv1::AudioEventTag& tag : window.tags()) {
                if (tag.class_index() == entry.class_index()) {
                    max_score = std::max(max_score, tag.score());
                    weighted += static_cast<double>(tag.score()) *
                                static_cast<double>(window.end_ms() - window.start_ms());
                }
            }
        }
        require(entry.label() == model.labels()[entry.class_index()], "summary label");
        require(entry.max_score() == max_score, "max_score is the highest window score");
        require(std::abs(entry.mean_score() - weighted / 21740.0) < 1e-6,
                "mean_score is weighted by window length");
        require(entry.reported_window_count() == 3 && entry.reported_duration_ms() == 21740,
                "reported in all three windows");
        if (c > 0) {
            require(summary.classes(c - 1).max_score() >= entry.max_score(),
                    "summary classes are ordered by max_score");
        }
    }
}

void verify_filters(AudioEventModel& model) {
    const std::vector<float> pcm = noise_and_tone(kWindow + 8000);
    const std::vector<float> first = model.score(std::span<const float>(pcm).first(kWindow));
    std::vector<float> sorted = first;
    std::ranges::sort(sorted, std::greater<>());

    // top_k 1: only the best class of each window.
    AudioEventTotals totals;
    auto windows = run(model, {.top_k = 1, .min_score = 0.0f}, pcm, 8000, &totals, 1);
    require(windows.size() == 2, "two windows");
    require(windows[0].tags_size() == 1 && windows[0].tags(0).score() == sorted[0],
            "top_k 1 reports the highest class");
    require(windows[0].has_channel() && windows[0].channel() == 1 && windows[1].channel() == 1,
            "a per-channel tagger names its channel");
    asrv1::AudioEventSummary summary;
    totals.fill(model, &summary);
    require(summary.classes_size() >= 1 && summary.classes_size() <= 2,
            "the summary lists only classes that were reported");
    // The mean still counts the windows where the class was not reported.
    for (const asrv1::AudioEventClassSummary& entry : summary.classes()) {
        require(entry.mean_score() <= entry.max_score() + 1e-6f, "mean is at most max");
        require(entry.reported_window_count() <= 2, "reported window count");
    }

    // min_score between the second and third class: two tags.
    const float threshold = (sorted[1] + sorted[2]) / 2.0f;
    windows = run(model, {.top_k = 4, .min_score = threshold}, pcm, 8000, nullptr);
    require(windows[0].tags_size() == 2, "min_score keeps the classes at or above it, got " +
                                             std::to_string(windows[0].tags_size()));
    for (const asrv1::AudioEventTag& tag : windows[0].tags()) {
        require(tag.score() >= threshold, "no tag below min_score");
    }

    // min_score 1 keeps nothing, and the window is still sent: it says the
    // span was scored and nothing passed.
    windows = run(model, {.top_k = 4, .min_score = 1.0f}, pcm, 8000, &totals);
    require(windows.size() == 2 && windows[0].tags_size() == 0 && windows[1].tags_size() == 0,
            "windows without tags are still reported");
    summary.Clear();
    totals.fill(model, &summary);
    require(summary.window_count() == 2 && summary.classes_size() == 0,
            "a summary with no reported class lists none");
}

void verify_edges(AudioEventModel& model) {
    // No audio: no window, an empty summary.
    AudioEventTotals totals;
    auto windows = run(model, {}, {}, 4096, &totals);
    require(windows.empty() && totals.windows == 0 && totals.tagged_ms == 0, "no audio, no window");
    asrv1::AudioEventSummary summary;
    totals.fill(model, &summary);
    require(summary.window_count() == 0 && summary.classes_size() == 0 &&
                summary.model() == "synthetic",
            "the summary of no audio names the model and nothing else");

    // Exactly one window: no empty tail window after it.
    const std::vector<float> one = noise_and_tone(kWindow);
    windows = run(model, {}, one, 4096, nullptr);
    require(windows.size() == 1 && windows[0].end_ms() == 10120, "one full window, no tail");

    // One sample past a window: the tail is that one sample.
    const std::vector<float> plus_one = noise_and_tone(kWindow + 1);
    windows = run(model, {}, plus_one, 4096, &totals);
    require(windows.size() == 2 && windows[1].start_ms() == 10120 && windows[1].end_ms() == 10120,
            "a one-sample tail is scored and rounds to zero milliseconds");
    require(totals.tagged_ms == 10120, "tagged duration is the audio's duration");

    // The client goes away after the first window: nothing more is scored.
    const std::vector<float> three = noise_and_tone(3 * kWindow);
    int delivered = 0;
    AudioEventTagger tagger(model, {}, std::nullopt, [&](const asrv1::AudioEventWindow&) {
        delivered++;
        return false;
    });
    tagger.feed(three);
    tagger.finish();
    require(tagger.stopped() && delivered == 1, "a refused window stops the tagger");
    require(tagger.totals().windows == 1, "nothing is scored after the client left");

    // Two channels merged, as the trailer of a per-channel call reports them.
    AudioEventTotals left;
    AudioEventTotals right;
    (void)run(model, {.top_k = 4, .min_score = 0.0f}, one, 4096, &left, 0);
    (void)run(model, {.top_k = 4, .min_score = 0.0f}, plus_one, 4096, &right, 1);
    AudioEventTotals merged;
    merged.merge(left);
    merged.merge(right);
    require(merged.windows == 3 && merged.tagged_ms == 20240, "merged totals add up");
    for (size_t c = 0; c < merged.classes.size(); c++) {
        require(merged.classes[c].max_score ==
                    std::max(left.classes[c].max_score, right.classes[c].max_score),
                "merged max is the larger max");
        require(merged.classes[c].reported_windows == 3, "merged reported windows add up");
    }
}

}  // namespace

int main() {
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-audio-event-tagger-test-" +
                                        std::to_string(::getpid()));
    int result = 0;
    try {
        verify_options();
        write_synthetic_ced(work);
        AudioEventModel model("synthetic", (work / "model.safetensors").string(),
                              (work / "config.json").string(),
                              {.device = nullptr,
                               .label = "CPU",
                               .requirement = "GRPC_ASR_BACKEND=cpu"},
                              2);
        require(model.labels().size() == 4 && model.window_samples() == kWindow,
                "the synthetic model loads");
        verify_windows(model);
        verify_filters(model);
        verify_edges(model);
        require(model.off_device_nodes() == 0, "every node ran on the CPU backend");
        std::println("audio-event-tagger-test: ok");
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        result = 1;
    }
    std::filesystem::remove_all(work);
    return result;
}
