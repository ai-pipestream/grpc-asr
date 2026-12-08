// The language tagger over a stream of PCM: where the windows fall, which
// languages a window reports and in what order, how the end of the audio
// is covered, what the trailer's summary adds up to, and what happens when
// the client goes away. Runs a classifier authored by the test
// (synthetic_language_id.h) on the CPU backend, so it needs no downloaded
// file.

#include "engine/language_id_tagger.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"
#include "synthetic_language_id.h"

namespace asrv1 = ai::pipestream::asr::v1;
using asr::engine::LanguageIdModel;
using asr::engine::LanguageIdSettings;
using asr::engine::LanguageIdTagger;
using asr::engine::LanguageIdTotals;
using asr::engine::parse_language_id_options;

namespace {

// The synthetic model's window: one second.
constexpr size_t kWindow = 16000;
constexpr size_t kLanguages = 5;
const char* const kCodes[kLanguages] = {"aa", "bb", "cc", "dd", "ee"};
const char* const kNames[kLanguages] = {"Alpha", "Beta", "Gamma", "Delta", "Epsilon"};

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
    asrv1::LanguageIdOptions options;
    LanguageIdSettings settings;
    require(!parse_language_id_options(options, 107, &settings).has_value() &&
                settings.top_k == 5,
            "defaults are valid: five languages per window");
    require(!parse_language_id_options(options, 3, &settings).has_value() && settings.top_k == 3,
            "the default never asks for more languages than the model has");
    options.set_top_k(1);
    require(!parse_language_id_options(options, 107, &settings).has_value() &&
                settings.top_k == 1,
            "top_k 1 reports the most probable language alone");
    options.set_top_k(107);
    require(!parse_language_id_options(options, 107, &settings).has_value() &&
                settings.top_k == 107,
            "top_k may be every language");
    options.set_top_k(108);
    const auto reason = parse_language_id_options(options, 107, &settings);
    require(reason.has_value() && reason->contains("top_k 108") &&
                reason->contains("107 languages"),
            "top_k above the model's languages is refused with both numbers");
    require(settings.top_k == 107, "a refused request leaves the settings alone");
}

std::vector<asrv1::LanguageIdWindow> run(LanguageIdModel& model, size_t top_k,
                                         std::span<const float> pcm, size_t chunk,
                                         LanguageIdTotals* totals,
                                         std::optional<uint32_t> channel = std::nullopt) {
    std::vector<asrv1::LanguageIdWindow> windows;
    LanguageIdTagger tagger(model, {.top_k = top_k}, channel,
                            [&](const asrv1::LanguageIdWindow& window) {
                                windows.push_back(window);
                                return true;
                            });
    while (!pcm.empty()) {
        const size_t take = std::min(chunk, pcm.size());
        tagger.feed(pcm.first(take));
        pcm = pcm.subspan(take);
    }
    tagger.finish();
    tagger.finish();
    require(!tagger.stopped(), "a sink that accepts every window never stops the tagger");
    if (totals != nullptr) {
        *totals = tagger.totals();
    }
    return windows;
}

struct Span {
    uint64_t start_ms;
    uint64_t end_ms;
};

// The class indexes of `scores`, most probable first.
std::vector<size_t> ranked(const std::vector<float>& scores) {
    std::vector<size_t> order(scores.size());
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    return order;
}

// The windows are the expected spans, each reporting the model's `top_k`
// most probable languages for exactly those samples, in order.
void require_windows(LanguageIdModel& model, std::span<const float> pcm,
                     const std::vector<asrv1::LanguageIdWindow>& windows,
                     std::span<const Span> expected, size_t top_k, const std::string& what) {
    require(windows.size() == expected.size(),
            what + ": " + std::to_string(expected.size()) + " windows, got " +
                std::to_string(windows.size()));
    for (size_t i = 0; i < windows.size(); i++) {
        const asrv1::LanguageIdWindow& window = windows[i];
        const std::string name = what + " window " + std::to_string(i);
        require(window.index() == i, name + " is numbered from 0");
        require(window.start_ms() == expected[i].start_ms &&
                    window.end_ms() == expected[i].end_ms,
                name + " covers " + std::to_string(window.start_ms()) + " to " +
                    std::to_string(window.end_ms()) + " ms, expected " +
                    std::to_string(expected[i].start_ms) + " to " +
                    std::to_string(expected[i].end_ms));
        require(window.model() == "synthetic", name + " names its model");
        const std::vector<float> scores = model.score(pcm.subspan(
            expected[i].start_ms * 16, (expected[i].end_ms - expected[i].start_ms) * 16));
        const std::vector<size_t> order = ranked(scores);
        require(static_cast<size_t>(window.languages_size()) == top_k,
                name + " reports " + std::to_string(top_k) + " languages");
        for (size_t k = 0; k < top_k; k++) {
            const asrv1::LanguageScore& language = window.languages(static_cast<int>(k));
            require(language.class_index() == order[k] &&
                        language.score() == scores[order[k]],
                    name + " language " + std::to_string(k) +
                        " is the model's next most probable, with its probability");
            require(language.language() == kCodes[order[k]] &&
                        language.name() == kNames[order[k]],
                    name + " language " + std::to_string(k) + " carries its code and name");
        }
    }
}

// The summary a list of windows' full score vectors must give.
void require_summary(const asrv1::LanguageIdSummary& summary,
                     const std::vector<std::vector<float>>& scores,
                     const std::vector<bool>& reported, uint64_t scored_ms,
                     const std::string& what) {
    require(summary.model() == "synthetic" && summary.window_count() == scores.size() &&
                summary.scored_duration_ms() == scored_ms,
            what + ": the summary states the model, the windows and the audio covered");
    std::vector<double> mean(kLanguages, 0.0);
    std::vector<float> highest(kLanguages, 0.0f);
    std::vector<uint32_t> top(kLanguages, 0);
    for (const std::vector<float>& window : scores) {
        for (size_t i = 0; i < kLanguages; i++) {
            mean[i] += static_cast<double>(window[i]) / static_cast<double>(scores.size());
            highest[i] = std::max(highest[i], window[i]);
        }
        top[ranked(window).front()]++;
    }
    size_t listed = 0;
    for (size_t i = 0; i < kLanguages; i++) {
        listed += reported[i] ? 1 : 0;
    }
    require(static_cast<size_t>(summary.languages_size()) == listed,
            what + ": the summary lists the " + std::to_string(listed) +
                " languages some window reported, got " +
                std::to_string(summary.languages_size()));
    uint32_t top_total = 0;
    for (int k = 0; k < summary.languages_size(); k++) {
        const asrv1::LanguageSummary& language = summary.languages(k);
        const size_t index = language.class_index();
        require(index < kLanguages && reported[index],
                what + ": a listed language was reported in a window");
        require(language.language() == kCodes[index] && language.name() == kNames[index],
                what + ": a listed language carries its code and name");
        require(std::fabs(static_cast<double>(language.mean_score()) - mean[index]) < 1e-6,
                what + ": mean_score is the mean over every window");
        require(language.max_score() == highest[index],
                what + ": max_score is the highest probability of any window");
        require(language.top_window_count() == top[index],
                what + ": top_window_count counts the windows the language led");
        require(k == 0 || summary.languages(k - 1).mean_score() >= language.mean_score(),
                what + ": the languages are ordered by mean, highest first");
        top_total += language.top_window_count();
    }
    require(top_total == scores.size(),
            what + ": every window's leading language is listed, so the counts add up to the "
                   "windows");
}

void verify_tiled_windows(LanguageIdModel& model) {
    // Three full windows and 0.4 s more: the fourth window ends with the
    // audio and reaches back a full window, over the third.
    const std::vector<float> pcm = noise_and_tone(3 * kWindow + 6400);
    LanguageIdTotals totals;
    const auto windows = run(model, 3, pcm, 4096, &totals);
    const Span expected[] = {{0, 1000}, {1000, 2000}, {2000, 3000}, {2400, 3400}};
    require_windows(model, pcm, windows, expected, 3, "tiled");
    require(!windows[0].has_channel(), "a mixdown window names no channel");
    require(windows[0].SerializeAsString() != windows[1].SerializeAsString(),
            "different audio gives different probabilities");

    // The windows do not depend on how the PCM was chunked on the way in.
    for (const size_t chunk : {size_t{1}, size_t{1600}, kWindow, kWindow + 7, pcm.size()}) {
        const auto again = run(model, 3, pcm, chunk, nullptr);
        require(again.size() == windows.size(),
                "same window count at chunk " + std::to_string(chunk));
        for (size_t i = 0; i < windows.size(); i++) {
            require(again[i].SerializeAsString() == windows[i].SerializeAsString(),
                    "window " + std::to_string(i) + " is the same at chunk " +
                        std::to_string(chunk));
        }
    }

    std::vector<std::vector<float>> scores;
    std::vector<bool> reported(kLanguages, false);
    for (size_t i = 0; i < windows.size(); i++) {
        scores.push_back(model.score(std::span<const float>(pcm).subspan(
            expected[i].start_ms * 16, (expected[i].end_ms - expected[i].start_ms) * 16)));
        for (const asrv1::LanguageScore& language : windows[i].languages()) {
            reported[language.class_index()] = true;
        }
    }
    require(totals.windows == 4 && totals.scored_ms == 3400,
            "totals: four windows over 3.4 s, the overlap counted once");
    asrv1::LanguageIdSummary summary;
    totals.fill(model, &summary);
    require_summary(summary, scores, reported, 3400, "top 3");

    // Every language asked for: the summary lists them all and their means
    // sum to 1, as each window's probabilities do.
    const auto all = run(model, kLanguages, pcm, 4096, &totals);
    require_windows(model, pcm, all, expected, kLanguages, "every language");
    summary.Clear();
    totals.fill(model, &summary);
    require_summary(summary, scores, std::vector<bool>(kLanguages, true), 3400, "every language");
    double total = 0.0;
    for (const asrv1::LanguageSummary& language : summary.languages()) {
        total += static_cast<double>(language.mean_score());
    }
    require(std::fabs(total - 1.0) < 1e-5, "the means over every language sum to 1");

    // Only the most probable language per window: the summary lists the
    // languages that led a window and no other.
    const auto leaders = run(model, 1, pcm, 4096, &totals);
    require_windows(model, pcm, leaders, expected, 1, "top 1");
    std::vector<bool> led(kLanguages, false);
    for (const std::vector<float>& window : scores) {
        led[ranked(window).front()] = true;
    }
    summary.Clear();
    totals.fill(model, &summary);
    require_summary(summary, scores, led, 3400, "top 1");

    // Two channels merged: the windows of both count the same.
    LanguageIdTotals both;
    both.merge(totals);
    both.merge(totals);
    std::vector<std::vector<float>> twice = scores;
    twice.insert(twice.end(), scores.begin(), scores.end());
    summary.Clear();
    both.fill(model, &summary);
    require_summary(summary, twice, led, 6800, "two channels");
}

void verify_ends(LanguageIdModel& model) {
    // Audio that ends on a window boundary gets no extra window.
    const std::vector<float> exact = noise_and_tone(2 * kWindow);
    LanguageIdTotals totals;
    auto windows = run(model, 2, exact, 3000, &totals);
    const Span two[] = {{0, 1000}, {1000, 2000}};
    require_windows(model, exact, windows, two, 2, "exact");
    require(totals.windows == 2 && totals.scored_ms == 2000, "exact: totals");

    // One sample more is one more window, a full one, ending on that sample.
    const std::vector<float> one_more = noise_and_tone(2 * kWindow + 16);
    windows = run(model, 2, one_more, 3000, &totals);
    const Span three[] = {{0, 1000}, {1000, 2000}, {1001, 2001}};
    require_windows(model, one_more, windows, three, 2, "one millisecond more");

    // Shorter than a window: one window as long as the audio, which the
    // model repeats to fill its input.
    const std::vector<float> brief = noise_and_tone(4800);
    windows = run(model, 2, brief, 1, &totals, 1);
    const Span whole[] = {{0, 300}};
    require_windows(model, brief, windows, whole, 2, "shorter than a window");
    require(windows[0].has_channel() && windows[0].channel() == 1,
            "a per-channel tagger names its channel");
    require(totals.windows == 1 && totals.scored_ms == 300, "short: totals");

    // No audio: no window, and a summary that says so without a language.
    windows = run(model, 2, {}, 1, &totals);
    require(windows.empty() && totals.windows == 0 && totals.scored_ms == 0,
            "no audio gives no window");
    asrv1::LanguageIdSummary summary;
    totals.fill(model, &summary);
    require(summary.model() == "synthetic" && summary.window_count() == 0 &&
                summary.scored_duration_ms() == 0 && summary.languages_size() == 0,
            "the summary of no audio names the model and no language");
}

void verify_client_gone(LanguageIdModel& model) {
    const std::vector<float> pcm = noise_and_tone(3 * kWindow + 100);
    size_t delivered = 0;
    LanguageIdTagger tagger(model, {.top_k = 2}, std::nullopt,
                            [&](const asrv1::LanguageIdWindow&) {
                                delivered++;
                                return delivered < 2;
                            });
    tagger.feed(pcm);
    tagger.finish();
    require(tagger.stopped(), "a refused window stops the tagger");
    require(delivered == 2, "nothing is scored after the client went away, got " +
                                std::to_string(delivered) + " windows");
}

}  // namespace

int main() {
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-language-id-tagger-test-" +
                                        std::to_string(::getpid()));
    try {
        std::filesystem::create_directories(work);
        const asr::engine::EcapaConfig config = synthetic_ecapa_config();
        const asr::engine::EcapaClassifierConfig classifier = synthetic_classifier_config();
        const std::string weights = (work / "embedding_model.ckpt").string();
        const std::string head = (work / "classifier.ckpt").string();
        const std::string labels = (work / "label_encoder.txt").string();
        synthetic_torch::write_file(weights, synthetic_ecapa_checkpoint(config));
        synthetic_torch::write_file(head, synthetic_classifier_checkpoint(config, classifier));
        synthetic_torch::write_file(labels, synthetic_language_labels());
        const asr::engine::AudioModelDevice cpu{.device = nullptr,
                                                .label = "CPU",
                                                .requirement = "GRPC_ASR_BACKEND=cpu"};
        LanguageIdModel model("synthetic", weights, head, labels, cpu, 2, config, classifier);
        require(model.window_samples() == kWindow && model.labels().size() == kLanguages,
                "the synthetic model has a one-second window and five languages");
        require(model.labels()[2].code == "cc" && model.labels()[2].name == "Gamma",
                "labels are ordered by their index, not by their line");

        verify_options();
        verify_tiled_windows(model);
        verify_ends(model);
        verify_client_gone(model);
    } catch (const std::exception& e) {
        std::filesystem::remove_all(work);
        std::println(stderr, "{}", e.what());
        return 1;
    }
    std::filesystem::remove_all(work);
    std::println("language-id-tagger-test: ok");
    return 0;
}
