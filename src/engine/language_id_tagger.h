#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ai/pipestream/asr/v1/asr_service.pb.h"
#include "engine/language_id_model.h"
#include "engine/window_hops.h"

namespace asr::engine {

// What a request asked the tagger to report, after server defaults.
struct LanguageIdSettings {
    size_t top_k = 5;
};

inline constexpr size_t kDefaultLanguageIdTopK = 5;

// Validates LanguageIdOptions against `class_count` and resolves the
// defaults. Returns std::nullopt when valid, or a human-readable
// INVALID_ARGUMENT reason.
std::optional<std::string> parse_language_id_options(
    const ai::pipestream::asr::v1::LanguageIdOptions& options, size_t class_count,
    LanguageIdSettings* out);

// Per-language totals over the windows of one channel, or of several
// merged.
struct LanguageIdTotals {
    uint32_t windows = 0;
    // Audio the windows were cut from; an overlap is counted once.
    uint64_t scored_ms = 0;
    struct ClassTotal {
        // Sum of the language's probability over every window.
        double score_sum = 0.0;
        float max_score = 0.0f;
        // Windows in which this was the most probable language.
        uint32_t top_windows = 0;
        // Windows that reported the language at all.
        uint32_t reported_windows = 0;
    };
    // One entry per language of the model; empty until the first window.
    std::vector<ClassTotal> classes;

    void merge(const LanguageIdTotals& other);
    // Fills the trailer's summary: every language reported in at least one
    // window, highest mean first (class index breaks ties).
    void fill(const LanguageIdModel& model,
              ai::pipestream::asr::v1::LanguageIdSummary* summary) const;
};

// Names the language of one channel's decoded audio as it streams past:
// cuts the PCM into the model's windows, which tile the audio
// (engine/window_hops.h says how its end is covered), scores each the
// moment it is full, and hands the LanguageIdWindow to the sink. Holds at
// most two windows of PCM.
class LanguageIdTagger {
  public:
    // Receives each window; returning false means the client is gone and
    // the tagger stops scoring.
    using Sink = std::function<bool(const ai::pipestream::asr::v1::LanguageIdWindow& window)>;

    LanguageIdTagger(LanguageIdModel& model, LanguageIdSettings settings,
                     std::optional<uint32_t> channel, Sink sink);

    // The next decoded samples of the channel, in order.
    void feed(std::span<const float> pcm) { windows_.feed(pcm); }
    // The audio ended: scores what the full windows left uncovered.
    void finish() { windows_.finish(); }

    const LanguageIdTotals& totals() const { return totals_; }
    // True once the sink refused a window.
    bool stopped() const { return windows_.stopped(); }

  private:
    // Scores `pcm`, which starts at sample `start` of the channel.
    bool emit(std::span<const float> pcm, uint64_t start);

    LanguageIdModel& model_;
    LanguageIdSettings settings_;
    std::optional<uint32_t> channel_;
    Sink sink_;
    uint32_t next_index_ = 0;
    LanguageIdTotals totals_;
    HopWindows windows_;
};

}  // namespace asr::engine
