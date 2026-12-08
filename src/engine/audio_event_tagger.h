#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ai/pipestream/asr/v1/asr_service.pb.h"
#include "engine/audio_event_model.h"

namespace asr::engine {

// What a request asked the tagger to report, after server defaults.
struct AudioEventSettings {
    size_t top_k = 10;
    float min_score = 0.1f;
};

inline constexpr size_t kDefaultAudioEventTopK = 10;
inline constexpr float kDefaultAudioEventMinScore = 0.1f;

// Validates AudioEventOptions against `class_count` and resolves the
// defaults. Returns std::nullopt when valid, or a human-readable
// INVALID_ARGUMENT reason.
std::optional<std::string> parse_audio_event_options(
    const ai::pipestream::asr::v1::AudioEventOptions& options, size_t class_count,
    AudioEventSettings* out);

// Per-class totals over the windows of one channel, or of several merged.
struct AudioEventTotals {
    uint32_t windows = 0;
    uint64_t tagged_ms = 0;
    struct ClassTotal {
        // Sum over every window of score times window length in ms.
        double weighted_score = 0.0;
        float max_score = 0.0f;
        uint64_t reported_ms = 0;
        uint32_t reported_windows = 0;
    };
    // One entry per class of the model; empty until the first window.
    std::vector<ClassTotal> classes;

    void merge(const AudioEventTotals& other);
    // Fills the trailer's summary: every class reported in at least one
    // window, highest max_score first (class index breaks ties).
    void fill(const AudioEventModel& model,
              ai::pipestream::asr::v1::AudioEventSummary* summary) const;
};

// Tags one channel's decoded audio as it streams past: cuts the PCM into
// the model's windows, scores each the moment it is full, and hands the
// AudioEventWindow to the sink. Holds at most one window of PCM.
//
// Windows tile the audio with no gap and no overlap; the last one ends
// where the audio does, however short it is, so no decoded sample goes
// untagged.
class AudioEventTagger {
  public:
    // Receives each window; returning false means the client is gone and
    // the tagger stops scoring.
    using Sink = std::function<bool(const ai::pipestream::asr::v1::AudioEventWindow& window)>;

    AudioEventTagger(AudioEventModel& model, AudioEventSettings settings,
                     std::optional<uint32_t> channel, Sink sink);

    // The next decoded samples of the channel, in order.
    void feed(std::span<const float> pcm);
    // The audio ended: scores what is left of the last window.
    void finish();

    const AudioEventTotals& totals() const { return totals_; }
    // True once the sink refused a window.
    bool stopped() const { return stopped_; }

  private:
    void emit(std::span<const float> pcm);

    AudioEventModel& model_;
    AudioEventSettings settings_;
    std::optional<uint32_t> channel_;
    Sink sink_;
    std::vector<float> pending_;
    uint64_t consumed_samples_ = 0;
    uint32_t next_index_ = 0;
    bool stopped_ = false;
    AudioEventTotals totals_;
};

}  // namespace asr::engine
