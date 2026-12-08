#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ai/pipestream/asr/v1/asr_service.pb.h"
#include "engine/speaker_embedding_model.h"
#include "engine/window_hops.h"

namespace asr::engine {

// What a request asked the embedder for, after server defaults.
struct SpeakerEmbeddingSettings {
    // Samples between the starts of two consecutive windows: 1 to the
    // model's window.
    size_t hop_samples = 0;
    uint32_t hop_ms = 0;
};

// The closest two windows may start: an inference per quarter second.
inline constexpr uint32_t kMinSpeakerEmbeddingHopMs = 250;

// Validates SpeakerEmbeddingOptions against the model's window and resolves
// the defaults. Returns std::nullopt when valid, or a human-readable
// INVALID_ARGUMENT reason.
std::optional<std::string> parse_speaker_embedding_options(
    const ai::pipestream::asr::v1::SpeakerEmbeddingOptions& options,
    const SpeakerEmbeddingModel& model, SpeakerEmbeddingSettings* out);

// Totals over the windows of one channel, or of several merged.
struct SpeakerEmbeddingTotals {
    uint32_t windows = 0;
    // Audio the windows were cut from; an overlap is counted once.
    uint64_t embedded_ms = 0;

    void merge(const SpeakerEmbeddingTotals& other);
    void fill(const SpeakerEmbeddingModel& model, const SpeakerEmbeddingSettings& settings,
              ai::pipestream::asr::v1::SpeakerEmbeddingSummary* summary) const;
};

// Embeds one channel's decoded audio as it streams past: cuts the PCM into
// the model's windows, one every hop (engine/window_hops.h, which says how
// the end of the audio is covered), embeds each the moment it is full, and
// hands the SpeakerEmbeddingWindow to the sink. Holds at most two windows
// of PCM.
class SpeakerEmbedder {
  public:
    // Receives each window; returning false means the client is gone and
    // the embedder stops.
    using Sink =
        std::function<bool(const ai::pipestream::asr::v1::SpeakerEmbeddingWindow& window)>;

    SpeakerEmbedder(SpeakerEmbeddingModel& model, SpeakerEmbeddingSettings settings,
                    std::optional<uint32_t> channel, Sink sink);

    // The next decoded samples of the channel, in order.
    void feed(std::span<const float> pcm) { windows_.feed(pcm); }
    // The audio ended: embeds what the full windows left uncovered.
    void finish() { windows_.finish(); }

    const SpeakerEmbeddingTotals& totals() const { return totals_; }
    // True once the sink refused a window.
    bool stopped() const { return windows_.stopped(); }

  private:
    // Embeds `pcm`, which starts at sample `start` of the channel.
    bool emit(std::span<const float> pcm, uint64_t start);

    SpeakerEmbeddingModel& model_;
    std::optional<uint32_t> channel_;
    Sink sink_;
    uint32_t next_index_ = 0;
    SpeakerEmbeddingTotals totals_;
    HopWindows windows_;
};

}  // namespace asr::engine
