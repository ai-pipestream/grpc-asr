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
// the model's windows, one every hop, embeds each the moment it is full,
// and hands the SpeakerEmbeddingWindow to the sink. Holds at most two
// windows of PCM.
//
// Every window but one is exactly the model's window long. The audio after
// the last full window is covered by one more window that ends where the
// audio does and starts a window length before, so no decoded sample goes
// unembedded and no window is padded. Audio shorter than one window gives a
// single window as long as the audio, which the model repeats to fill its
// input.
class SpeakerEmbedder {
  public:
    // Receives each window; returning false means the client is gone and
    // the embedder stops.
    using Sink =
        std::function<bool(const ai::pipestream::asr::v1::SpeakerEmbeddingWindow& window)>;

    SpeakerEmbedder(SpeakerEmbeddingModel& model, SpeakerEmbeddingSettings settings,
                    std::optional<uint32_t> channel, Sink sink);

    // The next decoded samples of the channel, in order.
    void feed(std::span<const float> pcm);
    // The audio ended: embeds what the full windows left uncovered.
    void finish();

    const SpeakerEmbeddingTotals& totals() const { return totals_; }
    // True once the sink refused a window.
    bool stopped() const { return stopped_; }

  private:
    // Embeds `pcm`, which starts at sample `start` of the channel.
    void emit(std::span<const float> pcm, uint64_t start);

    SpeakerEmbeddingModel& model_;
    SpeakerEmbeddingSettings settings_;
    std::optional<uint32_t> channel_;
    Sink sink_;
    // The channel's samples from `kept_from_` to `consumed_`: always the
    // whole of the last window embedded and everything after it.
    std::vector<float> kept_;
    uint64_t kept_from_ = 0;
    uint64_t consumed_ = 0;
    // Where the next full window starts, and where the last one ended.
    uint64_t next_start_ = 0;
    uint64_t covered_until_ = 0;
    uint32_t next_index_ = 0;
    bool stopped_ = false;
    bool finished_ = false;
    SpeakerEmbeddingTotals totals_;
};

}  // namespace asr::engine
