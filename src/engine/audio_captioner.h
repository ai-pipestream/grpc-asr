#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "ai/pipestream/asr/v1/asr_service.pb.h"
#include "engine/audio_caption_model.h"

namespace asr::engine {

// What a request asked the captioner for, after server defaults.
struct AudioCaptionSettings {
    // Samples, at the model's rate, one caption describes.
    size_t window_samples = 0;
    uint32_t window_ms = 0;
    uint32_t max_tokens = 0;
};

// The window the captioner's publisher recommends as the most, and the
// range a request may ask for.
inline constexpr uint32_t kDefaultAudioCaptionWindowMs = 30000;
inline constexpr uint32_t kMinAudioCaptionWindowMs = 5000;
inline constexpr uint32_t kMaxAudioCaptionWindowMs = 60000;
inline constexpr uint32_t kDefaultAudioCaptionMaxTokens = 512;
inline constexpr uint32_t kMinAudioCaptionMaxTokens = 16;
// A last stretch shorter than this is not described: a model asked about a
// fraction of a second of audio writes about nothing in particular.
inline constexpr uint32_t kMinAudioCaptionTailMs = 1000;

// Validates AudioCaptionOptions against the model's limits and resolves the
// defaults. Returns std::nullopt when valid, or a human-readable
// INVALID_ARGUMENT reason.
std::optional<std::string> parse_audio_caption_options(
    const ai::pipestream::asr::v1::AudioCaptionOptions& options, const std::string& model_id,
    size_t sample_rate, const AudioCaptionLimits& limits, AudioCaptionSettings* out);

// Totals over the captions of one channel, or of several merged.
struct AudioCaptionTotals {
    uint32_t windows = 0;
    uint64_t captioned_ms = 0;
    uint64_t generated_tokens = 0;
    uint32_t truncated = 0;

    void merge(const AudioCaptionTotals& other);
    void fill(const std::string& model_id, const AudioCaptionSettings& settings,
              ai::pipestream::asr::v1::AudioCaptionSummary* summary) const;
};

// Describes one channel's audio as it streams past: cuts the PCM into
// windows that tile it and has each described on a thread of its own, so
// that a caption, which takes seconds, does not hold the caller, which is
// the transcription.
//
// The caller is held only when it gets a whole window ahead: one window is
// being described, one waits, and the one being filled is full. Memory is
// therefore three windows of PCM at most, however long the media and
// however slow the model.
class AudioCaptioner {
  public:
    // Describes a window; `stop` is the captioner's own and turns true when
    // it is destroyed or the client is gone. AudioCaptionModel::caption.
    using Describe = std::function<AudioCaption(std::span<const float> pcm, uint32_t max_tokens,
                                                const std::function<bool()>& stop)>;
    // Receives each caption, on the captioner's thread; returning false
    // means the client is gone and the captioner stops.
    using Sink = std::function<bool(const ai::pipestream::asr::v1::AudioCaptionWindow& window)>;

    AudioCaptioner(Describe describe, std::string model_id, size_t sample_rate,
                   AudioCaptionSettings settings, std::optional<uint32_t> channel, Sink sink);
    // Stops the inference in flight and joins the thread.
    ~AudioCaptioner();

    AudioCaptioner(const AudioCaptioner&) = delete;
    AudioCaptioner& operator=(const AudioCaptioner&) = delete;

    // The next decoded samples of the channel, in order. Rethrows what a
    // description threw.
    void feed(std::span<const float> pcm);
    // The audio ended: describes the last stretch when it is at least
    // kMinAudioCaptionTailMs long, then waits for every caption to be
    // written. Rethrows what a description threw.
    void finish();

    // Valid after finish().
    const AudioCaptionTotals& totals() const { return totals_; }
    // True once the sink refused a caption.
    bool stopped() const;

  private:
    struct Window {
        std::vector<float> pcm;
        uint64_t start = 0;
    };
    void work();
    // Hands `current_` to the thread, waiting while a window already waits.
    void hand_over();
    void rethrow_locked();

    Describe describe_;
    std::string model_id_;
    size_t sample_rate_;
    AudioCaptionSettings settings_;
    std::optional<uint32_t> channel_;
    Sink sink_;

    // The caller's side.
    Window current_;
    uint64_t fed_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::optional<Window> waiting_;
    bool busy_ = false;
    bool stopped_ = false;
    bool quit_ = false;
    std::exception_ptr failure_;
    uint32_t next_index_ = 0;
    AudioCaptionTotals totals_;
    std::thread thread_;
};

}  // namespace asr::engine
