#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace asr::engine {

// Cuts one channel's PCM, as it streams past, into windows of a fixed
// length that start every `hop` samples, for a model that runs at one
// window length. Holds at most two windows of PCM.
//
// Every window but one is exactly `window` samples. The audio after the
// last full window is covered by one more window that ends where the audio
// does and starts a window length before, so no sample goes unheard and no
// window is padded. Audio shorter than one window gives a single window as
// long as the audio.
class HopWindows {
  public:
    // Receives each window and the sample it starts at; returning false
    // stops the cutting (the client is gone).
    using Emit = std::function<bool(std::span<const float> pcm, uint64_t start)>;

    // `hop` is 1 to `window`.
    HopWindows(size_t window, size_t hop, Emit emit)
        : window_(window), hop_(hop), emit_(std::move(emit)) {
        kept_.reserve(window_ + hop_);
    }

    // The next decoded samples of the channel, in order.
    void feed(std::span<const float> pcm) {
        while (!pcm.empty() && !stopped_) {
            // Up to the sample that completes the next window.
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(pcm.size(), next_start_ + window_ - consumed_));
            kept_.insert(kept_.end(), pcm.begin(), pcm.begin() + static_cast<std::ptrdiff_t>(take));
            consumed_ += take;
            pcm = pcm.subspan(take);
            if (consumed_ < next_start_ + window_) {
                continue;
            }
            const size_t offset = static_cast<size_t>(next_start_ - kept_from_);
            emit(std::span<const float>(kept_).subspan(offset, window_), next_start_);
            // The window just emitted stays: the last window of the audio
            // may have to start inside it.
            kept_.erase(kept_.begin(), kept_.begin() + static_cast<std::ptrdiff_t>(offset));
            kept_from_ = next_start_;
            next_start_ += hop_;
        }
    }

    // The audio ended: emits the window over what the full windows left
    // uncovered. Calling it again does nothing.
    void finish() {
        if (finished_ || stopped_) {
            return;
        }
        finished_ = true;
        if (consumed_ == 0 || consumed_ == covered_until_) {
            return;
        }
        if (consumed_ < window_) {
            emit(kept_, 0);
            return;
        }
        const uint64_t start = consumed_ - window_;
        emit(std::span<const float>(kept_).subspan(static_cast<size_t>(start - kept_from_),
                                                   window_),
             start);
    }

    // True once a window was refused.
    bool stopped() const { return stopped_; }
    // The sample the last emitted window ended at: how much of the channel
    // the windows cover, an overlap counted once.
    uint64_t covered_until() const { return covered_until_; }

  private:
    void emit(std::span<const float> pcm, uint64_t start) {
        covered_until_ = start + pcm.size();
        if (!emit_(pcm, start)) {
            stopped_ = true;
        }
    }

    size_t window_;
    size_t hop_;
    Emit emit_;
    // The channel's samples from `kept_from_` to `consumed_`: always the
    // whole of the last window emitted and everything after it.
    std::vector<float> kept_;
    uint64_t kept_from_ = 0;
    uint64_t consumed_ = 0;
    // Where the next full window starts, and where the last one ended.
    uint64_t next_start_ = 0;
    uint64_t covered_until_ = 0;
    bool stopped_ = false;
    bool finished_ = false;
};

}  // namespace asr::engine
