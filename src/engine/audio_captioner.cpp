#include "engine/audio_captioner.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "metrics.h"

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

std::optional<std::string> parse_audio_caption_options(const asrv1::AudioCaptionOptions& options,
                                                       const std::string& model_id,
                                                       size_t sample_rate,
                                                       const AudioCaptionLimits& limits,
                                                       AudioCaptionSettings* out) {
    AudioCaptionSettings settings;
    const uint32_t longest = static_cast<uint32_t>(std::min<uint64_t>(
        kMaxAudioCaptionWindowMs, limits.max_window_samples * 1000ULL / sample_rate));
    settings.window_ms =
        options.window_ms() == 0 ? std::min(kDefaultAudioCaptionWindowMs, longest)
                                 : options.window_ms();
    if (settings.window_ms < kMinAudioCaptionWindowMs || settings.window_ms > longest) {
        return "AudioCaptionOptions.window_ms " + std::to_string(options.window_ms()) +
               " is not from " + std::to_string(kMinAudioCaptionWindowMs) + " to " +
               std::to_string(longest) + ", the longest window of model '" + model_id + "'";
    }
    settings.window_samples = static_cast<size_t>(settings.window_ms * sample_rate / 1000ULL);
    const uint32_t most = limits.max_tokens;
    settings.max_tokens = options.max_tokens() == 0
                              ? std::min(kDefaultAudioCaptionMaxTokens, most)
                              : options.max_tokens();
    if (settings.max_tokens < kMinAudioCaptionMaxTokens || settings.max_tokens > most) {
        return "AudioCaptionOptions.max_tokens " + std::to_string(options.max_tokens()) +
               " is not from " + std::to_string(kMinAudioCaptionMaxTokens) + " to " +
               std::to_string(most) + ", the most model '" + model_id + "' may write";
    }
    if (out != nullptr) {
        *out = settings;
    }
    return std::nullopt;
}

void AudioCaptionTotals::merge(const AudioCaptionTotals& other) {
    windows += other.windows;
    captioned_ms += other.captioned_ms;
    generated_tokens += other.generated_tokens;
    truncated += other.truncated;
}

void AudioCaptionTotals::fill(const std::string& model_id, const AudioCaptionSettings& settings,
                              asrv1::AudioCaptionSummary* summary) const {
    summary->set_model(model_id);
    summary->set_window_count(windows);
    summary->set_captioned_duration_ms(captioned_ms);
    summary->set_window_ms(settings.window_ms);
    summary->set_max_tokens(settings.max_tokens);
    summary->set_generated_tokens(generated_tokens);
    summary->set_truncated_count(truncated);
}

AudioCaptioner::AudioCaptioner(Describe describe, std::string model_id, size_t sample_rate,
                               AudioCaptionSettings settings, std::optional<uint32_t> channel,
                               Sink sink)
    : describe_(std::move(describe)),
      model_id_(std::move(model_id)),
      sample_rate_(sample_rate),
      settings_(settings),
      channel_(channel),
      sink_(std::move(sink)) {
    current_.pcm.reserve(settings_.window_samples);
    thread_ = std::thread([this] { work(); });
}

AudioCaptioner::~AudioCaptioner() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

bool AudioCaptioner::stopped() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return stopped_;
}

void AudioCaptioner::rethrow_locked() {
    if (failure_ != nullptr) {
        std::rethrow_exception(failure_);
    }
}

void AudioCaptioner::hand_over() {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return !waiting_.has_value() || stopped_ || failure_ != nullptr; });
    rethrow_locked();
    if (!stopped_) {
        waiting_ = std::move(current_);
        changed_.notify_all();
    }
    lock.unlock();
    current_ = Window{};
    current_.pcm.reserve(settings_.window_samples);
    current_.start = fed_;
}

void AudioCaptioner::feed(std::span<const float> pcm) {
    while (!pcm.empty()) {
        const size_t take =
            std::min(pcm.size(), settings_.window_samples - current_.pcm.size());
        current_.pcm.insert(current_.pcm.end(), pcm.begin(), pcm.begin() + take);
        fed_ += take;
        pcm = pcm.subspan(take);
        if (current_.pcm.size() == settings_.window_samples) {
            hand_over();
        }
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    rethrow_locked();
}

void AudioCaptioner::finish() {
    if (current_.pcm.size() * 1000ULL >= kMinAudioCaptionTailMs * sample_rate_) {
        hand_over();
    }
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] {
        return (!waiting_.has_value() && !busy_) || stopped_ || failure_ != nullptr;
    });
    rethrow_locked();
}

void AudioCaptioner::work() {
    const std::function<bool()> stop = [this] {
        const std::lock_guard<std::mutex> lock(mutex_);
        return quit_ || stopped_;
    };
    for (;;) {
        Window window;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [this] { return waiting_.has_value() || quit_; });
            if (quit_) {
                return;
            }
            window = std::move(*waiting_);
            waiting_.reset();
            busy_ = true;
            changed_.notify_all();
        }
        try {
            const auto began = std::chrono::steady_clock::now();
            const AudioCaption caption = describe_(window.pcm, settings_.max_tokens, stop);
            const uint64_t elapsed_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - began)
                    .count());
            bool delivered = false;
            if (!caption.stopped) {
                const uint64_t end = window.start + window.pcm.size();
                asrv1::AudioCaptionWindow out;
                out.set_start_ms(window.start * 1000ULL / sample_rate_);
                out.set_end_ms(end * 1000ULL / sample_rate_);
                out.set_text(caption.text);
                out.set_model(model_id_);
                out.set_prompt_tokens(caption.prompt_tokens);
                out.set_generated_tokens(caption.generated_tokens);
                out.set_truncated(caption.truncated);
                if (channel_.has_value()) {
                    out.set_channel(*channel_);
                }
                {
                    const std::lock_guard<std::mutex> lock(mutex_);
                    out.set_index(next_index_++);
                }
                metrics_record_audio_caption_window(elapsed_ns, caption.generated_tokens);
                delivered = sink_(out);
                const std::lock_guard<std::mutex> lock(mutex_);
                if (delivered) {
                    totals_.windows++;
                    totals_.captioned_ms += (end - window.start) * 1000ULL / sample_rate_;
                    totals_.generated_tokens += caption.generated_tokens;
                    totals_.truncated += caption.truncated ? 1 : 0;
                }
            }
            const std::lock_guard<std::mutex> lock(mutex_);
            busy_ = false;
            if (!delivered) {
                stopped_ = true;
            }
        } catch (...) {
            const std::lock_guard<std::mutex> lock(mutex_);
            busy_ = false;
            failure_ = std::current_exception();
        }
        changed_.notify_all();
        // After a refusal or a failure nothing more is described: the
        // caller is told at its next feed() or finish(), and a window that
        // still waits is dropped with the captioner.
        const std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_ || failure_ != nullptr) {
            return;
        }
    }
}

}  // namespace asr::engine
