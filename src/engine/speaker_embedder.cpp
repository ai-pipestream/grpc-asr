#include "engine/speaker_embedder.h"

#include <algorithm>

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

std::optional<std::string> parse_speaker_embedding_options(
    const asrv1::SpeakerEmbeddingOptions& options, const SpeakerEmbeddingModel& model,
    SpeakerEmbeddingSettings* out) {
    const uint64_t rate = model.sample_rate();
    const uint32_t window_ms = static_cast<uint32_t>(model.window_samples() * 1000ULL / rate);
    SpeakerEmbeddingSettings settings;
    settings.hop_ms = options.hop_ms() == 0 ? window_ms : options.hop_ms();
    if (settings.hop_ms < kMinSpeakerEmbeddingHopMs || settings.hop_ms > window_ms) {
        return "SpeakerEmbeddingOptions.hop_ms " + std::to_string(options.hop_ms()) +
               " is not from " + std::to_string(kMinSpeakerEmbeddingHopMs) + " to " +
               std::to_string(window_ms) + ", the window of model '" + model.id() + "'";
    }
    settings.hop_samples = static_cast<size_t>(settings.hop_ms * rate / 1000ULL);
    if (out != nullptr) {
        *out = settings;
    }
    return std::nullopt;
}

void SpeakerEmbeddingTotals::merge(const SpeakerEmbeddingTotals& other) {
    windows += other.windows;
    embedded_ms += other.embedded_ms;
}

void SpeakerEmbeddingTotals::fill(const SpeakerEmbeddingModel& model,
                                  const SpeakerEmbeddingSettings& settings,
                                  asrv1::SpeakerEmbeddingSummary* summary) const {
    summary->set_model(model.id());
    summary->set_window_count(windows);
    summary->set_dimensions(static_cast<uint32_t>(model.dimensions()));
    summary->set_embedded_duration_ms(embedded_ms);
    summary->set_hop_ms(settings.hop_ms);
}

SpeakerEmbedder::SpeakerEmbedder(SpeakerEmbeddingModel& model, SpeakerEmbeddingSettings settings,
                                 std::optional<uint32_t> channel, Sink sink)
    : model_(model), settings_(settings), channel_(channel), sink_(std::move(sink)) {
    kept_.reserve(model_.window_samples() + settings_.hop_samples);
}

void SpeakerEmbedder::feed(std::span<const float> pcm) {
    const uint64_t window = model_.window_samples();
    while (!pcm.empty() && !stopped_) {
        // Up to the sample that completes the next window.
        const size_t take = static_cast<size_t>(
            std::min<uint64_t>(pcm.size(), next_start_ + window - consumed_));
        kept_.insert(kept_.end(), pcm.begin(), pcm.begin() + static_cast<std::ptrdiff_t>(take));
        consumed_ += take;
        pcm = pcm.subspan(take);
        if (consumed_ < next_start_ + window) {
            continue;
        }
        const size_t offset = static_cast<size_t>(next_start_ - kept_from_);
        emit(std::span<const float>(kept_).subspan(offset, static_cast<size_t>(window)),
             next_start_);
        // The window just embedded stays: the last window of the audio may
        // have to start inside it.
        kept_.erase(kept_.begin(), kept_.begin() + static_cast<std::ptrdiff_t>(offset));
        kept_from_ = next_start_;
        next_start_ += settings_.hop_samples;
    }
}

void SpeakerEmbedder::finish() {
    if (finished_ || stopped_) {
        return;
    }
    finished_ = true;
    const uint64_t window = model_.window_samples();
    if (consumed_ == 0 || consumed_ == covered_until_) {
        return;
    }
    if (consumed_ < window) {
        emit(kept_, 0);
        return;
    }
    const uint64_t start = consumed_ - window;
    emit(std::span<const float>(kept_).subspan(static_cast<size_t>(start - kept_from_),
                                               static_cast<size_t>(window)),
         start);
}

void SpeakerEmbedder::emit(std::span<const float> pcm, uint64_t start) {
    const std::vector<float> values = model_.embed(pcm);
    const uint64_t rate = model_.sample_rate();
    const uint64_t end = start + pcm.size();

    asrv1::SpeakerEmbeddingWindow window;
    window.set_index(next_index_++);
    window.set_start_ms(start * 1000ULL / rate);
    window.set_end_ms(end * 1000ULL / rate);
    window.set_model(model_.id());
    if (channel_.has_value()) {
        window.set_channel(*channel_);
    }
    window.mutable_values()->Add(values.begin(), values.end());

    covered_until_ = end;
    totals_.windows++;
    totals_.embedded_ms = end * 1000ULL / rate;

    if (!sink_(window)) {
        stopped_ = true;
    }
}

}  // namespace asr::engine
