#include "engine/audio_embedder.h"

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

std::optional<std::string> parse_audio_embedding_options(
    const asrv1::AudioEmbeddingOptions& options, const AudioEmbeddingModel& model,
    AudioEmbeddingSettings* out) {
    const uint64_t rate = model.sample_rate();
    const uint32_t window_ms = static_cast<uint32_t>(model.window_samples() * 1000ULL / rate);
    AudioEmbeddingSettings settings;
    settings.hop_ms = options.hop_ms() == 0 ? window_ms : options.hop_ms();
    if (settings.hop_ms < kMinAudioEmbeddingHopMs || settings.hop_ms > window_ms) {
        return "AudioEmbeddingOptions.hop_ms " + std::to_string(options.hop_ms()) +
               " is not from " + std::to_string(kMinAudioEmbeddingHopMs) + " to " +
               std::to_string(window_ms) + ", the window of model '" + model.id() + "'";
    }
    settings.hop_samples = static_cast<size_t>(settings.hop_ms * rate / 1000ULL);
    if (out != nullptr) {
        *out = settings;
    }
    return std::nullopt;
}

void AudioEmbeddingTotals::merge(const AudioEmbeddingTotals& other) {
    windows += other.windows;
    embedded_ms += other.embedded_ms;
}

void AudioEmbeddingTotals::fill(const AudioEmbeddingModel& model,
                                const AudioEmbeddingSettings& settings,
                                asrv1::AudioEmbeddingSummary* summary) const {
    summary->set_model(model.id());
    summary->set_window_count(windows);
    summary->set_dimensions(static_cast<uint32_t>(model.dimensions()));
    summary->set_embedded_duration_ms(embedded_ms);
    summary->set_hop_ms(settings.hop_ms);
    summary->set_sample_rate_hz(static_cast<uint32_t>(model.sample_rate()));
}

AudioEmbedder::AudioEmbedder(AudioEmbeddingModel& model, AudioEmbeddingSettings settings,
                             std::optional<uint32_t> channel, Sink sink)
    : model_(model),
      channel_(channel),
      sink_(std::move(sink)),
      windows_(model.window_samples(), settings.hop_samples,
               [this](std::span<const float> pcm, uint64_t start) { return emit(pcm, start); }) {}

bool AudioEmbedder::emit(std::span<const float> pcm, uint64_t start) {
    const std::vector<float> values = model_.embed(pcm);
    const uint64_t rate = model_.sample_rate();
    const uint64_t end = start + pcm.size();

    asrv1::AudioEmbeddingWindow window;
    window.set_index(next_index_++);
    window.set_start_ms(start * 1000ULL / rate);
    window.set_end_ms(end * 1000ULL / rate);
    window.set_model(model_.id());
    if (channel_.has_value()) {
        window.set_channel(*channel_);
    }
    window.mutable_values()->Add(values.begin(), values.end());

    totals_.windows++;
    totals_.embedded_ms = end * 1000ULL / rate;
    return sink_(window);
}

}  // namespace asr::engine
