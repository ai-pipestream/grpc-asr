#include "engine/speaker_embedding_model.h"

#include <chrono>
#include <optional>
#include <utility>

#include "metrics.h"

namespace asr::engine {

SpeakerEmbeddingModel::SpeakerEmbeddingModel(std::string id, const std::string& weights_path,
                                             const AudioModelDevice& device, int threads,
                                             EcapaConfig config)
    : id_(std::move(id)),
      network_("speaker embedding model '" + id_ + "'", weights_path, "", device, threads,
               std::move(config), std::nullopt) {}

std::vector<float> SpeakerEmbeddingModel::embed(std::span<const float> pcm) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> embedding = network_.run(pcm);
    metrics_record_speaker_embedding_window(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             start)
            .count()));
    return embedding;
}

}  // namespace asr::engine
