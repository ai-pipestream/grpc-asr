#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "engine/ecapa_network.h"

namespace asr::engine {

// A speaker encoder: an ECAPA-TDNN (engine/ecapa_network.h) whose output is
// the embedding of a window, a vector that is close for two windows of one
// voice and far for two voices.
//
// embed() is safe to call from several streams; inferences are serialized.
class SpeakerEmbeddingModel {
  public:
    // Loads `weights_path` (embedding_model.ckpt) on `device`. Throws as
    // EcapaNetwork does.
    SpeakerEmbeddingModel(std::string id, const std::string& weights_path,
                          const AudioModelDevice& device, int threads, EcapaConfig config = {});

    const std::string& id() const { return id_; }
    // Sample rate the model hears, in hertz. Always the service's model rate.
    size_t sample_rate() const { return network_.sample_rate(); }
    // Samples of one window: the only length the network runs at.
    size_t window_samples() const { return network_.window_samples(); }
    // Values of an embedding.
    size_t dimensions() const { return network_.outputs(); }

    // The embedding of one window of mono PCM at sample_rate(): 1 to
    // window_samples() samples, a shorter window repeated to fill the
    // window. The vector is the network's output as it is, not scaled to
    // unit length; two embeddings are compared by cosine similarity.
    // Throws std::invalid_argument on an empty or over-long window and
    // std::runtime_error when the graph cannot be computed.
    std::vector<float> embed(std::span<const float> pcm);

    const std::string& device_label() const { return network_.device_label(); }
    uint64_t weights_bytes() const { return network_.weights_bytes(); }
    uint64_t compute_bytes() const { return network_.compute_bytes(); }
    const StagePlacement& warmup_placement() const { return network_.warmup_placement(); }
    uint64_t off_device_nodes() const { return network_.off_device_nodes(); }
    uint64_t warmup_ms() const { return network_.warmup_ms(); }

  private:
    std::string id_;
    EcapaNetwork network_;
};

}  // namespace asr::engine
