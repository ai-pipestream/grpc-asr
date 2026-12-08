#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "engine/audio_graph_runtime.h"
#include "engine/placement.h"

namespace asr::engine {

// Sizes of an ECAPA-TDNN speaker encoder as SpeechBrain builds it
// (speechbrain.lobes.models.ECAPA_TDNN): a convolution over filterbank
// frames, three squeeze-excitation Res2Net blocks, their outputs aggregated
// and pooled over time with attention into one vector. The defaults are
// speechbrain/spkrec-ecapa-voxceleb's hyperparams.yaml.
struct EcapaConfig {
    // Filterbank bands per frame.
    size_t n_mels = 80;
    // Width of the first convolution and of each block.
    size_t channels = 1024;
    size_t first_kernel = 5;
    // One block per entry: the dilation of its 3-tap convolutions.
    std::vector<size_t> dilations = {2, 3, 4};
    // Groups a block's channels are split into (Res2Net scale).
    size_t res2net_scale = 8;
    size_t se_channels = 128;
    // Width after the blocks' outputs are aggregated.
    size_t mfa_channels = 3072;
    size_t attention_channels = 128;
    // Values of the embedding.
    size_t embedding = 192;
    // Samples of the one window length the model runs at: 3 s.
    size_t window_samples = 48000;
};

// An ECAPA-TDNN speaker encoder on ggml: the publisher's PyTorch checkpoint
// is read as data (engine/torch_checkpoint.h) and uploaded to the device,
// and each window is one graph on ggml's scheduler, the same way Whisper
// and the audio event tagger run here. The filterbank front end and the
// per-clip mean normalization run on the CPU; every node of the network
// runs on the device, and a warmup inference at construction proves it or
// the constructor throws.
//
// The model runs at one window length. A convolution of the network pads
// its input by reflection at both ends of the clip, so a clip padded to a
// longer graph would not get the embedding it gets alone; a graph per clip
// length is a compiled model per length on some devices. One length gives
// the reference's embedding for that length and one graph. A clip shorter
// than the window is repeated until it fills it.
//
// embed() is safe to call from several streams; inferences are serialized.
class SpeakerEmbeddingModel {
  public:
    // Loads `weights_path` (embedding_model.ckpt) on `device`. Throws
    // std::invalid_argument when the file is missing or malformed or does
    // not hold the tensors of `config`, and std::runtime_error when the
    // device cannot be opened or a compute node of the warmup inference ran
    // anywhere else.
    SpeakerEmbeddingModel(std::string id, const std::string& weights_path,
                          const AudioModelDevice& device, int threads, EcapaConfig config = {});
    ~SpeakerEmbeddingModel();

    SpeakerEmbeddingModel(const SpeakerEmbeddingModel&) = delete;
    SpeakerEmbeddingModel& operator=(const SpeakerEmbeddingModel&) = delete;

    const std::string& id() const;
    // Sample rate the model hears, in hertz. Always the service's model rate.
    size_t sample_rate() const;
    // Samples of one window: the only length the network runs at.
    size_t window_samples() const;
    // Values of an embedding.
    size_t dimensions() const;

    // The embedding of one window of mono PCM at sample_rate(): 1 to
    // window_samples() samples, a shorter window repeated to fill the
    // window. The vector is the network's output as it is, not scaled to
    // unit length; two embeddings are compared by cosine similarity.
    // Throws std::invalid_argument on an empty or over-long window and
    // std::runtime_error when the graph cannot be computed.
    std::vector<float> embed(std::span<const float> pcm);

    const std::string& device_label() const;
    // Bytes of weights on the device.
    uint64_t weights_bytes() const;
    // Bytes of working memory reserved on the device for a window.
    uint64_t compute_bytes() const;
    // Node placement of the warmup inference: on_device == compute_nodes.
    const StagePlacement& warmup_placement() const;
    // Compute nodes that ran off the device after construction. 0 is the
    // only healthy value; also exported as
    // grpc_asr_audio_model_off_device_nodes_total.
    uint64_t off_device_nodes() const;
    // Wall time of the warmup inference, compile included.
    uint64_t warmup_ms() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace asr::engine
