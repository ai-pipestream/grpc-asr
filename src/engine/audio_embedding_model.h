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

// The sizes of a CLAP audio tower: an HTSAT (a Swin transformer over a
// log-mel spectrogram folded into a square image) and the projection into
// the space it shares with CLAP's text tower. The defaults are
// laion/clap-htsat-unfused, from its config.json and
// preprocessor_config.json.
struct HtsatConfig {
    // The model hears 48 kHz audio, three times the service's model rate.
    size_t sample_rate = 48000;
    // Samples of one window: 10 s.
    size_t window_samples = 480000;
    // The log-mel front end: a 1024-point transform every 480 samples, 64
    // bands on Slaney's scale from 50 Hz to 14 kHz.
    size_t n_fft = 1024;
    size_t hop = 480;
    size_t n_mels = 64;
    double f_min = 50.0;
    double f_max = 14000.0;
    // The side of the square image the spectrogram is folded into: the
    // time axis is stretched to spec_size * spec_size / n_mels frames and
    // cut into spec_size / n_mels pieces that are stacked along frequency.
    size_t spec_size = 256;
    // The image is cut into patch_size by patch_size patches, one token
    // each.
    size_t patch_size = 4;
    // Tokens attend within windows of window by window tokens.
    size_t window = 8;
    // Channels of the first stage; each later stage has twice as many over
    // a quarter of the tokens.
    size_t embed_dim = 96;
    // Blocks and attention heads of each stage.
    std::vector<size_t> depths = {2, 2, 6, 2};
    std::vector<size_t> heads = {4, 8, 16, 32};
    // The block MLP's hidden width is mlp_ratio times its channels.
    size_t mlp_ratio = 4;
    // Values of an embedding.
    size_t projection = 512;
};

// An audio encoder whose embeddings live in the same space as the
// embeddings its text tower gives to descriptions of sounds, so audio can
// be found by a text query: CLAP's audio tower, read from the publisher's
// PyTorch checkpoint (as data: engine/torch_checkpoint.h) and run as one
// ggml graph on the device. The text tower is not loaded.
//
// The log-mel front end, the normalization of its bands and the folding
// into an image run on the CPU, as Whisper's mel front end does. Patch
// embedding, every transformer block, the pooling and the projection run on
// the device; a warmup inference must place every compute node there.
//
// embed() is safe to call from several streams; inferences are serialized.
class AudioEmbeddingModel {
  public:
    // Loads the audio tower from `weights_path` (pytorch_model.bin) on
    // `device`. Throws std::invalid_argument when the file is not a
    // checkpoint this reader takes or its tensors are not those of `config`,
    // and std::runtime_error when the device cannot be opened, has no room,
    // or does not run the whole graph.
    AudioEmbeddingModel(std::string id, const std::string& weights_path,
                        const AudioModelDevice& device, int threads, HtsatConfig config = {});
    ~AudioEmbeddingModel();

    AudioEmbeddingModel(const AudioEmbeddingModel&) = delete;
    AudioEmbeddingModel& operator=(const AudioEmbeddingModel&) = delete;

    const std::string& id() const;
    // Sample rate the model hears, in hertz: 48000 for CLAP, not the
    // service's model rate.
    size_t sample_rate() const;
    // Samples of one window at sample_rate(): the only length the network
    // runs at.
    size_t window_samples() const;
    // Values of an embedding.
    size_t dimensions() const;

    // The embedding of one window of mono PCM at sample_rate(): 1 to
    // window_samples() samples. A shorter window is repeated as often as it
    // fits whole and the rest left silent, which is how the model's own
    // preprocessing fills its input. The vector has unit length: the dot
    // product of two embeddings, or of one and a text embedding of the same
    // model, is their cosine similarity. Throws std::invalid_argument on an
    // empty or over-long window and std::runtime_error when the graph
    // cannot be computed.
    std::vector<float> embed(std::span<const float> pcm);

    const std::string& device_label() const;
    uint64_t weights_bytes() const;
    uint64_t compute_bytes() const;
    const StagePlacement& warmup_placement() const;
    uint64_t off_device_nodes() const;
    uint64_t warmup_ms() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace asr::engine
