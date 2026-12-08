#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/placement.h"
#include "ggml-backend.h"

namespace asr::engine {

// Architecture and labels of a CED audio tagger, read from the config.json
// published beside its weights.
struct CedConfig {
    size_t embed_dim = 0;
    size_t depth = 0;
    size_t num_heads = 0;
    size_t mlp_hidden = 0;
    size_t n_mels = 0;
    size_t patch_size = 0;
    // Longest input in mel frames; longer audio is cut into windows.
    size_t target_length = 0;
    size_t n_fft = 0;
    size_t hop = 0;
    double f_min = 0.0;
    double f_max = 0.0;
    // Class names in class-index order.
    std::vector<std::string> labels;
};

// Parses and checks a CED config.json. Throws std::invalid_argument naming
// `origin` and the first setting this implementation cannot run: it runs
// the published CED models (mean pooling, 16 by 16 patches without
// overlap, a centered STFT), not every model the reference code can
// describe.
CedConfig parse_ced_config(std::string_view json, const std::string& origin);

// The device an audio model must run on, and the words for it.
struct AudioModelDevice {
    // The ggml device every compute node of the model must run on. nullptr
    // means the ggml CPU backend, which is the cpu backend's explicit
    // choice and never a stand-in for another device.
    ggml_backend_dev_t device = nullptr;
    // For GetServiceInfo and logs: "CUDA0 (NVIDIA GeForce RTX 4080 SUPER)",
    // "OpenVINO GPU (Intel(R) Arc(TM) ...)", "CPU".
    std::string label;
    // The setting that asked for it, for error messages:
    // "GRPC_ASR_BACKEND=cuda".
    std::string requirement;
};

// A CED audio event tagger (ViT over log-mel patches) on ggml: the published
// safetensors weights are read as they are and uploaded to the device, and
// each window is one graph on ggml's scheduler, the same way Whisper runs
// here. The log-mel front end and the per-band input normalization run on
// the CPU; every node of the transformer and of the classifier runs on the
// device, and a warmup inference at construction proves it or the
// constructor throws.
//
// score() is safe to call from several streams; inferences are serialized.
class AudioEventModel {
  public:
    // Loads `weights_path` (model.safetensors) with the architecture and
    // labels of `config_path` (config.json), on `device`. Throws
    // std::invalid_argument when a file is missing or malformed or does not
    // describe a CED model this code runs, and std::runtime_error when the
    // device cannot be opened or a compute node of the warmup inference ran
    // anywhere else.
    AudioEventModel(std::string id, const std::string& weights_path,
                    const std::string& config_path, const AudioModelDevice& device, int threads);
    ~AudioEventModel();

    AudioEventModel(const AudioEventModel&) = delete;
    AudioEventModel& operator=(const AudioEventModel&) = delete;

    const std::string& id() const;
    // Class names in class-index order.
    const std::vector<std::string>& labels() const;
    // Sample rate the model hears, in hertz. Always the service's model rate.
    size_t sample_rate() const;
    // Most samples one score() call takes: the model's longest input.
    size_t window_samples() const;

    // The probability of every class for one window of mono PCM at
    // sample_rate(): 1 to window_samples() samples. A window shorter than
    // one patch of the model is padded with silence to that length.
    // Throws std::invalid_argument on an empty or over-long window and
    // std::runtime_error when the graph cannot be computed.
    std::vector<float> score(std::span<const float> pcm);

    const std::string& device_label() const;
    // Bytes of weights on the device.
    uint64_t weights_bytes() const;
    // Bytes of working memory reserved on the device for a full window.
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
