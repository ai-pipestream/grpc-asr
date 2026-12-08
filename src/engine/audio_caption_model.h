#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <atomic>
#include <mutex>
#include <set>
#include <span>
#include <string>

#include "engine/audio_graph_runtime.h"
#include "engine/placement.h"

struct llama_model;
struct llama_context;
struct llama_sampler;
struct mtmd_context;

namespace asr::engine {

// One description of a stretch of audio.
struct AudioCaption {
    // What the model wrote, as UTF-8, without the tokens that frame a turn.
    std::string text;
    // Tokens the audio and the frame around it took in the model's context.
    uint32_t prompt_tokens = 0;
    // Tokens the model wrote.
    uint32_t generated_tokens = 0;
    // True when the model was still writing at the token limit, so `text`
    // stops mid-thought.
    bool truncated = false;
    // True when `stop` ended the inference; `text` is what was written
    // until then.
    bool stopped = false;
};

// Sizes of the text model's context for one caption. The defaults hold a
// 60 s window (13 audio tokens per second), the frame around it and the
// longest caption a request may ask for.
struct AudioCaptionLimits {
    uint32_t context_tokens = 4096;
    // The longest stretch one inference takes, in samples at sample_rate().
    size_t max_window_samples = 60 * 16000;
    // The most tokens one caption may be asked to run to.
    uint32_t max_tokens = 1024;
};

// An audio captioner: an audio encoder in front of a text model, which
// writes a description of what it hears (speech, sounds, music, setting).
// It runs on llama.cpp and libmtmd, on the ggml whisper.cpp brought, so on
// the device the server's backend selects.
//
// The files are GGUF: the text model, and the audio encoder with its
// projection into the text model (llama.cpp calls that file the mmproj).
// Like every model here, a requested device is used or the model does not
// load: construction runs a warmup caption and fails unless every compute
// node of the audio encoder ran on the device, and every node of the text
// model except the token lookups. llama.cpp keeps a model's token table in
// host memory and reads the rows for the tokens of a step from it there (a
// gather of a few rows, GET_ROWS on the CPU backend); that is the one
// stated exception, counted as host_lookup_nodes, and anything else off the
// device is refused at startup and counted afterwards.
//
// Thread safe: one inference runs at a time.
class AudioCaptionModel {
  public:
    // Throws std::invalid_argument when a file is not a model this class
    // can run (not GGUF, no audio input, another sample rate), and
    // std::runtime_error when the device cannot hold or run it.
    AudioCaptionModel(std::string id, const std::string& model_path,
                      const std::string& projector_path, const AudioModelDevice& device,
                      int threads, AudioCaptionLimits limits = {});
    ~AudioCaptionModel();

    AudioCaptionModel(const AudioCaptionModel&) = delete;
    AudioCaptionModel& operator=(const AudioCaptionModel&) = delete;

    const std::string& id() const { return id_; }
    // The sample rate of the mono PCM caption() takes.
    size_t sample_rate() const { return sample_rate_; }
    const AudioCaptionLimits& limits() const { return limits_; }

    // Describes `pcm` (mono, sample_rate() Hz, -1 to 1). `stop`, when set,
    // is asked before every token; true ends the inference. Throws
    // std::invalid_argument when `pcm` is empty or longer than
    // limits().max_window_samples or `max_tokens` is zero or above
    // limits().max_tokens, std::runtime_error when the inference fails.
    AudioCaption caption(std::span<const float> pcm, uint32_t max_tokens,
                         const std::function<bool()>& stop = {});

    const std::string& device_label() const { return device_.label; }
    // Bytes of the model on the device: weights, and context plus working
    // memory.
    uint64_t weights_bytes() const { return weights_bytes_; }
    uint64_t compute_bytes() const { return compute_bytes_; }
    // Bytes of the model in host memory beside that (the token table).
    uint64_t host_bytes() const { return host_bytes_; }
    // The warmup caption: nodes that compute something, how many ran on the
    // device, and how many were token lookups on the host.
    size_t compute_nodes() const { return compute_nodes_; }
    size_t compute_nodes_on_device() const { return on_device_nodes_; }
    size_t host_lookup_nodes() const { return host_lookup_nodes_; }
    // Compute nodes other than token lookups that ran off the device since
    // startup.
    uint64_t off_device_nodes() const { return off_device_.load(); }

  private:
    struct Seen {
        StagePlacement audio;
        StagePlacement text;
    };
    static void observe(void* user, const char* stage, ggml_backend_sched_t sched,
                        ggml_cgraph* graph);
    AudioCaption run(std::span<const float> pcm, uint32_t max_tokens,
                     const std::function<bool()>& stop, Seen* seen);
    // The off-device nodes of `seen` that are not token lookups, as
    // "<n> x <OP> on <backend>" joined by "; "; empty when there are none.
    // `lookups` receives the token lookups.
    std::string strays(const Seen& seen, size_t* lookups) const;
    void account(const Seen& seen);

    std::string id_;
    AudioModelDevice device_;
    AudioCaptionLimits limits_;
    int threads_ = 1;
    size_t sample_rate_ = 0;
    ggml_backend_dev_t required_device_ = nullptr;
    llama_model* model_ = nullptr;
    llama_context* context_ = nullptr;
    llama_sampler* sampler_ = nullptr;
    mtmd_context* media_ = nullptr;
    uint64_t weights_bytes_ = 0;
    uint64_t compute_bytes_ = 0;
    uint64_t host_bytes_ = 0;
    size_t compute_nodes_ = 0;
    size_t on_device_nodes_ = 0;
    size_t host_lookup_nodes_ = 0;
    std::atomic<uint64_t> off_device_{0};
    // Under the lock that serializes inferences (audio_caption_model.cpp).
    std::set<std::string> reported_;
    Seen* observing_ = nullptr;
};

}  // namespace asr::engine
