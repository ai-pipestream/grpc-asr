#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

#include "config.h"
#include "ggml-backend.h"

struct whisper_context;
struct whisper_state;

namespace asr::engine {

class PlacementRecorder;

// Thrown when every state of a model stayed busy until the queue deadline.
// The service maps this to RESOURCE_EXHAUSTED.
class QueueTimeout : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// Lists the model names a models directory serves with zero configuration:
// every ggml-*.bin weight file, minus the OpenVINO encoder IR payloads
// (ggml-<name>-encoder-openvino.bin) that live next to converted weights.
// Throws std::invalid_argument when the directory cannot be listed or holds
// no weight files.
std::vector<std::string> discover_models(const std::string& models_dir);

// Loads every configured whisper model once at startup (weights are shared
// per model via one whisper_context) and hands out per-transcription
// whisper_states from a bounded free-list. Any load or backend failure
// throws, so a misconfigured process never comes up half-working.
class ModelPool {
  public:
    // Verifies the requested backend actually exists in this build/host
    // (fail loud, never fall back), then loads the models. Prints one line
    // per decision, gRParse-style.
    explicit ModelPool(const Config& config);
    ~ModelPool();

    ModelPool(const ModelPool&) = delete;
    ModelPool& operator=(const ModelPool&) = delete;

    // A checked-out (context, state) pair. Returns the state to the pool
    // on destruction. The context is shared and must be treated as
    // read-only model weights.
    class Lease {
      public:
        Lease(ModelPool* pool, const std::string& model, whisper_context* ctx,
              whisper_state* state)
            : pool_(pool), model_(model), ctx_(ctx), state_(state) {}
        ~Lease();
        Lease(Lease&& other) noexcept
            : pool_(other.pool_), model_(other.model_), ctx_(other.ctx_), state_(other.state_) {
            other.pool_ = nullptr;
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease& operator=(Lease&&) = delete;

        whisper_context* context() const { return ctx_; }
        whisper_state* state() const { return state_; }

      private:
        ModelPool* pool_;
        std::string model_;
        whisper_context* ctx_;
        whisper_state* state_;
    };

    // True when the model name was loaded at startup.
    std::string model_hash(const std::string& model) const;

    bool has_model(const std::string& model) const;

    // False for an English-only model (tiny.en, base.en, ...): it has no
    // language tokens and no translate task. Read from the weights at load.
    // The caller must have checked has_model first; unknown names throw.
    bool multilingual(const std::string& model) const;

    // Blocks until a state for the model is free, the stream's stop fires
    // (throws Cancelled), or the deadline passes (throws QueueTimeout); the
    // default deadline waits as long as stop allows. The caller must have
    // checked has_model first; unknown names throw.
    Lease acquire(const std::string& model, std::stop_token stop = {},
                  std::chrono::steady_clock::time_point deadline =
                      std::chrono::steady_clock::time_point::max());

    // Loaded model names, for GetServiceInfo.
    std::vector<std::string> model_names() const;

    // The verified backend name: "cuda", "openvino", or "cpu".
    const std::string& backend() const { return backend_; }

    // Where Whisper runs, for logs, as read back from ggml: "full graph on
    // CUDA0 (<card name>)", "full graph on OpenVINO GPU (<device name>)",
    // "encoder on OpenVINO GPU (<device name>), decoder on CPU", "full graph
    // on CPU".
    const std::string& placement() const { return placement_; }

    // The ggml device the backend selects, which every graph of every model
    // in this process must run on: the CUDA device under cuda, ggml's
    // OpenVINO device under openvino in full mode. nullptr under cpu, and
    // under openvino in encoder mode, which starts no ggml device.
    ggml_backend_dev_t compute_device() const { return compute_device_; }
    // That device for people: "CUDA0 (<card name>)", "OpenVINO GPU (<device
    // name>)", or "CPU" when compute_device() is nullptr under cpu. Empty
    // under openvino in encoder mode.
    const std::string& compute_device_label() const { return compute_device_label_; }
    // The setting that selected it, for error messages:
    // "GRPC_ASR_BACKEND=cuda".
    const std::string& compute_device_requirement() const { return compute_device_requirement_; }
    // Where that device sits on the PCI bus ("0000:03:00.0") under openvino
    // in full mode on a GPU; empty otherwise. A model ggml's OpenVINO
    // backend cannot run finds the same card's Vulkan device by it.
    const std::string& compute_device_pci() const { return compute_device_pci_; }

    // Whisper compute nodes that ran outside the selected device since
    // startup finished (cuda and OpenVINO full mode; startup itself fails on
    // any). 0 is the only healthy value. Also exported as
    // grpc_asr_whisper_off_device_nodes_total.
    uint64_t off_device_nodes() const;

    // True when GRPC_ASR_WARMUP ran 1 s of silence through every state at boot.
    bool warmed_up() const { return warmed_up_; }
    uint64_t warmup_ms() const { return warmup_ms_; }

  private:
    friend class Lease;
    void release(const std::string& model, whisper_state* state);

    struct Entry;
    // Declared before entries_ so the states are freed while the observer
    // is still installed, never the other way round.
    std::unique_ptr<PlacementRecorder> recorder_;
    std::string backend_;
    std::string placement_;
    ggml_backend_dev_t compute_device_ = nullptr;
    std::string compute_device_label_;
    std::string compute_device_requirement_;
    std::string compute_device_pci_;
    bool warmed_up_ = false;
    uint64_t warmup_ms_ = 0;
    std::map<std::string, std::unique_ptr<Entry>> entries_;
};

}  // namespace asr::engine
