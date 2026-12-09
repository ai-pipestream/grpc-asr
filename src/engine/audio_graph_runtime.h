#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "engine/placement.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace asr::engine {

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

// What every audio model that runs as a ggml graph shares: the backend of
// the device it must run on, its weights in a buffer on that device, a
// scheduler that computes one graph at a time, and the account of where the
// nodes of each computed graph ran.
//
// A model builds one graph of a fixed size and computes it for every input:
// ggml's OpenVINO backend compiles a model per input shape, keeps each for
// the life of the process with its own copy of the weights on the device,
// and tells two graphs of one model apart only by node count and end names.
// Inputs of other sizes are padded and masked in the graph, not given a
// graph of their own.
//
// Not thread safe: the owning model serializes its inferences.
class AudioGraphRuntime {
  public:
    // `what` names the model in messages: "audio event model 'ced-tiny'".
    // Opens the device's backend; throws std::runtime_error when it cannot.
    AudioGraphRuntime(std::string what, const AudioModelDevice& device, int threads);
    ~AudioGraphRuntime();

    AudioGraphRuntime(const AudioGraphRuntime&) = delete;
    AudioGraphRuntime& operator=(const AudioGraphRuntime&) = delete;

    // Weights: declare every tensor, allocate them on the device, upload.
    // Every weight needs a name of its own: ggml's OpenVINO backend keys the
    // constants of a graph by tensor name, and weights that share one all
    // read the first.
    void begin_weights(size_t tensor_count);
    ggml_tensor* weight_1d(const std::string& name, size_t n);
    // A PyTorch [rows, cols] matrix: ggml counts the fastest dimension first.
    ggml_tensor* weight_2d(const std::string& name, size_t rows, size_t cols);
    // A constant of four dimensions in ggml's own order, fastest first.
    ggml_tensor* weight_4d(const std::string& name, size_t n0, size_t n1, size_t n2, size_t n3);
    // Throws std::runtime_error when the device has no room.
    void allocate_weights();
    void upload(ggml_tensor* tensor, std::span<const float> values) const;

    // A graph under construction, in the runtime's own metadata buffer. Only
    // one exists at a time; end_graph() releases it.
    struct Graph {
        ggml_context* ctx = nullptr;
        ggml_cgraph* graph = nullptr;
    };
    // Sizes the metadata buffer and the scheduler for graphs of up to
    // `max_nodes` nodes, and reserves the working memory of the graph
    // `build` returns on the device. Throws std::runtime_error when the
    // device has no room.
    void create_scheduler(size_t max_nodes, const std::function<void(Graph&)>& build);
    Graph begin_graph();
    void end_graph(Graph& graph);

    // Computes `graph` after `set_inputs` filled its input tensors, counts
    // where its nodes ran into `seen`, then lets `read_outputs` read the
    // results. Throws std::runtime_error when the graph cannot be allocated
    // or computed; the scheduler is reset either way.
    void compute(Graph& graph, const std::function<void()>& set_inputs,
                 const std::function<void()>& read_outputs, StagePlacement* seen);

    // Throws std::runtime_error naming every stray node unless `warmup`
    // shows a graph whose compute nodes all ran on the device. Arms the
    // off-device account below.
    void require_whole_placement(const StagePlacement& warmup);
    // Adds the nodes of `seen` that ran off the device to the model's
    // account and to grpc_asr_audio_model_off_device_nodes_total, and logs
    // each kind once.
    void account(const StagePlacement& seen);

    const AudioModelDevice& device() const { return device_; }
    const std::string& what() const { return what_; }
    uint64_t weights_bytes() const { return weights_bytes_; }
    uint64_t compute_bytes() const { return compute_bytes_; }
    uint64_t off_device_nodes() const { return off_device_; }

  private:
    void set_threads();

    std::string what_;
    AudioModelDevice device_;
    int threads_ = 1;
    // The backend the model's weights and nodes live on (the device's, or
    // the CPU backend under the cpu backend) and the CPU backend ggml's
    // scheduler requires as its last entry (the same object on CPU).
    ggml_backend_t main_backend_ = nullptr;
    ggml_backend_t cpu_backend_ = nullptr;
    ggml_backend_dev_t required_device_ = nullptr;
    ggml_context* weights_ctx_ = nullptr;
    ggml_backend_buffer_t weights_buffer_ = nullptr;
    ggml_backend_sched_t sched_ = nullptr;
    std::vector<uint8_t> graph_meta_;
    size_t max_nodes_ = 0;
    uint64_t weights_bytes_ = 0;
    uint64_t compute_bytes_ = 0;
    uint64_t off_device_ = 0;
    std::set<std::string> reported_;
};

}  // namespace asr::engine
