#include "engine/audio_graph_runtime.h"

#include <algorithm>
#include <print>
#include <stdexcept>
#include <utility>

#include "metrics.h"

namespace asr::engine {

AudioGraphRuntime::AudioGraphRuntime(std::string what, const AudioModelDevice& device, int threads)
    : what_(std::move(what)), device_(device), threads_(std::max(1, threads)) {
    cpu_backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu_backend_ == nullptr) {
        throw std::runtime_error(what_ + ": ggml's CPU backend did not start");
    }
    if (device_.device == nullptr) {
        main_backend_ = cpu_backend_;
    } else {
        main_backend_ = ggml_backend_dev_init(device_.device, nullptr);
        if (main_backend_ == nullptr) {
            ggml_backend_free(cpu_backend_);
            cpu_backend_ = nullptr;
            throw std::runtime_error(device_.requirement + ": " + what_ + " could not open " +
                                     device_.label + "; nothing runs on the CPU instead");
        }
    }
    required_device_ = ggml_backend_get_device(main_backend_);
}

AudioGraphRuntime::~AudioGraphRuntime() {
    if (sched_ != nullptr) {
        ggml_backend_sched_free(sched_);
    }
    if (weights_buffer_ != nullptr) {
        ggml_backend_buffer_free(weights_buffer_);
    }
    if (weights_ctx_ != nullptr) {
        ggml_free(weights_ctx_);
    }
    if (main_backend_ != nullptr && main_backend_ != cpu_backend_) {
        ggml_backend_free(main_backend_);
    }
    if (cpu_backend_ != nullptr) {
        ggml_backend_free(cpu_backend_);
    }
}

void AudioGraphRuntime::begin_weights(size_t tensor_count) {
    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() * tensor_count;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    weights_ctx_ = ggml_init(params);
    if (weights_ctx_ == nullptr) {
        throw std::runtime_error(what_ + ": ggml context failed");
    }
}

ggml_tensor* AudioGraphRuntime::weight_1d(const std::string& name, size_t n) {
    ggml_tensor* tensor =
        ggml_new_tensor_1d(weights_ctx_, GGML_TYPE_F32, static_cast<int64_t>(n));
    ggml_set_name(tensor, name.c_str());
    return tensor;
}

ggml_tensor* AudioGraphRuntime::weight_2d(const std::string& name, size_t rows, size_t cols) {
    ggml_tensor* tensor = ggml_new_tensor_2d(weights_ctx_, GGML_TYPE_F32,
                                             static_cast<int64_t>(cols),
                                             static_cast<int64_t>(rows));
    ggml_set_name(tensor, name.c_str());
    return tensor;
}

ggml_tensor* AudioGraphRuntime::weight_4d(const std::string& name, size_t n0, size_t n1,
                                          size_t n2, size_t n3) {
    ggml_tensor* tensor = ggml_new_tensor_4d(
        weights_ctx_, GGML_TYPE_F32, static_cast<int64_t>(n0), static_cast<int64_t>(n1),
        static_cast<int64_t>(n2), static_cast<int64_t>(n3));
    ggml_set_name(tensor, name.c_str());
    return tensor;
}

void AudioGraphRuntime::allocate_weights() {
    weights_buffer_ = ggml_backend_alloc_ctx_tensors(weights_ctx_, main_backend_);
    if (weights_buffer_ == nullptr) {
        throw std::runtime_error(device_.requirement + ": " + what_ +
                                 " could not allocate its weights on " + device_.label);
    }
    ggml_backend_buffer_set_usage(weights_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    weights_bytes_ = ggml_backend_buffer_get_size(weights_buffer_);
}

void AudioGraphRuntime::upload(ggml_tensor* tensor, std::span<const float> values) const {
    if (tensor->type != GGML_TYPE_F32 || values.size_bytes() != ggml_nbytes(tensor)) {
        throw std::logic_error(what_ + ": weight size mismatch for " + std::string(tensor->name));
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, values.size_bytes());
}

void AudioGraphRuntime::create_scheduler(size_t max_nodes,
                                         const std::function<void(Graph&)>& build) {
    max_nodes_ = max_nodes;
    graph_meta_.resize(ggml_tensor_overhead() * max_nodes +
                       ggml_graph_overhead_custom(max_nodes, false));
    std::vector<ggml_backend_t> backends{main_backend_};
    if (cpu_backend_ != main_backend_) {
        backends.push_back(cpu_backend_);
    }
    sched_ = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()),
                                    max_nodes, false, true);
    if (sched_ == nullptr) {
        throw std::runtime_error(what_ + ": ggml scheduler failed");
    }
    Graph full = begin_graph();
    build(full);
    const bool reserved = ggml_backend_sched_reserve(sched_, full.graph);
    end_graph(full);
    if (!reserved) {
        throw std::runtime_error(device_.requirement + ": " + what_ +
                                 " could not reserve its working memory on " + device_.label);
    }
    compute_bytes_ = ggml_backend_sched_get_buffer_size(sched_, main_backend_);
    ggml_backend_sched_reset(sched_);
}

AudioGraphRuntime::Graph AudioGraphRuntime::begin_graph() {
    ggml_init_params params{};
    params.mem_size = graph_meta_.size();
    params.mem_buffer = graph_meta_.data();
    params.no_alloc = true;
    Graph g;
    g.ctx = ggml_init(params);
    if (g.ctx == nullptr) {
        throw std::runtime_error(what_ + ": graph context failed");
    }
    g.graph = ggml_new_graph_custom(g.ctx, max_nodes_, false);
    return g;
}

void AudioGraphRuntime::end_graph(Graph& graph) {
    if (graph.ctx != nullptr) {
        ggml_free(graph.ctx);
        graph.ctx = nullptr;
        graph.graph = nullptr;
    }
}

void AudioGraphRuntime::set_threads() {
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched_); i++) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched_, i);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto* set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_n_threads != nullptr) {
            set_n_threads(backend, threads_);
        }
    }
}

void AudioGraphRuntime::compute(Graph& graph, const std::function<void()>& set_inputs,
                                const std::function<void()>& read_outputs,
                                StagePlacement* seen) {
    try {
        if (!ggml_backend_sched_alloc_graph(sched_, graph.graph)) {
            throw std::runtime_error(what_ + ": could not allocate the graph on " + device_.label);
        }
        set_inputs();
        set_threads();
        if (ggml_backend_sched_graph_compute(sched_, graph.graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(what_ + ": inference failed on " + device_.label);
        }
        // The scheduler's node placement is gone after the reset below.
        record_graph_placement(*seen, required_device_, sched_, graph.graph);
        read_outputs();
    } catch (...) {
        ggml_backend_sched_reset(sched_);
        throw;
    }
    ggml_backend_sched_reset(sched_);
}

void AudioGraphRuntime::require_whole_placement(const StagePlacement& warmup) {
    if (warmup.compute_nodes == 0 || warmup.on_device != warmup.compute_nodes) {
        std::string strays;
        for (const auto& [op_on_backend, count] : warmup.elsewhere) {
            strays += (strays.empty() ? "" : "; ") + std::to_string(count) + " x " + op_on_backend;
        }
        throw std::runtime_error(
            device_.requirement + ": " + what_ + " does not run completely on " + device_.label +
            ": " + (strays.empty() ? std::string("the graph has no compute nodes") : strays) +
            " (compute nodes on the device: " + std::to_string(warmup.on_device) + "/" +
            std::to_string(warmup.compute_nodes) + ")");
    }
}

void AudioGraphRuntime::account(const StagePlacement& seen) {
    for (const auto& [op_on_backend, count] : seen.elsewhere) {
        off_device_ += count;
        metrics_add_audio_model_off_device_nodes(count);
        if (reported_.insert(op_on_backend).second) {
            std::println(stderr,
                         "grpc-asr placement: {} ran {} outside {}; "
                         "grpc_asr_audio_model_off_device_nodes_total counts every such node",
                         what_, op_on_backend, device_.label);
        }
    }
}

}  // namespace asr::engine
