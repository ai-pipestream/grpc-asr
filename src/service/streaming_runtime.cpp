#include "service/streaming_runtime.h"
#include <grpcpp/server_builder.h>
#include "failure_report.h"
#include "metrics.h"
#include "parakeet_model.h"
#include <cstdlib>
#include <fstream>
#include <print>
namespace asr {
namespace {
std::string env(const char* name, std::string fallback = {}) {
  const char* value = std::getenv(name);
  return value && *value ? value : fallback;
}
std::string weights(const std::string& path, size_t cap) {
  if (path.empty()) return {};
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto length = file.tellg();
  if (!file || length <= 0 || static_cast<uint64_t>(length) > cap)
    throw std::runtime_error("invalid streaming model file: " + path);
  std::string data(static_cast<size_t>(length), '\0');
  file.seekg(0);
  if (!file.read(data.data(), length)) throw std::runtime_error("cannot read streaming model file");
  return data;
}
std::string joined(const std::vector<std::string>& lines) {
  std::string text;
  for (const auto& line : lines) text += (text.empty() ? "" : "; ") + line;
  return text;
}
}
void count_streaming_failures_in_metrics() {
  // The metric's labels are the streaming library's handler names, by index.
  static_assert(kStreamingFailureHandlerLabels.size() == ::media::failure_site_names.size());
  static_assert(kStreamingFailureHandlerLabels == ::media::failure_site_names);
  ::media::set_failure_observer([](::media::FailureSite site) noexcept {
    metrics_record_streaming_failure(static_cast<size_t>(site));
  });
}
StreamingRuntime::StreamingRuntime(engine::ModelPool& pool, const Config& config)
    : registry_({}, env("GRPC_ASR_MACHINE_ID")) {
  count_streaming_failures_in_metrics();
  const auto kind = env("GRPC_ASR_STREAM_BACKEND", "whisper");
  if (kind == "whisper") {
    const auto id = env("GRPC_ASR_STREAM_MODEL", pool.model_names().front());
    if (!pool.has_model(id)) throw std::invalid_argument("GRPC_ASR_STREAM_MODEL is not loaded in the pool");
    backend_ = std::make_unique<engine::StreamBackend>(pool, config, id);
  } else if (kind == "parakeet") {
    // Parakeet runs where GRPC_ASR_BACKEND puts Whisper, or the server does
    // not start (#35): on CUDA with every graph node on the device, on the
    // CPU when the CPU was asked for, and never under OpenVINO, which has no
    // qualified Parakeet path.
    if (pool.backend() == "openvino") {
      throw std::invalid_argument(
          "GRPC_ASR_STREAM_BACKEND=parakeet cannot run with GRPC_ASR_BACKEND=openvino: Parakeet "
          "has no qualified OpenVINO path; use GRPC_ASR_BACKEND=cuda or cpu");
    }
    if (pool.backend() == "metal") {
      throw std::invalid_argument(
          "GRPC_ASR_STREAM_BACKEND=parakeet cannot run with GRPC_ASR_BACKEND=metal: Parakeet "
          "has no qualified Metal path, and nothing runs on the CPU instead; use "
          "GRPC_ASR_STREAM_BACKEND=whisper or GRPC_ASR_BACKEND=cpu");
    }
    auto data = weights(env("GRPC_ASR_PARAKEET_MODEL_PATH"), UINT64_C(8589934592));
    const auto id = env("GRPC_ASR_STREAM_MODEL", "parakeet");
    if (pool.backend() == "cuda") {
      const engine::CudaGgmlDevice cuda = engine::find_cuda_ggml_device(config.cuda_device);
      parakeet_recorder_ = std::make_unique<engine::PlacementRecorder>(
          cuda.device, engine::RecordedModel::kParakeet);
      auto model = std::make_unique<::media::ParakeetModel>(
          std::span<const char>(data), id, config.threads,
          ::media::ParakeetDevice{.use_gpu = true, .gpu_index = cuda.gpu_index, .backend = "cuda"});
      if (!model->opened(cuda.device)) {
        throw std::runtime_error("GRPC_ASR_STREAM_BACKEND=parakeet: the Parakeet state did not open " +
                                 cuda.name + "; parakeet.cpp fell back to CPU");
      }
      model->warmup();
      const auto strays = parakeet_recorder_->violations();
      if (!strays.empty()) {
        throw std::runtime_error("GRPC_ASR_STREAM_BACKEND=parakeet: model '" + id +
                                 "' does not run completely on " + cuda.name + ": " + joined(strays) +
                                 " (compute nodes on the device: " + parakeet_recorder_->summary() +
                                 ")");
      }
      std::println("grpc-asr placement: {} (Parakeet) full graph on {} ({}); compute nodes on the "
                   "device: {}",
                   id, cuda.name, cuda.description, parakeet_recorder_->summary());
      parakeet_recorder_->take();
      // From here a node that leaves the device is counted in
      // grpc_asr_whisper_off_device_nodes_total and logged once.
      parakeet_recorder_->arm();
      backend_ = std::move(model);
    } else {
      backend_ = std::make_unique<::media::ParakeetModel>(std::span<const char>(data), id,
                                                          config.threads);
      std::println("grpc-asr placement: {} (Parakeet) full graph on CPU (GRPC_ASR_BACKEND=cpu)", id);
    }
  } else throw std::invalid_argument("GRPC_ASR_STREAM_BACKEND must be whisper or parakeet");
  worker_ = std::make_unique<::media::SpeechWorker>(*backend_, registry_.machine_id());
  // The public worker and media APIs share an in-process gRPC channel.
  // It becomes ready immediately after the canonical server starts.
  auto vad = weights(env("GRPC_ASR_VAD_MODEL_PATH"), 4 * 1024 * 1024);
  if (!vad.empty()) {
    // Not moved to the GPU: one small model state per stream (#35).
    std::println("grpc-asr placement: VAD (Silero v5.1.2) on CPU, one model state per stream");
  }
  const auto target = env("GRPC_ASR_WORKER_TARGET");
  if (target.empty())
    pipeline_ = std::make_unique<::media::SpeechPipelineFactory>(channel_.get_future().share(),
        std::move(vad), registry_.machine_id());
  else
    pipeline_ = std::make_unique<::media::SpeechPipelineFactory>(target, std::move(vad), registry_.machine_id());
  ::media::HttpPolicy http;
  const auto origins = env("GRPC_ASR_HTTP_ORIGINS");
  for (size_t start = 0; start < origins.size();) {
    const auto end = origins.find(',', start);
    const auto origin = origins.substr(start, end == std::string::npos ? end : end - start);
    if (origin != ::media::HttpInput::origin(origin))
      throw std::invalid_argument("GRPC_ASR_HTTP_ORIGINS requires canonical scheme://host:port origins");
    http.allowed_origins.insert(origin);
    if (end == std::string::npos) break;
    start = end + 1;
    if (start == origins.size()) throw std::invalid_argument("empty HTTP origin");
  }
  const auto allow_private = env("GRPC_ASR_HTTP_ALLOW_PRIVATE", "0");
  if (allow_private != "0" && allow_private != "1")
    throw std::invalid_argument("GRPC_ASR_HTTP_ALLOW_PRIVATE must be 0 or 1");
  http.allow_private_addresses = allow_private == "1";
  service_ = std::make_unique<::media::Service>(registry_, pipeline_.get(), std::move(http));
}
void StreamingRuntime::connect(std::shared_ptr<grpc::Channel> channel) {
  channel_.set_value(std::move(channel));
}
void StreamingRuntime::register_services(grpc::ServerBuilder& builder) {
  builder.RegisterService(worker_.get());
  builder.RegisterService(service_.get());
}
}
