#include "service/service_info_backend.h"

#include <string>

namespace asr {

namespace asrv1 = ai::pipestream::asr::v1;

std::optional<asrv1::ComputeBackend> parse_compute_backend(std::string_view backend) {
    if (backend == "cpu") return asrv1::COMPUTE_BACKEND_CPU;
    if (backend == "cuda") return asrv1::COMPUTE_BACKEND_CUDA;
    if (backend == "openvino") return asrv1::COMPUTE_BACKEND_OPENVINO;
    if (backend == "metal") return asrv1::COMPUTE_BACKEND_METAL;
    return std::nullopt;
}

void populate_service_info_backend(std::string_view backend,
                                   asrv1::GetServiceInfoResponse* response) {
    response->set_backend(std::string(backend));
    if (const auto typed = parse_compute_backend(backend)) {
        response->set_backend_enum(*typed);
    } else {
        response->clear_backend_enum();
    }
}

}  // namespace asr
