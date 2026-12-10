#pragma once

#include <optional>
#include <string_view>

#include "ai/pipestream/asr/v1/asr_service.pb.h"

// Kept apart from asr_service.cpp, which references whisper: a test that
// links these helpers must not pull in whisper and, in the CUDA build, the
// ggml CUDA backend and its load-time dependency on the driver library.
namespace asr {

// Maps a known compute backend string ("cpu", "cuda", "openvino", "metal") to its
// typed enum, or std::nullopt when unknown.
std::optional<ai::pipestream::asr::v1::ComputeBackend> parse_compute_backend(
    std::string_view backend);

// Populates `backend` (raw) and `backend_enum` (when known) on `response`.
void populate_service_info_backend(std::string_view backend,
                                   ai::pipestream::asr::v1::GetServiceInfoResponse* response);

}  // namespace asr
