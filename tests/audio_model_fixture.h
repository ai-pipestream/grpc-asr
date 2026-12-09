// What the tests of the audio models share: the device a test runs on, the
// sample, and the checks that a model keeps no state and holds no more
// memory after windows of other lengths.
#pragma once

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "engine/audio_graph_runtime.h"
#include "engine/openvino_devices.h"
#include "engine/placement.h"
#include "fixture.h"

template <typename Run>
inline std::string thrown_by(Run&& run) {
    try {
        run();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// Mono 16-bit PCM WAV to float samples.
inline std::vector<float> pcm_from_wav(const std::string& wav) {
    require(wav.size() > 44 && wav.compare(0, 4, "RIFF") == 0, "fixture is a RIFF file");
    size_t at = 12;
    while (at + 8 <= wav.size()) {
        uint32_t length = 0;
        std::memcpy(&length, wav.data() + at + 4, 4);
        if (wav.compare(at, 4, "data") == 0) {
            const size_t bytes = std::min<size_t>(length, wav.size() - at - 8);
            std::vector<float> samples(bytes / 2);
            for (size_t i = 0; i < samples.size(); i++) {
                int16_t value = 0;
                std::memcpy(&value, wav.data() + at + 8 + i * 2, 2);
                samples[i] = static_cast<float>(value) / 32768.0f;
            }
            return samples;
        }
        at += 8 + length + (length & 1U);
    }
    throw std::runtime_error("FAIL: fixture wav has no data chunk");
}

// The ggml device GRPC_ASR_TEST_AUDIO_DEVICE names, as the server's pool
// would pick it.
inline asr::engine::AudioModelDevice test_device() {
    const char* requested = env_or_null("GRPC_ASR_TEST_AUDIO_DEVICE");
    const std::string name = requested != nullptr ? requested : "cpu";
    if (name == "cpu") {
        return {.device = nullptr, .label = "CPU", .requirement = "GRPC_ASR_BACKEND=cpu"};
    }
    if (name == "cuda") {
        return {.device = asr::engine::find_cuda_ggml_device(0).device,
                .label = "CUDA0",
                .requirement = "GRPC_ASR_BACKEND=cuda"};
    }
    if (name == "openvino") {
        // ggml's OpenVINO backend reads its device once, the first time ggml
        // is used in the process, as the server's pool arranges at startup.
        const char* chosen = env_or_null("GRPC_ASR_TEST_OPENVINO_DEVICE");
        const std::string openvino_device = chosen != nullptr ? chosen : "CPU";
        ::setenv("GGML_OPENVINO_DEVICE", openvino_device.c_str(), 1);
        return {.device = asr::engine::find_openvino_ggml_device(openvino_device).device,
                .label = "OpenVINO " + openvino_device,
                .requirement = "GRPC_ASR_BACKEND=openvino"};
    }
    if (name == "vulkan") {
        // The Vulkan device of the card OpenVINO runs on, found the way the
        // server finds it for a caption model: by the card's PCI address.
        const char* chosen = env_or_null("GRPC_ASR_TEST_OPENVINO_DEVICE");
        const std::string openvino_device = chosen != nullptr ? chosen : "CPU";
        std::string pci;
        for (const asr::engine::OpenvinoDevice& device : asr::engine::openvino_devices()) {
            if (device.id == openvino_device) {
                pci = device.pci;
            }
        }
        const std::string requirement =
            "GRPC_ASR_AUDIO_CAPTION_MODELS under GRPC_ASR_BACKEND=openvino";
        const asr::engine::VulkanGgmlDevice vulkan =
            asr::engine::find_vulkan_ggml_device(pci, requirement);
        return {.device = vulkan.device,
                .label = vulkan.name + " (" + vulkan.description + " at " + pci + ")",
                .requirement = requirement};
    }
    throw std::runtime_error("FAIL: GRPC_ASR_TEST_AUDIO_DEVICE is cpu, cuda, openvino or "
                             "vulkan, not " +
                             name);
}

// The same window scored twice gives the same scores: nothing carries over
// from one window to the next. On ggml's CPU backend that is to the bit. A
// GPU may order its sums differently from one run of a graph to the next
// (the Arc B70 gives ced-base one of two answers that differ in the sixth
// decimal), so there the scores may differ by 0.0001, a hundredth of what
// separates them from the reference and far less than any state carried
// between windows would move them.
// `on_device` is that allowance, for values the size of a score (0 to 1).
inline void require_same_scores(const std::vector<float>& expected, const std::vector<float>& got,
                                const asr::engine::AudioModelDevice& device,
                                const std::string& what, float on_device = 1e-4f) {
    require(expected.size() == got.size(), what + ": as many scores");
    const float allowed = device.device == nullptr ? 0.0f : on_device;
    float worst = 0.0f;
    for (size_t i = 0; i < expected.size(); i++) {
        worst = std::max(worst, std::fabs(expected[i] - got[i]));
    }
    require(worst <= allowed, what + ": scores differ by " + std::to_string(worst) + " on " +
                                  device.label + ", allowed " + std::to_string(allowed));
}

// Resident memory of this process in bytes, 0 where /proc does not say.
inline uint64_t resident_bytes() {
    std::ifstream statm("/proc/self/statm");
    uint64_t total_pages = 0;
    uint64_t resident_pages = 0;
    if (!(statm >> total_pages >> resident_pages)) {
        return 0;
    }
    return resident_pages * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
}

// What one /proc/<pid>/fdinfo entry says its DRM client holds in memory:
// the client's id (empty when the file is not a DRM client) and the sum of
// its drm-total-<region> lines in bytes. The xe driver prints engine cycle
// counters under the same prefix (drm-total-cycles-<engine>), which are not
// memory and are left out.
struct DrmClientMemory {
    std::string client;
    uint64_t bytes = 0;
};

inline DrmClientMemory parse_drm_fdinfo(std::istream& info) {
    DrmClientMemory out;
    std::string line;
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key;
        fields >> key;
        if (key == "drm-client-id:") {
            fields >> out.client;
        } else if (key.starts_with("drm-total-") && !key.starts_with("drm-total-cycles-")) {
            uint64_t amount = 0;
            std::string unit;
            fields >> amount >> unit;
            out.bytes += unit == "KiB" ? amount << 10 : unit == "MiB" ? amount << 20 : amount;
        }
    }
    return out;
}

// The reader above on what the xe driver of an Arc B70 prints.
// Memory this process holds on DRM graphics devices in bytes, from the
// kernel's per-client accounting in /proc/self/fdinfo (the xe and i915
// drivers of Intel GPUs report it), each client counted once. 0 where no
// open file is a DRM client that reports it, as under CUDA and on a CPU.
inline uint64_t drm_device_bytes() {
    std::error_code error;
    std::set<std::string> clients;
    uint64_t total = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fdinfo", error)) {
        std::ifstream info(entry.path());
        const DrmClientMemory client = parse_drm_fdinfo(info);
        if (!client.client.empty() && clients.insert(client.client).second) {
            total += client.bytes;
        }
    }
    return total;
}

