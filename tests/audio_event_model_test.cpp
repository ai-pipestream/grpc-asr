// The CED audio event tagger on ggml against the reference implementation.
//
// The expected scores are an independent PyTorch forward pass over the
// published ced-tiny (and, when present, ced-base) weights (torchaudio log-mel, the layers of the model
// card, sigmoid), on whisper.cpp's jfk.wav cut into the windows the service
// cuts: one full 10.12 s window and the 0.88 s that is left. They hold on
// every backend to the tolerance below; the device is named by
// GRPC_ASR_TEST_AUDIO_DEVICE: cpu (ggml's CPU backend, the default), cuda
// (CUDA device 0) or openvino (the OpenVINO device
// GRPC_ASR_TEST_OPENVINO_DEVICE names, CPU when unset, as openvino-full-test
// reads it). The test fails when the device cannot be opened or when a
// compute node runs anywhere else. CMake registers the cuda and openvino
// runs as tests of their own in builds with those backends.
//
// Needs GRPC_ASR_TEST_AUDIO_MODELS_DIR (holding audio/ced-tiny, as
// scripts/fetch-audio-models.sh writes it; audio/ced-base is checked too
// when it is there) and GRPC_ASR_TEST_SAMPLE; skips
// with 77 when either is absent. The config cases need no model.

#include "engine/audio_event_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine/audio_model_catalog.h"
#include "engine/placement.h"
#include "fixture.h"
#include "ggml-backend.h"

using asr::engine::AudioEventModel;
using asr::engine::AudioModelDevice;
using asr::engine::CedConfig;
using asr::engine::parse_ced_config;

namespace {

template <typename Run>
std::string thrown_by(Run&& run) {
    try {
        run();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// Mono 16-bit PCM WAV to float samples.
std::vector<float> pcm_from_wav(const std::string& wav) {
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

std::string minimal_config(const std::string& overrides) {
    std::string json = R"({"model_type":"ced","embed_dim":8,"depth":1,"num_heads":2,)"
                       R"("mlp_ratio":4.0,"n_mels":64,"patch_size":16,"patch_stride":16,)"
                       R"("target_length":1012,"n_fft":512,"win_size":512,"hop_size":160,)"
                       R"("f_min":0,"f_max":8000,"center":true,"pooling":"mean","qkv_bias":true,)"
                       R"("outputdim":2,"id2label":{"0":"Speech","1":"Music"})";
    json += overrides;
    json += "}";
    return json;
}

void verify_config_parsing() {
    const CedConfig config = parse_ced_config(minimal_config(""), "test");
    require(config.embed_dim == 8 && config.depth == 1 && config.num_heads == 2,
            "architecture is read");
    require(config.mlp_hidden == 32, "mlp_ratio times embed_dim");
    require(config.labels.size() == 2 && config.labels[0] == "Speech" &&
                config.labels[1] == "Music",
            "labels are in class-index order");

    // JSON objects keep the last value of a repeated key, so each override
    // replaces the setting above.
    const auto refused = [](const std::string& overrides, const std::string& word) {
        const std::string message =
            thrown_by([&] { (void)parse_ced_config(minimal_config(overrides), "test"); });
        require(!message.empty() && message.contains(word),
                "config with " + overrides + " is refused naming " + word + ": " + message);
    };
    refused(R"(,"model_type":"wav2vec2")", "model_type");
    refused(R"(,"pooling":"token")", "pooling");
    refused(R"(,"patch_stride":8)", "patch_stride");
    refused(R"(,"qkv_bias":false)", "qkv_bias");
    refused(R"(,"center":false)", "center");
    refused(R"(,"win_size":400)", "win_size");
    refused(R"(,"id2label":{"0":"Speech"})", "id2label");
    require(!thrown_by([] { (void)parse_ced_config("[1, 2", "test"); }).empty(),
            "malformed JSON is refused");
}

// The ggml device GRPC_ASR_TEST_AUDIO_DEVICE names, as the server's pool
// would pick it.
AudioModelDevice test_device() {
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
    throw std::runtime_error("FAIL: GRPC_ASR_TEST_AUDIO_DEVICE is cpu, cuda or openvino, not " +
                             name);
}

struct Expected {
    size_t class_index;
    const char* label;
    double score;
};

void verify_scores(const std::vector<float>& got, const std::vector<std::string>& labels,
                   std::span<const Expected> expected, const std::string& what) {
    require(got.size() == 527, what + ": one score per AudioSet class");
    for (const float score : got) {
        require(std::isfinite(score) && score >= 0.0f && score <= 1.0f,
                what + ": scores are probabilities");
    }
    for (const Expected& e : expected) {
        require(labels[e.class_index] == e.label,
                what + ": class " + std::to_string(e.class_index) + " is " + e.label + ", not " +
                    labels[e.class_index]);
        // GPU kernels and half-float attention keys move the logits in the
        // third decimal; a wrong layer, weight or mel moves them in the first.
        std::println("audio-event-model-test: {}: {} {:.6f} (reference {:.6f})", what, e.label,
                     got[e.class_index], e.score);
        require(std::abs(got[e.class_index] - e.score) <= 0.02,
                what + ": " + e.label + " scored " + std::to_string(got[e.class_index]) +
                    ", the reference says " + std::to_string(e.score));
    }
    // The top class is the reference's top class.
    const size_t top = static_cast<size_t>(std::ranges::max_element(got) - got.begin());
    require(top == expected.front().class_index,
            what + ": top class is " + labels[top] + ", the reference says " +
                expected.front().label);
}

// A published model and what the reference implementation scores for it.
struct ModelCase {
    const char* id;
    uint64_t least_weights_bytes;
    uint64_t most_weights_bytes;
    Expected full_window[5];
    Expected tail_window[5];
};

constexpr ModelCase kTiny{
    .id = "ced-tiny",
    .least_weights_bytes = 20'000'000,
    .most_weights_bytes = 23'000'000,
    .full_window = {{0, "Speech", 0.963183},
                    {1, "Male speech", 0.910028},
                    {5, "Narration", 0.861752},
                    {7, "Speech synthesizer", 0.193981},
                    {4, "Conversation", 0.014244}},
    .tail_window = {{0, "Speech", 0.820323},
                    {87, "Horse", 0.166664},
                    {72, "Animal", 0.144513},
                    {1, "Male speech", 0.103228},
                    {137, "Music", 0.085867}},
};

constexpr ModelCase kBase{
    .id = "ced-base",
    .least_weights_bytes = 330'000'000,
    .most_weights_bytes = 350'000'000,
    .full_window = {{0, "Speech", 0.975359},
                    {1, "Male speech", 0.900968},
                    {5, "Narration", 0.849264},
                    {7, "Speech synthesizer", 0.180094},
                    {4, "Conversation", 0.015307}},
    .tail_window = {{0, "Speech", 0.878608},
                    {1, "Male speech", 0.289090},
                    {5, "Narration", 0.166836},
                    {87, "Horse", 0.055308},
                    {72, "Animal", 0.054862}},
};

void verify_real_model(const std::string& models_dir, const std::vector<float>& jfk,
                       const ModelCase& expected) {
    const std::string id = expected.id;
    const std::string dir = asr::engine::audio_model_dir(models_dir, id);
    const AudioModelDevice device = test_device();
    const int threads =
        static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1U, 8U));
    AudioEventModel model(id, dir + "/model.safetensors", dir + "/config.json", device, threads);

    require(model.id() == id, "id");
    require(model.sample_rate() == 16000, "the model hears 16 kHz");
    require(model.window_samples() == 161920, "one window is 1012 frames of 160 samples");
    require(model.labels().size() == 527 && model.labels()[0] == "Speech",
            "AudioSet labels are read from config.json");
    require(model.weights_bytes() > expected.least_weights_bytes &&
                model.weights_bytes() < expected.most_weights_bytes,
            id + ": the weights are on the device, got " + std::to_string(model.weights_bytes()) +
                " bytes");
    require(model.compute_bytes() > 0, "working memory is reserved");

    // Placement: the warmup ran every compute node on the device.
    const asr::engine::StagePlacement& warmup = model.warmup_placement();
    require(warmup.compute_nodes > 0 && warmup.on_device == warmup.compute_nodes,
            "warmup ran " + std::to_string(warmup.on_device) + " of " +
                std::to_string(warmup.compute_nodes) + " compute nodes on " +
                model.device_label());

    require(jfk.size() == 176000, "jfk.wav is 11 s at 16 kHz");
    const std::span<const float> pcm(jfk);

    verify_scores(model.score(pcm.first(161920)), model.labels(), expected.full_window,
                  id + " full window");
    // The tail runs at its own length (89 frames, 5 patches in time), which
    // the reference handles by using the first 5 time positions.
    verify_scores(model.score(pcm.subspan(161920)), model.labels(), expected.tail_window,
                  id + " tail window");

    // Same input, same output: nothing carries over between windows.
    const std::vector<float> first = model.score(pcm.first(161920));
    const std::vector<float> again = model.score(pcm.first(161920));
    require(first == again, "scoring is deterministic and stateless");

    // A sliver shorter than one patch is padded with silence, not refused.
    const std::vector<float> sliver = model.score(pcm.first(300));
    require(sliver.size() == 527, "300 samples are scored");
    require(model.score(pcm.first(1)).size() == 527, "one sample is scored");

    require(!thrown_by([&] { (void)model.score({}); }).empty(), "an empty window is refused");
    const std::vector<float> too_long(161921, 0.0f);
    require(!thrown_by([&] { (void)model.score(too_long); }).empty(),
            "a window longer than the model's input is refused");

    // Concurrent streams share the model; inferences are serialized.
    std::vector<std::thread> workers;
    std::vector<std::vector<float>> results(4);
    for (size_t i = 0; i < results.size(); i++) {
        workers.emplace_back([&, i] { results[i] = model.score(pcm.first(161920)); });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (const std::vector<float>& result : results) {
        require(result == first, "concurrent scoring gives the same answer");
    }

    require(model.off_device_nodes() == 0,
            std::to_string(model.off_device_nodes()) + " compute nodes left " +
                model.device_label());
    std::println("audio-event-model-test: {} on {}: {} compute nodes, {} on device, "
                 "weights {} bytes, compute {} bytes, warmup {} ms",
                 id, model.device_label(), warmup.compute_nodes, warmup.on_device,
                 model.weights_bytes(), model.compute_bytes(), model.warmup_ms());
}

void verify_bad_files(const std::string& models_dir) {
    const std::string dir = asr::engine::audio_model_dir(models_dir, "ced-tiny");
    const AudioModelDevice cpu{.device = nullptr,
                               .label = "CPU",
                               .requirement = "GRPC_ASR_BACKEND=cpu"};
    require(!thrown_by([&] {
                 AudioEventModel model("ced-tiny", dir + "/absent.safetensors",
                                       dir + "/config.json", cpu, 1);
             }).empty(),
            "missing weights are refused");
    // Weights that do not match the architecture: the config claims a wider
    // model than the file holds.
    const std::filesystem::path work =
        std::filesystem::temp_directory_path() /
        ("grpc-asr-audio-event-model-test-" + std::to_string(::getpid()));
    std::filesystem::create_directories(work);
    std::string config = slurp(dir + "/config.json");
    const std::string narrow = "\"embed_dim\": 192";
    const size_t at = config.find(narrow);
    require(at != std::string::npos, "ced-tiny's config states embed_dim 192");
    config.replace(at, narrow.size(), "\"embed_dim\": 384");
    {
        std::ofstream out(work / "config.json", std::ios::binary);
        out << config;
    }
    const std::string message = thrown_by([&] {
        AudioEventModel model("ced-tiny", dir + "/model.safetensors",
                              (work / "config.json").string(), cpu, 1);
    });
    std::filesystem::remove_all(work);
    require(message.contains("expected F32 [384, 1, 16, 16]"),
            "weights of another width are refused naming the shape: " + message);
}

}  // namespace

int main() {
    try {
        verify_config_parsing();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    const char* models_dir = env_or_null("GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    const char* sample = env_or_null("GRPC_ASR_TEST_SAMPLE");
    if (models_dir == nullptr ||
        !std::filesystem::exists(asr::engine::audio_model_dir(models_dir, "ced-tiny") +
                                 "/model.safetensors")) {
        return missing_model_input("no ced-tiny weights under $GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    }
    const std::string wav = sample == nullptr ? "" : slurp(sample);
    if (wav.empty()) {
        return missing_model_input("no fixture wav at $GRPC_ASR_TEST_SAMPLE");
    }
    try {
        const std::vector<float> jfk = pcm_from_wav(wav);
        verify_real_model(models_dir, jfk, kTiny);
        verify_bad_files(models_dir);
        // The larger model is not part of the test provisioning; a host
        // that downloaded it (a GPU qualification run) checks it too.
        if (std::filesystem::exists(asr::engine::audio_model_dir(models_dir, "ced-base") +
                                    "/model.safetensors")) {
            verify_real_model(models_dir, jfk, kBase);
        } else {
            std::println("note: ced-base not present; only ced-tiny was checked");
        }
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("audio-event-model-test: ok");
    return 0;
}
