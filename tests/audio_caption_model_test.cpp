// The audio caption runtime (llama.cpp and libmtmd on whisper.cpp's ggml)
// with a small published model of the same family as the captioner.
//
// Qwen3-Omni-30B-A3B-Captioner needs about 21 GiB on a device, which no
// build host has. Qwen3-ASR-0.6B is the same construction at a small
// fraction of the size: Qwen's audio encoder (libmtmd's qwen3a) in front of a Qwen3 text
// model, audio alone in the user turn, text out. It writes the words that
// are spoken instead of a description, which is what this test checks it
// against, and it takes every path the captioner takes: both files loaded
// on the device, the audio encoder's graph, the text model's graph with a
// prompt and token by token, the token limit, the stop, the placement
// account.
//
// The device is named by GRPC_ASR_TEST_AUDIO_DEVICE as in
// audio-event-model-test. The test fails when the device cannot be opened,
// or when a compute node runs anywhere else, the lookup of a step's tokens
// and the choice of the next token included.
// On the OpenVINO backend the model is refused at startup (ggml's OpenVINO
// backend does not run the audio encoder's graph), and the test checks the
// refusal instead.
//
// Needs GRPC_ASR_TEST_AUDIO_MODELS_DIR (holding audio/qwen3-asr-0.6b, as
// scripts/fetch-audio-models.sh writes it) and GRPC_ASR_TEST_SAMPLE; skips
// with 77 when either is absent.

#include "engine/audio_caption_model.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio_model_fixture.h"
#include "engine/audio_model_catalog.h"
#include "fixture.h"

using asr::engine::AudioCaption;
using asr::engine::AudioCaptionLimits;
using asr::engine::AudioCaptionModel;
using asr::engine::AudioModelDevice;

namespace {

constexpr const char* kId = "qwen3-asr-0.6b";
constexpr const char* kModelFile = "Qwen3-ASR-0.6B-Q8_0.gguf";
constexpr const char* kProjectorFile = "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf";

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool valid_utf8(const std::string& text) {
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        const size_t more = lead < 0x80U ? 0 : lead >= 0xF0U ? 3 : lead >= 0xE0U ? 2 : lead >= 0xC0U ? 1 : 9;
        if (more == 9 || i + more >= text.size() + (more == 0 ? 1 : 0)) {
            return more == 0;
        }
        for (size_t k = 1; k <= more; k++) {
            if ((static_cast<unsigned char>(text[i + k]) & 0xC0U) != 0x80U) {
                return false;
            }
        }
        i += more + 1;
    }
    return true;
}

void verify_model(const std::string& models_dir, const std::vector<float>& jfk) {
    const AudioModelDevice device = test_device();
    const std::string dir = asr::engine::audio_model_dir(models_dir, kId);
    const std::string model_path = dir + "/" + kModelFile;
    const std::string projector_path = dir + "/" + kProjectorFile;

    AudioCaptionModel model(kId, model_path, projector_path, device, 4);
    std::println("audio-caption-model-test: {} on {}: weights {:.1f} MiB and working memory "
                 "{:.1f} MiB on the device, {:.1f} MiB in host memory; warmup {} compute nodes, "
                 "{} on the device",
                 kId, model.device_label(), model.weights_bytes() / 1048576.0,
                 model.compute_bytes() / 1048576.0, model.host_bytes() / 1048576.0,
                 model.compute_nodes(), model.compute_nodes_on_device());
    require(model.sample_rate() == 16000, "the model hears 16 kHz");
    require(model.compute_nodes() > 100, "the warmup computed the model's graphs");
    require(model.compute_nodes_on_device() == model.compute_nodes(),
            "every compute node is on the device, token lookups and the token choice included");
    if (device.device == nullptr) {
        require(model.host_bytes() == 0, "on the cpu backend the host is the device");
    } else {
        // The token table is a sixth of this model; none of the weights
        // may stay in host memory.
        require(model.host_bytes() * 20 < model.weights_bytes(),
                "the weights are on the device, the token table too, not in host memory");
    }

    // The 11 s recording: the words that are spoken.
    const AudioCaption first = model.caption(jfk, 256);
    std::println("audio-caption-model-test: {} prompt tokens, {} written: {}", first.prompt_tokens,
                 first.generated_tokens, first.text);
    require(lower(first.text).find("ask not what your country can do for you") != std::string::npos,
            "the model hears the recording: " + first.text);
    require(!first.truncated && !first.stopped, "the model ended the text itself");
    require(first.generated_tokens >= 15 && first.generated_tokens <= 60,
            "a sentence of tokens, got " + std::to_string(first.generated_tokens));
    // 13 audio tokens per second and the frame of the turn.
    require(first.prompt_tokens >= 140 && first.prompt_tokens <= 180,
            "11 s of audio is about 150 tokens, got " + std::to_string(first.prompt_tokens));
    require(valid_utf8(first.text), "the text is UTF-8");

    // Nothing carries over: another sound in between, then the same audio
    // gives the same text.
    std::vector<float> tone(3 * 16000);
    for (size_t i = 0; i < tone.size(); i++) {
        tone[i] = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    const AudioCaption between = model.caption(tone, 32);
    require(valid_utf8(between.text), "a tone gets valid text or none");
    const AudioCaption again = model.caption(jfk, 256);
    if (device.device == nullptr) {
        require(again.text == first.text, "the same audio gives the same text: " + again.text);
    } else {
        require(lower(again.text).find("ask not what your country can do for you") !=
                    std::string::npos,
                "the same audio is heard again: " + again.text);
    }
    require(again.prompt_tokens == first.prompt_tokens, "the same audio takes the same tokens");

    // A part of the recording: the first 3 s hold its first words only.
    const AudioCaption part =
        model.caption(std::span<const float>(jfk).first(3 * 16000 + 8000), 256);
    require(lower(part.text).find("fellow americans") != std::string::npos,
            "the first seconds: " + part.text);
    require(lower(part.text).find("your country") == std::string::npos,
            "nothing from after the cut: " + part.text);
    require(part.prompt_tokens < first.prompt_tokens, "less audio, fewer tokens");

    // The token limit: the text stops there and says so.
    const AudioCaption cut = model.caption(jfk, 6);
    require(cut.truncated && cut.generated_tokens == 6, "six tokens and truncated");
    require(!cut.text.empty() && cut.text.size() < first.text.size() && valid_utf8(cut.text),
            "a shorter, valid text: " + cut.text);
    require(first.text.starts_with(cut.text) || device.device != nullptr,
            "the truncated text is the start of the whole one: " + cut.text);

    // The stop is asked before every token.
    int asked = 0;
    const AudioCaption stopped = model.caption(jfk, 256, [&] { return ++asked > 3; });
    require(stopped.stopped && !stopped.truncated && stopped.generated_tokens == 3,
            "stopped after three tokens, wrote " + std::to_string(stopped.generated_tokens));

    // Refused before any inference.
    require(thrown_by([&] { model.caption({}, 16); }).find("no audio") != std::string::npos,
            "no audio is refused");
    require(thrown_by([&] { model.caption(jfk, 0); }).find("max_tokens") != std::string::npos,
            "no tokens is refused");
    require(thrown_by([&] { model.caption(jfk, model.limits().max_tokens + 1); })
                    .find("max_tokens") != std::string::npos,
            "too many tokens is refused");
    const std::vector<float> too_long(model.limits().max_window_samples + 1, 0.0f);
    require(thrown_by([&] { model.caption(too_long, 16); }).find("the most is") !=
                std::string::npos,
            "a window past the limit is refused");

    // Windows of other lengths leave no memory behind beyond the first of
    // each kind.
    const uint64_t resident_before = resident_bytes();
    for (int round = 0; round < 2; round++) {
        for (const size_t seconds : {2, 5, 7, 9}) {
            model.caption(std::span<const float>(jfk).first(seconds * 16000), 8);
        }
    }
    const uint64_t resident_after = resident_bytes();
    std::println("audio-caption-model-test: resident memory {:.1f} MiB before and {:.1f} MiB "
                 "after eight windows of four lengths",
                 resident_before / 1048576.0, resident_after / 1048576.0);
    require(resident_after < resident_before + (96ULL << 20),
            "windows of other lengths do not grow the process");

    require(model.off_device_nodes() == 0,
            "no compute node left the device: " +
                std::to_string(model.off_device_nodes()));
}

void verify_refusals(const std::string& models_dir) {
    const AudioModelDevice device = test_device();
    const std::string dir = asr::engine::audio_model_dir(models_dir, kId);
    const std::string model_path = dir + "/" + kModelFile;
    const std::string projector_path = dir + "/" + kProjectorFile;

    // A file that is not a model.
    const std::string junk =
        (std::filesystem::temp_directory_path() / "grpc-asr-caption-junk.gguf").string();
    {
        std::ofstream out(junk, std::ios::binary);
        out << "this is not a GGUF file";
    }
    require(thrown_by([&] { AudioCaptionModel("junk", junk, projector_path, device, 2); })
                    .find("could not be loaded") != std::string::npos,
            "a text model file that is no model is refused");
    require(thrown_by([&] { AudioCaptionModel("junk", model_path, junk, device, 2); })
                    .find("audio encoder") != std::string::npos,
            "an audio encoder file that is no model is refused");
    std::filesystem::remove(junk);

    // A context too small for the audio and the text asked for.
    AudioCaptionLimits small;
    small.context_tokens = 128;
    small.max_tokens = 64;
    AudioCaptionModel model(kId, model_path, projector_path, device, 2, small);
    const std::vector<float> long_tone(20 * 16000, 0.01f);
    require(thrown_by([&] { model.caption(long_tone, 64); }).find("do not fit the context") !=
                std::string::npos,
            "audio that does not fit the context is refused, not cut");
}

}  // namespace

int main() {
    const char* models_dir = env_or_null("GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    const char* sample = env_or_null("GRPC_ASR_TEST_SAMPLE");
    if (models_dir == nullptr ||
        !std::filesystem::exists(asr::engine::audio_model_dir(models_dir, kId) + "/" +
                                 kModelFile) ||
        !std::filesystem::exists(asr::engine::audio_model_dir(models_dir, kId) + "/" +
                                 kProjectorFile)) {
        return missing_model_input(std::string("no ") + kId +
                                   " files under $GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    }
    const std::string wav = sample == nullptr ? "" : slurp(sample);
    if (wav.empty()) {
        return missing_model_input("no fixture wav at $GRPC_ASR_TEST_SAMPLE");
    }
    if (const char* device = env_or_null("GRPC_ASR_TEST_AUDIO_DEVICE");
        device != nullptr && std::string(device) == "vulkan") {
        // The card's Vulkan device exists where the card does. An image
        // build has the OpenVINO CPU device only, which is no card; a host
        // with the card names it (GRPC_ASR_TEST_OPENVINO_DEVICE=GPU) and
        // then a missing Vulkan device is a failure, not a skip.
        const char* card = env_or_null("GRPC_ASR_TEST_OPENVINO_DEVICE");
        if (card == nullptr || std::string(card) == "CPU") {
            std::println("SKIP: the caption model on Vulkan needs the card "
                         "(GRPC_ASR_TEST_OPENVINO_DEVICE=GPU)");
            return 77;
        }
    }
    try {
        if (const char* device = env_or_null("GRPC_ASR_TEST_AUDIO_DEVICE");
            device != nullptr && std::string(device) == "openvino") {
            // ggml's OpenVINO backend does not run a caption model's audio
            // input. Handed that device, the model says so before anything
            // is loaded; the server never hands it over (it loads a caption
            // model on the card's Vulkan device, the "vulkan" case of this
            // test).
            const std::string dir = asr::engine::audio_model_dir(models_dir, kId);
            const std::string refusal = thrown_by([&] {
                AudioCaptionModel(kId, dir + "/" + kModelFile, dir + "/" + kProjectorFile,
                                  test_device(), 2);
            });
            require(refusal.starts_with("GRPC_ASR_BACKEND=openvino: audio caption model "
                                        "'qwen3-asr-0.6b' cannot run on OpenVINO ") &&
                        refusal.contains("not the audio input of a caption model") &&
                        refusal.contains("nothing runs on the CPU instead") &&
                        refusal.contains("through ggml's Vulkan backend"),
                    "a caption model on the OpenVINO backend is refused in words: " + refusal);
            std::println("audio-caption-model-test: ok (refused on the OpenVINO backend)");
            return 0;
        }
        verify_model(models_dir, pcm_from_wav(wav));
        verify_refusals(models_dir);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("audio-caption-model-test: ok");
    return 0;
}
