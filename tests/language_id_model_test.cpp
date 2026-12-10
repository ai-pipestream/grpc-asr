// The VoxLingua107 spoken language classifier on ggml against SpeechBrain.
//
// The expected probabilities are SpeechBrain 1.1.2's own modules (Fbank,
// InputNormalization, ECAPA_TDNN, Xvector.Classifier) built with the
// settings of speechbrain/lang-id-voxlingua107-ecapa and loaded with its
// published weights, on 3 s windows of whisper.cpp's jfk.wav. They hold on
// every backend to the tolerance below; the device is named by
// GRPC_ASR_TEST_AUDIO_DEVICE as in audio-event-model-test. The test fails
// when the device cannot be opened or when a compute node runs anywhere
// else.
//
// The label file cases need nothing. The model cases need
// GRPC_ASR_TEST_AUDIO_MODELS_DIR (holding audio/voxlingua107-ecapa, as
// scripts/fetch-audio-models.sh writes it) and GRPC_ASR_TEST_SAMPLE; they
// are skipped with 77 when either is absent.

#include "engine/language_id_model.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio_model_fixture.h"
#include "engine/audio_model_catalog.h"
#include "fixture.h"
#include "synthetic_torch.h"

using asr::engine::AudioModelDevice;
using asr::engine::LanguageIdModel;
using asr::engine::LanguageLabel;
using asr::engine::read_language_labels;

namespace {

constexpr size_t kWindow = 48000;
constexpr char kId[] = "voxlingua107-ecapa";

struct Expected {
    size_t index;
    const char* code;
    float probability;
};

// The reference's five most probable languages for each window.
// jfk.wav samples [0, 48000).
const Expected kFirstWindow[] = {{20, "en", 0.750615f},
                                 {52, "la", 0.093651f},
                                 {68, "nl", 0.050357f},
                                 {57, "lv", 0.023019f},
                                 {59, "mi", 0.010415f}};
// [48000, 96000): a window the model is unsure about.
const Expected kSecondWindow[] = {{20, "en", 0.252116f},
                                  {76, "ro", 0.236114f},
                                  {94, "th", 0.083322f},
                                  {83, "sl", 0.052759f},
                                  {65, "mt", 0.046171f}};
// [128000, 176000).
const Expected kLastWindow[] = {{20, "en", 0.809664f},
                                {64, "ms", 0.034788f},
                                {86, "sq", 0.018950f},
                                {75, "pt", 0.015337f},
                                {21, "eo", 0.013323f}};
// [160000, 176000) repeated to fill the window.
const Expected kRepeatedSecond[] = {{20, "en", 0.195060f},
                                    {103, "war", 0.149326f},
                                    {16, "cy", 0.106066f},
                                    {47, "ka", 0.081293f},
                                    {96, "tl", 0.073606f}};

// How far a probability may be from the reference. In 32-bit floats (ggml's
// CPU backend) the probabilities agree with the reference to the fourth
// decimal. A device computes in 16-bit floats (see
// speaker-embedding-model-test), which moves a logit by a few hundredths:
// the OpenVINO CPU device, in bf16, is within 0.009 on these windows, and
// three times that is allowed.
float tolerance_on(const AudioModelDevice& device) {
    return device.device == nullptr ? 0.002f : 0.03f;
}

void verify_scores(const LanguageIdModel& model, const std::vector<float>& scores,
                   std::span<const Expected> expected, const AudioModelDevice& device,
                   const std::string& what) {
    require(scores.size() == 107, what + ": one probability per language");
    const double total = std::accumulate(scores.begin(), scores.end(), 0.0);
    require(std::abs(total - 1.0) < 1e-4, what + ": the probabilities sum to 1, got " +
                                              std::to_string(total));
    const float allowed = tolerance_on(device);
    for (const Expected& entry : expected) {
        std::println("language-id-model-test: {}: {} {:.4f} (reference {:.4f})", what, entry.code,
                     scores[entry.index], entry.probability);
        require(model.labels()[entry.index].code == entry.code,
                what + ": class " + std::to_string(entry.index) + " is " + entry.code);
        require(std::abs(scores[entry.index] - entry.probability) <= allowed,
                what + ": " + entry.code + " is " + std::to_string(scores[entry.index]) +
                    ", reference " + std::to_string(entry.probability) + " on " + device.label);
    }
}

size_t best(const std::vector<float>& scores) {
    return static_cast<size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

void verify_labels(const std::filesystem::path& scratch) {
    const auto written = [&](const std::string& text) {
        const std::string path = (scratch / "labels.txt").string();
        std::ofstream(path, std::ios::trunc) << text;
        return path;
    };
    // Out of order, with the encoder's settings after the separator.
    const std::vector<LanguageLabel> labels = read_language_labels(written(
        "'en: English' => 1\n'ab: Abkhazian' => 0\r\n\n'km: Central Khmer' => 2\n"
        "================\n'starting_index' => 0\n"));
    require(labels.size() == 3 && labels[0].code == "ab" && labels[0].name == "Abkhazian" &&
                labels[1].code == "en" && labels[2].code == "km" &&
                labels[2].name == "Central Khmer",
            "labels are read in index order, code and name apart");

    const auto refused = [&](const std::string& text, const std::string& word) {
        const std::string message =
            thrown_by([&] { (void)read_language_labels(written(text)); });
        require(message.contains(word), "'" + word + "' expected, got: " + message);
    };
    refused("", "names no language");
    refused("================\n'starting_index' => 0\n", "names no language");
    refused("'en: English' => 0\n'fr: French' => 2\n", "no label has index 1");
    refused("'en: English' => 0\n'fr: French' => 0\n", "index 0 is given twice");
    refused("'en: English' => zero\n", "the index is not a number");
    refused("'en: English' => 0x\n", "the index is not a number");
    refused("'en: English' => -1\n", "the index is not a number");
    refused("'English' => 0\n", "the label is not 'code: name'");
    refused("': English' => 0\n", "the label is not 'code: name'");
    refused("'en: ' => 0\n", "the label is not 'code: name'");
    refused("en: English => 0\n", "expected 'code: name' => index");
    refused("'en: English' = 0\n", "expected 'code: name' => index");
    refused("'en: English' => 99999999\n", "out of range");
    require(thrown_by([&] { (void)read_language_labels((scratch / "absent").string()); })
                .contains("cannot open the language labels"),
            "a missing label file is refused");
}

void verify_published_model(const std::string& models_dir, const std::vector<float>& jfk) {
    const std::string dir = asr::engine::audio_model_dir(models_dir, kId);
    const AudioModelDevice device = test_device();
    const int threads =
        static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1U, 8U));
    LanguageIdModel model(kId, dir + "/embedding_model.ckpt", dir + "/classifier.ckpt",
                          dir + "/label_encoder.txt", device, threads);

    require(model.id() == kId, "id");
    require(model.sample_rate() == 16000, "the model hears 16 kHz");
    require(model.window_samples() == kWindow, "one window is 3 s");
    require(model.labels().size() == 107, "107 languages");
    require(model.labels()[20].code == "en" && model.labels()[20].name == "English" &&
                model.labels()[106].code == "zh" && model.labels()[14].code == "ceb",
            "the labels are the publisher's, in class order");
    require(model.weights_bytes() > 70'000'000 && model.weights_bytes() < 100'000'000,
            "the weights are on the device, got " + std::to_string(model.weights_bytes()) +
                " bytes");
    require(model.compute_bytes() > 0, "working memory is reserved");

    const asr::engine::StagePlacement& warmup = model.warmup_placement();
    require(warmup.compute_nodes > 0 && warmup.on_device == warmup.compute_nodes,
            "warmup ran " + std::to_string(warmup.on_device) + " of " +
                std::to_string(warmup.compute_nodes) + " compute nodes on " +
                model.device_label());

    require(jfk.size() == 176000, "jfk.wav is 11 s at 16 kHz");
    const std::span<const float> pcm(jfk);

    const std::vector<float> first = model.score(pcm.first(kWindow));
    verify_scores(model, first, kFirstWindow, device, "first window");
    require(best(first) == 20, "the first window is English");
    verify_scores(model, model.score(pcm.subspan(kWindow, kWindow)), kSecondWindow, device,
                  "second window");
    const std::vector<float> last = model.score(pcm.last(kWindow));
    verify_scores(model, last, kLastWindow, device, "last window");
    require(best(last) == 20, "the last window is English");
    // A clip shorter than the window is repeated until it fills it.
    verify_scores(model, model.score(pcm.last(16000)), kRepeatedSecond, device,
                  "one second, repeated");

    // Same input, same output: nothing carries over between windows.
    require_same_scores(first, model.score(pcm.first(kWindow)), device,
                        "scoring is stateless: the same window twice", 1e-3f);

    // Every clip length costs the same memory: one graph serves them all.
    const uint64_t resident_before = resident_bytes();
    const uint64_t device_before = drm_device_bytes();
    for (size_t tenths = 1; tenths <= 16; tenths++) {
        require(model.score(pcm.first(tenths * 1600)).size() == 107,
                std::to_string(tenths) + " tenths of a second are scored");
    }
    const uint64_t resident_after = resident_bytes();
    const uint64_t device_after = drm_device_bytes();
    const uint64_t resident_grown =
        resident_after > resident_before ? resident_after - resident_before : 0;
    const uint64_t device_grown = device_after > device_before ? device_after - device_before : 0;
    std::println("language-id-model-test: {} on {}: 16 more clip lengths grew the process by {} "
                 "bytes (to {}) and its graphics device memory by {} bytes (to {})",
                 kId, model.device_label(), resident_grown, resident_after, device_grown,
                 device_after);
    require_memory_was_read(resident_before, resident_after);
    require(resident_grown < model.weights_bytes() && device_grown < model.weights_bytes(),
            std::string(kId) + ": 16 more clip lengths grew the process by " +
                std::to_string(resident_grown) + " bytes and its graphics device memory by " +
                std::to_string(device_grown) + " bytes on " + model.device_label());

    require(model.score(pcm.first(1)).size() == 107, "one sample is scored");
    require(!thrown_by([&] { (void)model.score({}); }).empty(), "an empty window is refused");
    const std::vector<float> too_long(kWindow + 1, 0.0f);
    require(!thrown_by([&] { (void)model.score(too_long); }).empty(),
            "a window longer than the model's is refused");

    // Concurrent streams share the model; inferences are serialized.
    std::vector<std::thread> workers;
    std::vector<std::vector<float>> results(4);
    for (size_t i = 0; i < results.size(); i++) {
        workers.emplace_back([&, i] { results[i] = model.score(pcm.first(kWindow)); });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (const std::vector<float>& result : results) {
        require_same_scores(first, result, device, "concurrent scoring", 1e-3f);
    }

    require(model.off_device_nodes() == 0,
            std::to_string(model.off_device_nodes()) + " compute nodes left " +
                model.device_label());
    std::println("language-id-model-test: {} on {}: {} compute nodes, {} on device, weights {} "
                 "bytes, compute {} bytes, warmup {} ms",
                 kId, model.device_label(), warmup.compute_nodes, warmup.on_device,
                 model.weights_bytes(), model.compute_bytes(), model.warmup_ms());
}

void verify_bad_files(const std::string& models_dir, const std::filesystem::path& scratch) {
    const AudioModelDevice device = test_device();
    const std::string dir = asr::engine::audio_model_dir(models_dir, kId);
    const std::string encoder = dir + "/embedding_model.ckpt";
    const std::string classifier = dir + "/classifier.ckpt";
    const std::string labels = dir + "/label_encoder.txt";

    // Labels that do not fit the classifier are refused before anything is
    // loaded on the device.
    const std::string two = (scratch / "two.txt").string();
    std::ofstream(two) << "'en: English' => 0\n'fr: French' => 1\n";
    std::string message =
        thrown_by([&] { LanguageIdModel model("x", encoder, classifier, two, device, 1); });
    require(message.contains("names 2 languages, the classifier has 107 classes"),
            "labels that are not one per class are refused: " + message);

    message = thrown_by([&] {
        LanguageIdModel model("x", encoder, (scratch / "absent.ckpt").string(), labels, device, 1);
    });
    require(message.contains("cannot open weights file"),
            "a missing classifier is refused: " + message);

    // The speaker model's encoder is another size: 80 bands, not 60.
    const std::string speaker =
        asr::engine::audio_model_dir(models_dir, "ecapa-voxceleb") + "/embedding_model.ckpt";
    if (std::filesystem::exists(speaker)) {
        message = thrown_by(
            [&] { LanguageIdModel model("x", speaker, classifier, labels, device, 1); });
        require(message.contains("is F32 [1024, 80, 5], expected F32 [1024, 60, 5]"),
                "an encoder of another size is refused: " + message);
    }

    // A classifier of another size.
    const std::string other = (scratch / "other.ckpt").string();
    synthetic_torch::write_file(
        other, synthetic_torch::checkpoint({{"DNN.block_0.linear.w.weight", {8, 256},
                                             std::vector<float>(8 * 256, 0.0f)}}));
    message =
        thrown_by([&] { LanguageIdModel model("x", encoder, other, labels, device, 1); });
    require(message.contains("is F32 [8, 256], expected F32 [512, 256]"),
            "a classifier of another size is refused: " + message);
}

}  // namespace

int main() {
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() /
        ("grpc-asr-language-id-model-test-" + std::to_string(::getpid()));
    std::filesystem::create_directories(scratch);
    int result = 0;
    try {
        verify_labels(scratch);
        const char* models_dir = env_or_null("GRPC_ASR_TEST_AUDIO_MODELS_DIR");
        const char* sample = env_or_null("GRPC_ASR_TEST_SAMPLE");
        const std::string wav = sample == nullptr ? "" : slurp(sample);
        if (models_dir == nullptr ||
            !std::filesystem::exists(asr::engine::audio_model_dir(models_dir, kId) +
                                     "/embedding_model.ckpt")) {
            result = missing_model_input(
                "no voxlingua107-ecapa weights under $GRPC_ASR_TEST_AUDIO_MODELS_DIR");
        } else if (wav.empty()) {
            result = missing_model_input("no fixture wav at $GRPC_ASR_TEST_SAMPLE");
        } else {
            const std::vector<float> jfk = pcm_from_wav(wav);
            verify_published_model(models_dir, jfk);
            verify_bad_files(models_dir, scratch);
        }
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        result = 1;
    }
    std::filesystem::remove_all(scratch);
    if (result == 0) {
        std::println("language-id-model-test: ok");
    }
    return result;
}
