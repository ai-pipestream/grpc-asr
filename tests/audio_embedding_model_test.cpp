// The CLAP audio tower on ggml against the transformers library.
//
// The expected embeddings are transformers 5.27's own ClapModel and
// ClapFeatureExtractor built from the config.json and
// preprocessor_config.json of laion/clap-htsat-unfused and loaded with its
// published weights. The model hears 48 kHz audio and the test's sample is
// whisper.cpp's 16 kHz jfk.wav, so the input is that recording with every
// sample held three times: a 48 kHz signal the test rebuilds exactly, with
// content up to the top of the model's band. The values hold on every
// backend to the tolerance below; the device is named by
// GRPC_ASR_TEST_AUDIO_DEVICE as in audio-event-model-test. The test fails
// when the device cannot be opened or when a compute node runs anywhere
// else.
//
// The cases on a model authored by the test (synthetic_clap.h) need
// nothing. The published model needs GRPC_ASR_TEST_AUDIO_MODELS_DIR (holding
// audio/clap-htsat-unfused, as scripts/fetch-audio-models.sh writes it) and
// GRPC_ASR_TEST_SAMPLE; the test skips with 77 when either is absent.

#include "engine/audio_embedding_model.h"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "audio_model_fixture.h"
#include "engine/audio_model_catalog.h"
#include "fixture.h"
#include "synthetic_clap.h"

using asr::engine::AudioEmbeddingModel;
using asr::engine::AudioModelDevice;
using asr::engine::HtsatConfig;

namespace {

constexpr size_t kWindow = 480000;
constexpr char kId[] = "clap-htsat-unfused";

// jfk.wav samples [0, 160000), ten seconds.
const std::vector<float> kFirstWindow = {
    -0.061626f, 0.045029f, 0.007258f, 0.077855f, -0.015759f, 0.060624f, 0.047619f, 0.014028f,
    0.040051f, -0.070207f, 0.016486f, -0.028479f, -0.001491f, 0.048413f, 0.029064f, -0.019181f,
    -0.047899f, -0.029995f, 0.048987f, -0.007062f, 0.048427f, -0.003819f, -0.054725f, -0.027451f,
    -0.019780f, -0.011419f, 0.085337f, -0.047224f, 0.037051f, 0.083091f, -0.052319f, -0.056899f,
    -0.034479f, -0.024260f, 0.042227f, -0.040454f, 0.046561f, 0.009434f, -0.120980f, -0.032639f,
    -0.055347f, 0.009548f, 0.032353f, -0.023393f, -0.054955f, 0.003560f, 0.059121f, -0.079828f,
    -0.007095f, -0.068961f, -0.014587f, -0.020706f, -0.044593f, -0.021886f, 0.118782f, -0.042783f,
    0.005030f, 0.054648f, -0.015179f, 0.028788f, -0.077998f, -0.029755f, -0.003290f, -0.007449f,
    -0.043716f, -0.007434f, 0.008142f, 0.029972f, 0.061977f, 0.040614f, 0.010996f, -0.015275f,
    0.007366f, 0.000470f, -0.102347f, 0.004997f, 0.066458f, -0.032423f, -0.005942f, 0.031769f,
    0.027003f, -0.013389f, 0.055047f, 0.020479f, -0.056893f, 0.090624f, -0.024227f, 0.053345f,
    -0.021699f, -0.023846f, -0.018997f, 0.007116f, -0.008402f, -0.008559f, -0.054608f, -0.082000f,
    -0.061002f, -0.001982f, 0.049554f, -0.049211f, 0.000058f, -0.075274f, 0.031023f, -0.031958f,
    0.031278f, -0.005735f, 0.106666f, 0.016822f, 0.032097f, 0.029652f, 0.049622f, 0.021835f,
    0.038557f, 0.045868f, 0.100698f, 0.023135f, 0.024690f, 0.057144f, -0.063065f, -0.038790f,
    0.037511f, -0.009321f, -0.017253f, -0.012413f, -0.049000f, 0.019335f, 0.048435f, -0.054700f,
    -0.032412f, -0.030573f, -0.064216f, -0.067863f, -0.022451f, 0.051628f, -0.089004f, -0.012984f,
    -0.008196f, 0.014030f, 0.098281f, -0.015425f, -0.028223f, -0.057483f, 0.033241f, -0.001354f,
    -0.051339f, -0.069546f, 0.060886f, -0.040486f, 0.004241f, -0.026291f, 0.040424f, -0.050794f,
    -0.011156f, -0.005435f, 0.042880f, -0.020071f, -0.006847f, -0.051008f, -0.040430f, -0.012630f,
    0.012258f, -0.071049f, -0.024990f, 0.132698f, 0.005314f, -0.030183f, -0.007088f, -0.050905f,
    0.003018f, 0.003562f, -0.039598f, -0.030800f, 0.007346f, 0.018164f, 0.026387f, 0.006180f,
    -0.073151f, -0.059910f, -0.003301f, 0.076473f, -0.023445f, -0.042390f, 0.050969f, -0.052405f,
    0.031977f, -0.003460f, 0.079085f, 0.041456f, -0.019193f, -0.081120f, -0.077096f, -0.001320f,
    -0.000154f, -0.034040f, 0.018932f, 0.001508f, -0.033971f, -0.049424f, 0.004678f, -0.048548f,
    -0.077060f, 0.018134f, -0.045123f, 0.025046f, -0.020479f, 0.050006f, 0.041934f, -0.009691f,
    0.014682f, 0.017291f, -0.016234f, 0.032847f, -0.013046f, -0.029574f, -0.040501f, -0.022704f,
    0.085009f, 0.040242f, -0.017112f, -0.070402f, 0.006860f, -0.019623f, -0.052464f, -0.042334f,
    0.022376f, -0.013459f, 0.067784f, 0.012821f, -0.006393f, 0.045069f, 0.019963f, -0.096051f,
    -0.104511f, -0.069724f, -0.015597f, -0.054759f, 0.025299f, -0.038751f, 0.017403f, -0.073072f,
    0.070831f, -0.008961f, 0.052470f, -0.007052f, -0.054702f, 0.035708f, -0.023403f, 0.026019f,
    0.040624f, -0.102136f, -0.018829f, 0.004380f, 0.040225f, -0.046255f, -0.014891f, -0.055688f,
    0.027580f, -0.016291f, -0.009939f, -0.059180f, -0.035641f, -0.016137f, -0.048588f, 0.000753f,
    0.040095f, -0.040679f, 0.007469f, -0.004207f, -0.038220f, 0.015208f, 0.114994f, 0.077950f,
    0.024926f, -0.000434f, 0.056662f, 0.017509f, 0.102063f, -0.013015f, -0.000735f, 0.071376f,
    0.001977f, -0.064471f, -0.017545f, 0.037457f, -0.045731f, -0.003367f, -0.012615f, -0.053741f,
    -0.028046f, -0.042237f, 0.057974f, -0.053820f, -0.032923f, -0.041143f, 0.008256f, 0.065358f,
    -0.023295f, -0.006443f, 0.105771f, -0.023991f, 0.025836f, 0.007926f, -0.046889f, 0.008361f,
    -0.049921f, -0.028709f, -0.091147f, -0.036849f, 0.002022f, -0.050411f, -0.022042f, 0.001214f,
    0.104165f, 0.027869f, 0.019013f, 0.022719f, 0.029326f, 0.059998f, 0.039377f, -0.035232f,
    -0.024666f, 0.008574f, 0.040049f, 0.042298f, 0.018054f, 0.015350f, -0.042133f, -0.015204f,
    -0.003452f, 0.006858f, -0.040486f, -0.006481f, -0.019831f, 0.054542f, 0.002251f, -0.008255f,
    0.088078f, -0.034360f, 0.018169f, -0.043431f, -0.001152f, -0.037115f, -0.064117f, -0.073793f,
    0.013609f, -0.051075f, -0.008624f, -0.041467f, 0.000577f, 0.019032f, 0.087929f, 0.027168f,
    0.053512f, 0.045793f, 0.040674f, 0.021839f, -0.087043f, -0.047893f, 0.004392f, -0.071036f,
    -0.010171f, 0.020942f, -0.065475f, 0.008890f, -0.011566f, -0.007070f, 0.028373f, 0.047657f,
    -0.049650f, 0.009027f, -0.038227f, -0.060579f, 0.037420f, -0.031060f, -0.007713f, 0.052370f,
    -0.036552f, -0.037123f, -0.003039f, -0.040547f, -0.008940f, 0.016749f, -0.005593f, 0.036700f,
    0.019318f, -0.030602f, -0.008390f, -0.031953f, 0.047772f, -0.037749f, -0.012156f, -0.005150f,
    -0.000379f, 0.034130f, 0.067425f, 0.037967f, 0.042031f, 0.021856f, 0.041897f, -0.026256f,
    -0.026761f, 0.013390f, -0.101635f, -0.057800f, -0.026624f, -0.013578f, -0.076710f, 0.047082f,
    0.029052f, -0.016426f, 0.026089f, 0.054489f, 0.031419f, -0.050972f, 0.019126f, -0.052824f,
    -0.022938f, -0.010975f, 0.012187f, -0.015825f, 0.137042f, -0.010564f, -0.101883f, -0.011445f,
    0.052812f, 0.053030f, 0.030419f, 0.052775f, -0.008556f, -0.021747f, 0.001153f, -0.069010f,
    0.029447f, -0.133029f, -0.018932f, 0.044360f, -0.046039f, 0.062189f, 0.029310f, -0.012743f,
    -0.010622f, 0.059674f, -0.035479f, 0.000360f, -0.073855f, -0.010353f, -0.035964f, 0.042127f,
    0.015623f, -0.001339f, -0.039020f, -0.010203f, -0.006951f, 0.017273f, -0.086365f, 0.019917f,
    -0.031601f, -0.020345f, 0.039450f, 0.025460f, 0.022947f, -0.099258f, -0.012162f, -0.042335f,
    0.002927f, 0.017768f, 0.034269f, -0.000873f, 0.027075f, 0.069176f, -0.053078f, -0.039325f,
    -0.017829f, -0.044954f, -0.071433f, 0.124166f, -0.041909f, 0.059494f, 0.019494f, 0.033506f,
    -0.003637f, 0.041564f, -0.030850f, 0.005457f, 0.005627f, -0.016718f, 0.039813f, 0.055316f,
    0.033616f, -0.035427f, 0.042715f, -0.016295f, 0.002769f, -0.033931f, -0.017030f, 0.011466f,
    0.011619f, -0.012805f, -0.032313f, 0.047464f, -0.038990f, -0.015011f, 0.073109f, -0.004652f,
    0.039238f, -0.080350f, -0.040912f, -0.009986f, 0.019268f, -0.006074f, 0.038906f, -0.074401f,
};

struct Value {
    size_t index;
    float value;
};

// Selected values of more windows. jfk.wav samples [16000, 176000).
const Value kSecondWindow[] = {{0, -0.043117f},  {1, 0.031055f},   {3, 0.066851f},
                               {100, 0.005276f}, {255, -0.006738f}, {256, 0.012645f},
                               {400, -0.066989f}, {511, -0.067969f}};
// [160000, 176000): one second, which fits the window ten times.
const Value kRepeatedSecond[] = {{0, -0.005254f},  {6, 0.056568f},   {7, 0.047716f},
                                 {100, -0.027114f}, {255, 0.002063f}, {256, -0.010093f},
                                 {400, -0.045165f}, {511, -0.084510f}};
// [0, 112000): seven seconds, which fit once; the last three are silence.
const Value kSevenSeconds[] = {{0, -0.058428f},   {1, 0.043128f},   {3, 0.106321f},
                               {100, -0.031605f}, {255, -0.080421f}, {256, 0.069611f},
                               {400, 0.022948f},  {511, -0.054248f}};
// [0, 1): one sample of the recording, three at 48 kHz, 160000 times over.
const Value kOneSample[] = {{0, 0.003869f},   {3, -0.060487f},  {5, 0.052191f},
                            {100, 0.008907f}, {255, -0.075999f}, {256, 0.090973f},
                            {400, 0.074180f}, {511, -0.013638f}};

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(aa * bb);
}

// How far an embedding may be from the reference. Its 512 values have unit
// length together, so a typical one is 0.04. In 32-bit floats (ggml's CPU
// backend) the network agrees with the reference to the sixth decimal. A
// device computes in 16-bit floats (see speaker-embedding-model-test):
// OpenVINO's CPU device, in bf16, is 0.0008 off on one value with a cosine
// of 0.99998. So a device gets
// room for half-float arithmetic and the CPU backend gets none, and either
// catches a wrong layer, which moves the cosine below 0.99.
struct Tolerance {
    float per_value;
    double cosine;
};

Tolerance tolerance_on(const AudioModelDevice& device) {
    return device.device == nullptr ? Tolerance{.per_value = 2e-5f, .cosine = 0.9999999}
                                    : Tolerance{.per_value = 0.003f, .cosine = 0.9998};
}

// A device may order its sums differently from one run to the next. For
// values of a unit vector that is in the sixth decimal; a state carried
// between windows moves them in the second.
constexpr float kRepeatOnDevice = 1e-4f;

// A 16 kHz stretch with every sample held three times: 48 kHz.
std::vector<float> held(std::span<const float> pcm16) {
    std::vector<float> pcm48(pcm16.size() * 3);
    for (size_t i = 0; i < pcm16.size(); i++) {
        pcm48[3 * i] = pcm48[3 * i + 1] = pcm48[3 * i + 2] = pcm16[i];
    }
    return pcm48;
}

void require_unit_length(const std::vector<float>& got, const std::string& what) {
    double squares = 0.0;
    for (const float value : got) {
        require(std::isfinite(value), what + ": every value is finite");
        squares += static_cast<double>(value) * value;
    }
    require(std::abs(squares - 1.0) < 1e-5,
            what + ": the embedding has unit length, got " + std::to_string(std::sqrt(squares)));
}

void verify_embedding(const std::vector<float>& got, const std::vector<float>& expected,
                      const AudioModelDevice& device, const std::string& what) {
    require(got.size() == expected.size(), what + ": 512 values");
    require_unit_length(got, what);
    const Tolerance allowed = tolerance_on(device);
    float worst = 0.0f;
    for (size_t i = 0; i < got.size(); i++) {
        worst = std::max(worst, std::fabs(got[i] - expected[i]));
    }
    const double similarity = cosine(got, expected);
    std::println("audio-embedding-model-test: {}: cosine to the reference {:.7f}, largest "
                 "difference {:.6f}",
                 what, similarity, worst);
    require(worst <= allowed.per_value && similarity >= allowed.cosine,
            what + ": differs from the reference by " + std::to_string(worst) + ", cosine " +
                std::to_string(similarity) + " on " + device.label);
}

void verify_values(const std::vector<float>& got, std::span<const Value> expected,
                   const AudioModelDevice& device, const std::string& what) {
    require(got.size() == 512, what + ": 512 values");
    require_unit_length(got, what);
    const Tolerance allowed = tolerance_on(device);
    for (const Value& value : expected) {
        std::println("audio-embedding-model-test: {}: [{}] {:.6f} (reference {:.6f})", what,
                     value.index, got[value.index], value.value);
        require(std::fabs(got[value.index] - value.value) <= allowed.per_value,
                what + ": value " + std::to_string(value.index) + " is " +
                    std::to_string(got[value.index]) + ", reference " +
                    std::to_string(value.value) + " on " + device.label);
    }
}

void verify_published_model(const std::string& models_dir, const std::vector<float>& jfk) {
    const std::string id = kId;
    const std::string path = asr::engine::audio_model_dir(models_dir, id) + "/pytorch_model.bin";
    const AudioModelDevice device = test_device();
    const int threads =
        static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1U, 8U));
    AudioEmbeddingModel model(id, path, device, threads);

    require(model.id() == id, "id");
    require(model.sample_rate() == 48000, "the model hears 48 kHz");
    require(model.window_samples() == kWindow, "one window is 10 s");
    require(model.dimensions() == 512, "512 values");
    // The audio tower's 28 million parameters and the attention biases laid
    // out per window; the text tower's 125 million stay in the file.
    require(model.weights_bytes() > 110'000'000 && model.weights_bytes() < 160'000'000,
            "the audio tower alone is on the device, got " +
                std::to_string(model.weights_bytes()) + " bytes");
    require(model.compute_bytes() > 0, "working memory is reserved");

    const asr::engine::StagePlacement& warmup = model.warmup_placement();
    require(warmup.compute_nodes > 0 && warmup.on_device == warmup.compute_nodes,
            "warmup ran " + std::to_string(warmup.on_device) + " of " +
                std::to_string(warmup.compute_nodes) + " compute nodes on " +
                model.device_label());

    require(jfk.size() == 176000, "jfk.wav is 11 s at 16 kHz");
    const std::span<const float> pcm16(jfk);
    const std::vector<float> first_pcm = held(pcm16.first(160000));
    require(first_pcm.size() == kWindow, "ten seconds held are one window");

    const std::vector<float> first = model.embed(first_pcm);
    verify_embedding(first, kFirstWindow, device, "first window");
    const std::vector<float> second = model.embed(held(pcm16.subspan(16000, 160000)));
    verify_values(second, kSecondWindow, device, "second window");
    // Clips shorter than the window are filled the way the publisher's
    // preprocessing fills them: repeated as often as they fit whole, the
    // rest silent.
    verify_values(model.embed(held(pcm16.last(16000))), kRepeatedSecond, device,
                  "one second, repeated ten times");
    verify_values(model.embed(held(pcm16.first(112000))), kSevenSeconds, device,
                  "seven seconds, then silence");
    verify_values(model.embed(held(pcm16.first(1))), kOneSample, device, "one sample");

    // What the embedding is for: stretches that sound alike lie close, and
    // a different sound lies apart.
    std::vector<float> noise(kWindow);
    uint32_t state = 12345;
    for (float& sample : noise) {
        state = state * 1664525U + 1013904223U;
        sample = (static_cast<float>(state >> 8) / 8388608.0f - 1.0f) * 0.1f;
    }
    const double same_speech = cosine(first, second);
    const double to_noise = cosine(first, model.embed(noise));
    std::println("audio-embedding-model-test: cosine between two windows of one speech "
                 "{:.3f}, to white noise {:.3f}",
                 same_speech, to_noise);
    require(same_speech > 0.8 && to_noise < same_speech - 0.3,
            "one recording's windows are alike and unlike noise");

    // Same input, same output: nothing carries over between windows.
    require_same_scores(first, model.embed(first_pcm), device,
                        "embedding is stateless: the same window twice", kRepeatOnDevice);

    // Every clip length costs the same memory: one graph serves them all.
    const uint64_t resident_before = resident_bytes();
    const uint64_t device_before = drm_device_bytes();
    for (size_t tenths = 1; tenths <= 16; tenths++) {
        require(model.embed(std::span<const float>(first_pcm).first(tenths * 4800)).size() == 512,
                std::to_string(tenths) + " tenths of a second are embedded");
    }
    const uint64_t resident_after = resident_bytes();
    const uint64_t device_after = drm_device_bytes();
    const uint64_t resident_grown =
        resident_after > resident_before ? resident_after - resident_before : 0;
    const uint64_t device_grown = device_after > device_before ? device_after - device_before : 0;
    std::println("audio-embedding-model-test: {} on {}: 16 more clip lengths grew the process "
                 "by {} bytes (to {}) and its graphics device memory by {} bytes (to {})",
                 id, model.device_label(), resident_grown, resident_after, device_grown,
                 device_after);
    require_memory_was_read(resident_before, resident_after);
    require(resident_grown < model.weights_bytes() / 2 && device_grown < model.weights_bytes() / 2,
            id + ": 16 more clip lengths grew the process by " + std::to_string(resident_grown) +
                " bytes and its graphics device memory by " + std::to_string(device_grown) +
                " bytes on " + model.device_label());

    require(!thrown_by([&] { (void)model.embed({}); }).empty(), "an empty window is refused");
    const std::vector<float> too_long(kWindow + 1, 0.0f);
    require(!thrown_by([&] { (void)model.embed(too_long); }).empty(),
            "a window longer than the model's is refused");

    // Concurrent streams share the model; inferences are serialized.
    std::vector<std::thread> workers;
    std::vector<std::vector<float>> results(4);
    for (size_t i = 0; i < results.size(); i++) {
        workers.emplace_back([&, i] { results[i] = model.embed(first_pcm); });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (const std::vector<float>& result : results) {
        require_same_scores(first, result, device, "concurrent embedding", kRepeatOnDevice);
    }

    require(model.off_device_nodes() == 0,
            std::to_string(model.off_device_nodes()) + " compute nodes left " +
                model.device_label());
    std::println("audio-embedding-model-test: {} on {}: {} compute nodes, {} on device, "
                 "weights {} bytes, compute {} bytes, warmup {} ms",
                 id, model.device_label(), warmup.compute_nodes, warmup.on_device,
                 model.weights_bytes(), model.compute_bytes(), model.warmup_ms());
}

// A model authored by the test, on the same device: other sizes of the same
// network, and what the loader refuses.
void verify_synthetic_models() {
    const AudioModelDevice device = test_device();
    const std::string scratch =
        (std::filesystem::temp_directory_path() /
         ("grpc-asr-audio-embedding-model-test-" + std::to_string(getpid())))
            .string();
    std::filesystem::create_directories(scratch);
    const HtsatConfig config = synthetic_clap_config();
    const std::string good = scratch + "/pytorch_model.bin";
    synthetic_torch::write_file(good, synthetic_clap_checkpoint(config));

    std::vector<float> tone(config.window_samples);
    for (size_t i = 0; i < tone.size(); i++) {
        tone[i] = 0.3f * std::sin(0.05f * static_cast<float>(i));
    }
    {
        AudioEmbeddingModel model("synthetic", good, device, 2, config);
        const asr::engine::StagePlacement& warmup = model.warmup_placement();
        require(warmup.compute_nodes > 0 && warmup.on_device == warmup.compute_nodes,
                "the synthetic model runs whole on " + model.device_label());
        require(model.window_samples() == 96000 && model.dimensions() == 8, "its sizes");
        const std::vector<float> whole = model.embed(tone);
        require_unit_length(whole, "synthetic");
        const std::vector<float> half = model.embed(std::span<const float>(tone).first(48000));
        require_unit_length(half, "synthetic, half a window");
        // Half a window fits twice: the input is the half repeated, not the
        // half and silence.
        std::vector<float> twice(tone.begin(), tone.begin() + 48000);
        twice.insert(twice.end(), tone.begin(), tone.begin() + 48000);
        require_same_scores(half, model.embed(twice), device,
                            "a clip that fits twice is embedded as itself twice",
                            kRepeatOnDevice);
        require(model.off_device_nodes() == 0, "no synthetic node left the device");
    }
    {
        // A window whose spectrogram already has the image's 256 frames:
        // nothing is stretched.
        HtsatConfig exact = config;
        exact.window_samples = 255 * exact.hop;
        AudioEmbeddingModel model("synthetic", good, device, 2, exact);
        require_unit_length(model.embed(std::span<const float>(tone).first(50000)),
                            "synthetic, no stretch");
    }

    const auto refusal = [&](const std::string& path, const HtsatConfig& with) {
        return thrown_by([&] { AudioEmbeddingModel model("x", path, device, 1, with); });
    };
    std::string message = refusal(scratch + "/absent.bin", config);
    require(message.contains("cannot open weights file"), "a missing file is refused: " + message);

    const auto faulty = [&](SyntheticClapFault fault) {
        const std::string path = scratch + "/faulty.bin";
        synthetic_torch::write_file(path, synthetic_clap_checkpoint(config, fault));
        return refusal(path, config);
    };
    message = faulty(SyntheticClapFault::kTransposedPositionIndex);
    require(message.contains("does not number relative positions the way this model reads"),
            "a checkpoint that numbers window pairs another way is refused: " + message);
    message = faulty(SyntheticClapFault::kFloatPositionIndex);
    require(message.contains("relative_position_index' is not an I64 [64, 64] tensor"),
            "a position index of another type is refused: " + message);
    message = faulty(SyntheticClapFault::kNegativeVariance);
    require(message.contains("batch_norm.running_var is negative"),
            "a negative variance is refused: " + message);
    message = faulty(SyntheticClapFault::kNoProjection);
    require(message.contains("has no tensor 'audio_projection.linear1.weight'"),
            "a checkpoint without the audio projection is refused: " + message);

    // The file is of one size and the configuration of another.
    HtsatConfig wider = config;
    wider.embed_dim = 16;
    message = refusal(good, wider);
    require(message.contains("patch_embed.proj.weight") && message.contains("expected F32"),
            "a checkpoint of another size is refused: " + message);

    // Configurations no HTSAT has.
    HtsatConfig bad = config;
    bad.heads = {2};
    require(refusal(good, bad).contains("depths and heads must name the same stages"),
            "stages without heads are refused");
    bad = config;
    bad.window = 6;
    require(refusal(good, bad).contains("whole windows"),
            "a grid that is not whole windows is refused");
    bad = config;
    bad.heads = {3, 4};
    require(refusal(good, bad).contains("head count that divides its channels"),
            "heads that do not divide the channels are refused");
    bad = config;
    bad.window_samples = 400 * bad.hop;
    require(refusal(good, bad).contains("must fit the image's time axis"),
            "a window with more frames than the image has columns is refused");
    bad = config;
    bad.n_mels = 24;
    require(refusal(good, bad).contains("spec_size must be a multiple of n_mels"),
            "mel bands that do not fold into the image are refused");

    // Not a checkpoint at all.
    {
        std::ofstream(scratch + "/text.bin") << "{\"not\": \"weights\"}";
    }
    message = refusal(scratch + "/text.bin", config);
    require(message.contains("not a PyTorch checkpoint archive"),
            "a file that is no checkpoint is refused: " + message);
    std::filesystem::remove_all(scratch);
}

}  // namespace

int main() {
    try {
        verify_synthetic_models();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    const char* models_dir = env_or_null("GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    const char* sample = env_or_null("GRPC_ASR_TEST_SAMPLE");
    if (models_dir == nullptr ||
        !std::filesystem::exists(asr::engine::audio_model_dir(models_dir, kId) +
                                 "/pytorch_model.bin")) {
        return missing_model_input(std::string("no ") + kId +
                                   " weights under $GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    }
    const std::string wav = sample == nullptr ? "" : slurp(sample);
    if (wav.empty()) {
        return missing_model_input("no fixture wav at $GRPC_ASR_TEST_SAMPLE");
    }
    try {
        verify_published_model(models_dir, pcm_from_wav(wav));
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("audio-embedding-model-test: ok");
    return 0;
}
