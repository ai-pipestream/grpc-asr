// The ECAPA-TDNN speaker encoder on ggml against SpeechBrain.
//
// The expected embeddings are SpeechBrain 1.1.2's own modules (Fbank,
// InputNormalization, ECAPA_TDNN) built with the settings of
// speechbrain/spkrec-ecapa-voxceleb and loaded with its published weights,
// on 3 s windows of whisper.cpp's jfk.wav. They hold on every backend to
// the tolerance below; the device is named by GRPC_ASR_TEST_AUDIO_DEVICE as
// in audio-event-model-test. The test fails when the device cannot be
// opened or when a compute node runs anywhere else.
//
// Needs GRPC_ASR_TEST_AUDIO_MODELS_DIR (holding audio/ecapa-voxceleb, as
// scripts/fetch-audio-models.sh writes it) and GRPC_ASR_TEST_SAMPLE; skips
// with 77 when either is absent.

#include "engine/speaker_embedding_model.h"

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
#include "synthetic_torch.h"

using asr::engine::AudioModelDevice;
using asr::engine::SpeakerEmbeddingModel;

namespace {

constexpr size_t kWindow = 48000;

// jfk.wav samples [0, 48000).
const std::vector<float> kFirstWindow = {
    32.5324f, -33.7357f, 0.1329f, 18.4534f, 6.4637f, 4.6980f, 21.5515f, -22.1483f,
    -5.2670f, -15.3238f, 19.0271f, -5.9454f, 36.2047f, -2.7416f, 65.4532f, -11.4045f,
    34.8294f, -30.6664f, -22.6071f, 12.8395f, -9.9421f, -25.8785f, 45.7213f, -53.5217f,
    -10.6390f, -0.6910f, 1.4838f, 16.1595f, 7.3066f, -63.7385f, 37.6343f, -54.8070f,
    -15.0833f, -25.6483f, 18.0529f, 55.8532f, 7.7204f, 39.4699f, 30.9991f, -10.4209f,
    46.2008f, -7.7067f, 6.9384f, 7.9934f, 19.2837f, -51.0267f, -20.9662f, -20.2737f,
    25.3135f, -34.1311f, -11.4174f, -5.0559f, 31.2886f, -30.3907f, 32.4630f, 13.3461f,
    -27.1339f, -8.8636f, -0.1860f, 40.7007f, 5.7425f, -1.0240f, 8.4505f, -14.3924f,
    -46.8130f, 10.1769f, 15.2048f, 34.5102f, 16.8293f, -12.2691f, 37.2242f, 11.0533f,
    8.1086f, -13.0015f, -14.0180f, -11.7256f, -22.9157f, 8.0195f, 45.9570f, 8.3355f,
    -27.5998f, 22.9402f, -21.1351f, -23.1825f, 18.7591f, 48.1291f, -41.7080f, 6.3771f,
    12.2620f, 12.4915f, -44.8862f, -48.1443f, -2.7690f, 11.7529f, -27.4003f, 59.8382f,
    -12.5809f, -14.0710f, 3.9638f, 48.2752f, -29.6890f, 39.2105f, 20.6898f, 8.1090f,
    13.1411f, -11.6382f, 13.6910f, 22.7923f, -27.5563f, 6.7818f, -1.5025f, 8.9587f,
    -22.8298f, 5.0512f, -1.6222f, -39.4794f, -7.1358f, -22.9095f, -13.6488f, 3.4867f,
    -2.1043f, -9.0858f, 6.7550f, 1.4317f, 18.7634f, -26.3676f, -6.0679f, -30.5346f,
    0.5950f, 16.4254f, -9.3305f, 4.2091f, -28.0343f, -4.0276f, 16.5011f, -22.1573f,
    -29.5495f, -11.9582f, -4.8472f, -2.6172f, -21.1782f, 0.1595f, 26.6881f, -36.8364f,
    -6.9126f, -24.8164f, -5.0245f, 11.2584f, -19.0787f, 33.3171f, 2.2973f, 16.8393f,
    7.3723f, -20.1570f, 12.4104f, -7.2333f, 30.6027f, -3.3483f, -44.6934f, 14.6068f,
    -18.0874f, -8.1219f, -12.7988f, -5.8042f, 11.7405f, 6.8370f, -4.2657f, -5.2363f,
    41.5705f, -21.4117f, 39.2525f, 25.5971f, -7.4267f, -6.8341f, -32.9926f, 0.7881f,
    -6.6278f, -0.8621f, 0.2866f, 53.6171f, -13.6784f, 3.0623f, 27.3514f, 7.4066f,
    40.3622f, 0.6781f, 17.5983f, -8.6499f, 43.7845f, -14.2344f, -20.9404f, -28.0626f,
};

// jfk.wav samples [160000, 176000), one second, repeated to fill a window.
const std::vector<float> kRepeatedSecond = {
    -33.0876f, -48.4574f, -40.4199f, 59.2097f, 1.8605f, 19.9269f, 6.7224f, -46.3673f,
    8.2256f, -34.2588f, -6.0934f, -6.0036f, 23.4029f, -33.6326f, 9.0000f, 25.5888f,
    7.6519f, 3.3416f, -7.4830f, -41.5172f, 0.5283f, 30.1139f, -9.6244f, -30.5934f,
    -56.5714f, 19.2726f, -6.1273f, 15.1991f, 7.0759f, 18.2084f, -0.4378f, -6.0901f,
    -23.9957f, 5.5439f, 28.1523f, -10.5969f, 52.2755f, 39.7952f, 6.3094f, -24.3028f,
    53.7491f, -35.5885f, -6.3765f, -25.3315f, 12.6127f, -36.0592f, -42.7025f, -16.9864f,
    -9.8826f, 4.8190f, -15.5845f, -30.1235f, -6.4718f, -6.4528f, -1.3411f, 50.3301f,
    -27.0537f, 23.1509f, -1.9452f, 9.3880f, -3.7882f, 17.4611f, -5.1149f, 5.8344f,
    -11.4193f, 19.3380f, -51.3378f, 17.9681f, 43.2333f, -25.1627f, 9.3947f, -8.5916f,
    -20.7089f, -6.1905f, 39.2006f, -15.7587f, 9.6809f, 29.2587f, 8.1827f, -14.5370f,
    -2.6891f, -16.5182f, -23.0336f, 34.1836f, 10.5758f, 27.8487f, -37.4690f, -10.5731f,
    48.9027f, -4.6995f, -25.2711f, -47.7427f, -7.8239f, 29.1485f, 19.3419f, 12.3470f,
    -20.0401f, 28.6972f, -9.5377f, 38.0288f, 14.6839f, 23.5724f, -9.0204f, 68.6122f,
    -32.8403f, -8.0353f, 19.7050f, 12.0655f, -3.0100f, 26.6455f, -28.9821f, 12.5956f,
    -12.9341f, 47.8439f, -11.3910f, -28.5075f, 2.5363f, -10.5930f, -2.2314f, 14.4679f,
    81.6194f, -22.2777f, -3.6228f, 5.0591f, 29.8480f, -82.9220f, 49.7083f, 3.3014f,
    2.3267f, 17.0537f, -40.9256f, -22.6961f, 23.4335f, 17.5677f, 14.0145f, -14.6547f,
    -16.2756f, 18.5728f, 10.9222f, -8.7627f, -1.2204f, -6.0568f, 24.1411f, 27.3906f,
    41.1961f, -55.1894f, 25.0746f, -41.2044f, -23.5942f, 36.6426f, -6.4699f, 41.1012f,
    22.4836f, -5.3439f, 4.7141f, -31.9874f, -22.9577f, -29.6801f, -43.7390f, 4.6395f,
    -14.7986f, 18.5403f, -31.6236f, 33.4391f, -21.2148f, -9.5242f, -1.4514f, 54.2694f,
    -8.4035f, 12.5789f, 40.4186f, 7.6938f, -47.5591f, 4.5674f, 10.7769f, -6.8349f,
    11.5184f, 20.0973f, -34.1425f, 42.6806f, -44.6643f, 16.8163f, 18.2460f, 36.5556f,
    50.5920f, -9.8430f, -15.4829f, 6.5529f, -5.4421f, 9.5250f, -8.1278f, -2.8004f,
};

struct Value {
    size_t index;
    float value;
};

// Selected values of two more windows.
const Value kSecondWindow[] = {{0, 10.059556f},   {1, -20.869740f}, {2, -22.619986f},
                               {50, 16.670929f},  {100, -41.403545f}, {150, 13.054618f},
                               {191, -12.658995f}};
const Value kLastWindow[] = {{0, -35.709797f},  {1, -18.761482f}, {2, -46.361553f},
                             {50, 19.146124f},  {100, -6.951697f}, {150, 19.554138f},
                             {191, -2.125594f}};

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

// How far an embedding may be from the reference. Its values are in the tens
// and its length is near 340. In 32-bit floats (ggml's CPU backend) the
// network agrees with the reference to 0.0005 per value. A device computes in
// 16-bit floats: OpenVINO's default on a Xeon with AMX is bf16, measured here
// as 0.63 off on one value and a cosine of 0.99995, and the same graph asked
// for f32 on that device is back at 0.0005. So a device gets room for
// half-float arithmetic and the CPU backend gets none, and either catches a
// wrong layer, which moves the cosine below 0.99.
struct Tolerance {
    float per_value;
    double cosine;
};

Tolerance tolerance_on(const AudioModelDevice& device) {
    return device.device == nullptr ? Tolerance{.per_value = 0.01f, .cosine = 0.999999}
                                    : Tolerance{.per_value = 1.5f, .cosine = 0.9995};
}

// A device may order its sums differently from one run to the next. For
// values in the tens that is a few ten-thousandths; a state carried between
// windows moves them by whole units.
constexpr float kRepeatOnDevice = 0.02f;

void verify_embedding(const std::vector<float>& got, const std::vector<float>& expected,
                      const AudioModelDevice& device, const std::string& what) {
    require(got.size() == expected.size(), what + ": 192 values");
    const Tolerance allowed = tolerance_on(device);
    float worst = 0.0f;
    for (size_t i = 0; i < got.size(); i++) {
        worst = std::max(worst, std::fabs(got[i] - expected[i]));
    }
    const double similarity = cosine(got, expected);
    std::println("speaker-embedding-model-test: {}: cosine to the reference {:.6f}, largest "
                 "difference {:.4f}",
                 what, similarity, worst);
    require(worst <= allowed.per_value && similarity >= allowed.cosine,
            what + ": differs from the reference by " + std::to_string(worst) + ", cosine " +
                std::to_string(similarity) + " on " + device.label);
}

void verify_values(const std::vector<float>& got, std::span<const Value> expected,
                   const AudioModelDevice& device, const std::string& what) {
    const Tolerance allowed = tolerance_on(device);
    for (const Value& value : expected) {
        std::println("speaker-embedding-model-test: {}: [{}] {:.4f} (reference {:.4f})", what,
                     value.index, got[value.index], value.value);
        require(std::fabs(got[value.index] - value.value) <= allowed.per_value,
                what + ": value " + std::to_string(value.index) + " is " +
                    std::to_string(got[value.index]) + ", reference " +
                    std::to_string(value.value) + " on " + device.label);
    }
}

void verify_published_model(const std::string& models_dir, const std::vector<float>& jfk) {
    const std::string id = "ecapa-voxceleb";
    const std::string path = asr::engine::audio_model_dir(models_dir, id) + "/embedding_model.ckpt";
    const AudioModelDevice device = test_device();
    const int threads =
        static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1U, 8U));
    SpeakerEmbeddingModel model(id, path, device, threads);

    require(model.id() == id, "id");
    require(model.sample_rate() == 16000, "the model hears 16 kHz");
    require(model.window_samples() == kWindow, "one window is 3 s");
    require(model.dimensions() == 192, "192 values");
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

    const std::vector<float> first = model.embed(pcm.first(kWindow));
    verify_embedding(first, kFirstWindow, device, "first window");
    const std::vector<float> second = model.embed(pcm.subspan(kWindow, kWindow));
    verify_values(second, kSecondWindow, device, "second window");
    const std::vector<float> last = model.embed(pcm.last(kWindow));
    verify_values(last, kLastWindow, device, "last window");
    // A clip shorter than the window is repeated until it fills it.
    verify_embedding(model.embed(pcm.last(16000)), kRepeatedSecond, device,
                     "one second, repeated");

    // What the embedding is for: windows of one speaker lie closer to each
    // other than to noise.
    const double same_speaker = cosine(first, second);
    std::vector<float> noise(kWindow);
    uint32_t state = 12345;
    for (float& sample : noise) {
        state = state * 1664525U + 1013904223U;
        sample = (static_cast<float>(state >> 8) / 8388608.0f - 1.0f) * 0.1f;
    }
    const double to_noise = cosine(first, model.embed(noise));
    std::println("speaker-embedding-model-test: cosine between two windows of one speaker "
                 "{:.3f}, to white noise {:.3f}",
                 same_speaker, to_noise);
    require(same_speaker > 0.5 && to_noise < 0.3,
            "one speaker's windows are alike and unlike noise");

    // Same input, same output: nothing carries over between windows.
    require_same_scores(first, model.embed(pcm.first(kWindow)), device,
                        "embedding is stateless: the same window twice", kRepeatOnDevice);

    // Every clip length costs the same memory: one graph serves them all.
    const uint64_t resident_before = resident_bytes();
    const uint64_t device_before = drm_device_bytes();
    for (size_t tenths = 1; tenths <= 16; tenths++) {
        require(model.embed(pcm.first(tenths * 1600)).size() == 192,
                std::to_string(tenths) + " tenths of a second are embedded");
    }
    const uint64_t resident_after = resident_bytes();
    const uint64_t device_after = drm_device_bytes();
    const uint64_t resident_grown =
        resident_after > resident_before ? resident_after - resident_before : 0;
    const uint64_t device_grown = device_after > device_before ? device_after - device_before : 0;
    std::println("speaker-embedding-model-test: {} on {}: 16 more clip lengths grew the process "
                 "by {} bytes (to {}) and its graphics device memory by {} bytes (to {})",
                 id, model.device_label(), resident_grown, resident_after, device_grown,
                 device_after);
    require_memory_was_read(resident_before, resident_after);
    require(resident_grown < model.weights_bytes() && device_grown < model.weights_bytes(),
            id + ": 16 more clip lengths grew the process by " + std::to_string(resident_grown) +
                " bytes and its graphics device memory by " + std::to_string(device_grown) +
                " bytes on " + model.device_label());

    require(model.embed(pcm.first(1)).size() == 192, "one sample is embedded");
    require(!thrown_by([&] { (void)model.embed({}); }).empty(), "an empty window is refused");
    const std::vector<float> too_long(kWindow + 1, 0.0f);
    require(!thrown_by([&] { (void)model.embed(too_long); }).empty(),
            "a window longer than the model's is refused");

    // Concurrent streams share the model; inferences are serialized.
    std::vector<std::thread> workers;
    std::vector<std::vector<float>> results(4);
    for (size_t i = 0; i < results.size(); i++) {
        workers.emplace_back([&, i] { results[i] = model.embed(pcm.first(kWindow)); });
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
    std::println("speaker-embedding-model-test: {} on {}: {} compute nodes, {} on device, "
                 "weights {} bytes, compute {} bytes, warmup {} ms",
                 id, model.device_label(), warmup.compute_nodes, warmup.on_device,
                 model.weights_bytes(), model.compute_bytes(), model.warmup_ms());
}

void verify_bad_files(const std::string& models_dir) {
    const AudioModelDevice device = test_device();
    const std::string scratch =
        (std::filesystem::temp_directory_path() /
         ("grpc-asr-speaker-model-test-" + std::to_string(getpid())))
            .string();
    std::filesystem::create_directories(scratch);

    std::string message = thrown_by(
        [&] { SpeakerEmbeddingModel model("x", scratch + "/absent.ckpt", device, 1); });
    require(message.contains("cannot open weights file"), "a missing file is refused: " + message);

    // A checkpoint of another network: the first tensor asked for is not
    // there in the shape this one has.
    synthetic_torch::write_file(
        scratch + "/other.ckpt",
        synthetic_torch::checkpoint({{"blocks.0.conv.conv.weight", {4, 80, 5},
                                      std::vector<float>(4 * 80 * 5, 0.0f)}}));
    message = thrown_by(
        [&] { SpeakerEmbeddingModel model("x", scratch + "/other.ckpt", device, 1); });
    require(message.contains("is F32 [4, 80, 5], expected F32 [1024, 80, 5]"),
            "a checkpoint of another size is refused: " + message);

    // Not the weights file at all.
    const std::string config = asr::engine::audio_model_dir(models_dir, "ced-tiny") + "/config.json";
    if (std::filesystem::exists(config)) {
        message = thrown_by([&] { SpeakerEmbeddingModel model("x", config, device, 1); });
        require(message.contains("not a PyTorch checkpoint archive"),
                "a file that is no checkpoint is refused: " + message);
    }
    std::filesystem::remove_all(scratch);
}

}  // namespace

int main() {
    const char* models_dir = env_or_null("GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    const char* sample = env_or_null("GRPC_ASR_TEST_SAMPLE");
    if (models_dir == nullptr ||
        !std::filesystem::exists(asr::engine::audio_model_dir(models_dir, "ecapa-voxceleb") +
                                 "/embedding_model.ckpt")) {
        return missing_model_input(
            "no ecapa-voxceleb weights under $GRPC_ASR_TEST_AUDIO_MODELS_DIR");
    }
    const std::string wav = sample == nullptr ? "" : slurp(sample);
    if (wav.empty()) {
        return missing_model_input("no fixture wav at $GRPC_ASR_TEST_SAMPLE");
    }
    try {
        const std::vector<float> jfk = pcm_from_wav(wav);
        verify_published_model(models_dir, jfk);
        verify_bad_files(models_dir);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("speaker-embedding-model-test: ok");
    return 0;
}
