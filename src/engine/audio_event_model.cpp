#include "engine/audio_event_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <print>
#include <set>
#include <stdexcept>

#include "engine/audio_features.h"
#include "engine/safetensors.h"
#include "ggml.h"
#include "media/audio_decoder.h"
#include "metrics.h"
#include "util/json.h"

namespace asr::engine {

namespace {

using json::JsonValue;

// BatchNorm2d's default epsilon (CedModel.init_bn) and the two LayerNorm
// epsilons of the reference model: 1e-6 inside the encoder
// (partial(nn.LayerNorm, eps=1e-6)), PyTorch's default in the classifier.
constexpr float kBatchNormEps = 1e-5f;
constexpr float kEncoderNormEps = 1e-6f;
constexpr float kHeadNormEps = 1e-5f;

std::string read_text_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::invalid_argument("cannot open " + path);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// A config member that must be a whole number in [min, max].
size_t config_count(const JsonValue& root, std::string_view key, size_t min, size_t max,
                    const std::string& origin) {
    const JsonValue* value = root.find(key);
    if (value == nullptr || !value->is_number()) {
        throw std::invalid_argument(origin + ": '" + std::string(key) + "' is missing");
    }
    const double number = value->as_number();
    if (number != std::floor(number) || number < static_cast<double>(min) ||
        number > static_cast<double>(max)) {
        throw std::invalid_argument(origin + ": '" + std::string(key) + "' must be a whole number in [" +
                                    std::to_string(min) + ", " + std::to_string(max) + "]");
    }
    return static_cast<size_t>(number);
}

// A config member that must have exactly this value for the model to be
// one this code runs.
void config_requires(bool holds, std::string_view key, std::string_view supported,
                     const std::string& origin) {
    if (!holds) {
        throw std::invalid_argument(origin + ": '" + std::string(key) + "' is not " +
                                    std::string(supported) +
                                    "; this build runs the published CED models only");
    }
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

}  // namespace

CedConfig parse_ced_config(std::string_view json_text, const std::string& origin) {
    const std::optional<JsonValue> parsed = json::JsonParser(json_text).parse();
    if (!parsed.has_value() || !parsed->is_object()) {
        throw std::invalid_argument(origin + " is not a JSON object");
    }
    const JsonValue& root = *parsed;

    const JsonValue* model_type = root.find("model_type");
    config_requires(model_type != nullptr && model_type->is_string() &&
                        model_type->as_string() == "ced",
                    "model_type", "\"ced\"", origin);
    const JsonValue* pooling = root.find("pooling");
    config_requires(pooling != nullptr && pooling->is_string() && pooling->as_string() == "mean",
                    "pooling", "\"mean\"", origin);
    const JsonValue* qkv_bias = root.find("qkv_bias");
    config_requires(qkv_bias != nullptr && std::holds_alternative<bool>(qkv_bias->data) &&
                        std::get<bool>(qkv_bias->data),
                    "qkv_bias", "true", origin);
    const JsonValue* center = root.find("center");
    config_requires(center != nullptr && std::holds_alternative<bool>(center->data) &&
                        std::get<bool>(center->data),
                    "center", "true", origin);

    CedConfig config;
    config.embed_dim = config_count(root, "embed_dim", 1, 4096, origin);
    config.depth = config_count(root, "depth", 1, 64, origin);
    config.num_heads = config_count(root, "num_heads", 1, 64, origin);
    config.n_mels = config_count(root, "n_mels", 1, 512, origin);
    config.patch_size = config_count(root, "patch_size", 1, 64, origin);
    config.target_length = config_count(root, "target_length", 1, 1U << 16, origin);
    config.n_fft = config_count(root, "n_fft", 4, 1U << 16, origin);
    config.hop = config_count(root, "hop_size", 1, 1U << 16, origin);
    const size_t classes = config_count(root, "outputdim", 1, 1U << 20, origin);
    config_requires(config_count(root, "patch_stride", 1, 64, origin) == config.patch_size,
                    "patch_stride", "equal to patch_size", origin);
    config_requires(config_count(root, "win_size", 1, 1U << 16, origin) == config.n_fft, "win_size",
                    "equal to n_fft", origin);
    config_requires(config.embed_dim % config.num_heads == 0, "embed_dim",
                    "a multiple of num_heads", origin);
    config_requires(config.n_mels % config.patch_size == 0, "n_mels", "a multiple of patch_size",
                    origin);
    config_requires(config.target_length >= config.patch_size, "target_length",
                    "at least patch_size", origin);

    const JsonValue* mlp_ratio = root.find("mlp_ratio");
    if (mlp_ratio == nullptr || !mlp_ratio->is_number() || !(mlp_ratio->as_number() > 0.0)) {
        throw std::invalid_argument(origin + ": 'mlp_ratio' is missing");
    }
    // int(dim * mlp_ratio), as the reference computes the hidden width.
    config.mlp_hidden =
        static_cast<size_t>(static_cast<double>(config.embed_dim) * mlp_ratio->as_number());
    config_requires(config.mlp_hidden >= 1 && config.mlp_hidden <= (1U << 16), "mlp_ratio",
                    "a usable hidden width", origin);

    const JsonValue* f_min = root.find("f_min");
    const JsonValue* f_max = root.find("f_max");
    if (f_min == nullptr || !f_min->is_number()) {
        throw std::invalid_argument(origin + ": 'f_min' is missing");
    }
    config.f_min = f_min->as_number();
    // null means the Nyquist frequency, as torchaudio reads it.
    config.f_max = f_max != nullptr && f_max->is_number()
                       ? f_max->as_number()
                       : static_cast<double>(media::kModelSampleRate) / 2.0;

    const JsonValue* labels = root.find("id2label");
    if (labels == nullptr || !labels->is_object() || labels->as_object().size() != classes) {
        throw std::invalid_argument(origin + ": 'id2label' does not name each of the " +
                                    std::to_string(classes) + " classes once");
    }
    config.labels.resize(classes);
    for (size_t index = 0; index < classes; index++) {
        const JsonValue* label = labels->find(std::to_string(index));
        if (label == nullptr || !label->is_string() || label->as_string().empty()) {
            throw std::invalid_argument(origin + ": 'id2label' has no name for class " +
                                        std::to_string(index));
        }
        config.labels[index] = label->as_string();
    }
    return config;
}

struct AudioEventModel::Impl {
    struct Block {
        ggml_tensor* ln1_w = nullptr;
        ggml_tensor* ln1_b = nullptr;
        ggml_tensor* q_w = nullptr;
        ggml_tensor* q_b = nullptr;
        ggml_tensor* k_w = nullptr;
        ggml_tensor* k_b = nullptr;
        ggml_tensor* v_w = nullptr;
        ggml_tensor* v_b = nullptr;
        ggml_tensor* proj_w = nullptr;
        ggml_tensor* proj_b = nullptr;
        ggml_tensor* ln2_w = nullptr;
        ggml_tensor* ln2_b = nullptr;
        ggml_tensor* fc1_w = nullptr;
        ggml_tensor* fc1_b = nullptr;
        ggml_tensor* fc2_w = nullptr;
        ggml_tensor* fc2_b = nullptr;
    };

    struct Graph {
        ggml_context* ctx = nullptr;
        ggml_cgraph* graph = nullptr;
        ggml_tensor* patches = nullptr;
        ggml_tensor* positions = nullptr;
        ggml_tensor* key_bias = nullptr;
        ggml_tensor* pooling = nullptr;
        ggml_tensor* logits = nullptr;
    };

    std::string id;
    CedConfig config;
    AudioModelDevice device;
    int threads = 1;
    std::optional<LogMelFrontend> frontend;
    // Input BatchNorm folded to one multiply and one add per mel band.
    std::vector<float> band_scale;
    std::vector<float> band_shift;

    // Patches along the frequency axis, and the most along the time axis.
    size_t freq_patches = 0;
    size_t max_time_patches = 0;
    // Tokens of a full window, and of every graph.
    size_t max_tokens = 0;
    size_t patch_elements = 0;
    size_t max_nodes = 0;

    // The backend the model's weights and nodes live on (the device's, or
    // the CPU backend under the cpu backend) and the CPU backend ggml's
    // scheduler requires as its last entry (the same object on CPU).
    ggml_backend_t main_backend = nullptr;
    ggml_backend_t cpu_backend = nullptr;
    ggml_backend_dev_t required_device = nullptr;
    ggml_context* weights_ctx = nullptr;
    ggml_backend_buffer_t weights_buffer = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> graph_meta;

    ggml_tensor* patch_w = nullptr;
    ggml_tensor* patch_b = nullptr;
    // Position embedding of every token of a full window, [token][dim],
    // tokens time-major. It is a graph input, not a weight on the device:
    // a window of n tokens takes the first n rows and zeros after them, so
    // no node of the graph slices a weight by a length that changes from
    // window to window.
    std::vector<float> token_position;
    ggml_tensor* norm_w = nullptr;
    ggml_tensor* norm_b = nullptr;
    ggml_tensor* head_ln_w = nullptr;
    ggml_tensor* head_ln_b = nullptr;
    ggml_tensor* head_w = nullptr;
    ggml_tensor* head_b = nullptr;
    std::vector<Block> blocks;

    std::mutex mutex;
    StagePlacement warmup;
    bool armed = false;
    uint64_t off_device = 0;
    std::set<std::string> reported;
    uint64_t weights_bytes = 0;
    uint64_t compute_bytes = 0;
    uint64_t warmup_ms = 0;

    ~Impl() {
        if (sched != nullptr) {
            ggml_backend_sched_free(sched);
        }
        if (weights_buffer != nullptr) {
            ggml_backend_buffer_free(weights_buffer);
        }
        if (weights_ctx != nullptr) {
            ggml_free(weights_ctx);
        }
        if (main_backend != nullptr && main_backend != cpu_backend) {
            ggml_backend_free(main_backend);
        }
        if (cpu_backend != nullptr) {
            ggml_backend_free(cpu_backend);
        }
    }

    ggml_tensor* weight_1d(const std::string& name, size_t n) {
        ggml_tensor* tensor = ggml_new_tensor_1d(weights_ctx, GGML_TYPE_F32, static_cast<int64_t>(n));
        ggml_set_name(tensor, name.c_str());
        return tensor;
    }

    // A PyTorch [rows, cols] matrix: ggml counts the fastest dimension first.
    ggml_tensor* weight_2d(const std::string& name, size_t rows, size_t cols) {
        ggml_tensor* tensor = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_F32,
                                                 static_cast<int64_t>(cols),
                                                 static_cast<int64_t>(rows));
        ggml_set_name(tensor, name.c_str());
        return tensor;
    }

    static void upload(ggml_tensor* tensor, std::span<const float> values) {
        if (values.size_bytes() != ggml_nbytes(tensor)) {
            throw std::logic_error("audio event model: weight size mismatch for " +
                                   std::string(tensor->name));
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size_bytes());
    }

    void open_backends() {
        cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (cpu_backend == nullptr) {
            throw std::runtime_error("audio event model '" + id +
                                     "': ggml's CPU backend did not start");
        }
        if (device.device == nullptr) {
            main_backend = cpu_backend;
        } else {
            main_backend = ggml_backend_dev_init(device.device, nullptr);
            if (main_backend == nullptr) {
                throw std::runtime_error(device.requirement + ": audio event model '" + id +
                                         "' could not open " + device.label +
                                         "; nothing runs on the CPU instead");
            }
        }
        required_device = ggml_backend_get_device(main_backend);
    }

    void load_weights(const SafetensorsFile& file) {
        const size_t dim = config.embed_dim;
        const size_t patch = config.patch_size;
        const size_t classes = config.labels.size();

        // Tensors of the weights context: 8 outside the blocks, 16 a block.
        const size_t tensor_count = 8 + 16 * config.depth;
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * tensor_count;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        weights_ctx = ggml_init(params);
        if (weights_ctx == nullptr) {
            throw std::runtime_error("audio event model '" + id + "': ggml context failed");
        }

        patch_w = weight_2d("patch_w", dim, patch_elements);
        patch_b = weight_1d("patch_b", dim);
        norm_w = weight_1d("norm_w", dim);
        norm_b = weight_1d("norm_b", dim);
        head_ln_w = weight_1d("head_ln_w", dim);
        head_ln_b = weight_1d("head_ln_b", dim);
        head_w = weight_2d("head_w", classes, dim);
        head_b = weight_1d("head_b", classes);
        blocks.resize(config.depth);
        // Every weight has a name of its own: ggml's OpenVINO backend keys the
        // constants of a graph by tensor name, and blocks that all called a
        // weight "q_w" ran with the first block's weights there.
        for (size_t i = 0; i < blocks.size(); i++) {
            Block& block = blocks[i];
            const std::string prefix = "blk." + std::to_string(i) + ".";
            block.ln1_w = weight_1d(prefix + "ln1_w", dim);
            block.ln1_b = weight_1d(prefix + "ln1_b", dim);
            block.q_w = weight_2d(prefix + "q_w", dim, dim);
            block.q_b = weight_1d(prefix + "q_b", dim);
            block.k_w = weight_2d(prefix + "k_w", dim, dim);
            block.k_b = weight_1d(prefix + "k_b", dim);
            block.v_w = weight_2d(prefix + "v_w", dim, dim);
            block.v_b = weight_1d(prefix + "v_b", dim);
            block.proj_w = weight_2d(prefix + "proj_w", dim, dim);
            block.proj_b = weight_1d(prefix + "proj_b", dim);
            block.ln2_w = weight_1d(prefix + "ln2_w", dim);
            block.ln2_b = weight_1d(prefix + "ln2_b", dim);
            block.fc1_w = weight_2d(prefix + "fc1_w", config.mlp_hidden, dim);
            block.fc1_b = weight_1d(prefix + "fc1_b", config.mlp_hidden);
            block.fc2_w = weight_2d(prefix + "fc2_w", dim, config.mlp_hidden);
            block.fc2_b = weight_1d(prefix + "fc2_b", dim);
        }

        weights_buffer = ggml_backend_alloc_ctx_tensors(weights_ctx, main_backend);
        if (weights_buffer == nullptr) {
            throw std::runtime_error(device.requirement + ": audio event model '" + id +
                                     "' could not allocate its weights on " + device.label);
        }
        ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        weights_bytes = ggml_backend_buffer_get_size(weights_buffer);

        const auto shape = [](std::initializer_list<size_t> dims) {
            return std::vector<size_t>(dims);
        };
        const auto read = [&](const std::string& name, const std::vector<size_t>& dims) {
            return file.f32(name, dims);
        };

        // The patch embedding is a convolution whose stride equals its
        // kernel, so it is a matrix over flattened patches; the weight's
        // [dim, 1, patch, patch] bytes are that matrix as they stand.
        upload(patch_w, read("encoder.patch_embed.proj.weight", shape({dim, 1, patch, patch})));
        upload(patch_b, read("encoder.patch_embed.proj.bias", shape({dim})));

        // time_pos_embed [1, dim, 1, T] and freq_pos_embed [1, dim, F, 1]
        // are added to the patch grid; one vector per token here, tokens
        // ordered time-major so that a shorter window is a prefix.
        const std::span<const float> time_embed =
            read("encoder.time_pos_embed", shape({1, dim, 1, max_time_patches}));
        const std::span<const float> freq_embed =
            read("encoder.freq_pos_embed", shape({1, dim, freq_patches, 1}));
        token_position.resize(freq_patches * max_time_patches * dim);
        for (size_t t = 0; t < max_time_patches; t++) {
            for (size_t f = 0; f < freq_patches; f++) {
                float* out = token_position.data() + (t * freq_patches + f) * dim;
                for (size_t c = 0; c < dim; c++) {
                    out[c] = time_embed[c * max_time_patches + t] + freq_embed[c * freq_patches + f];
                }
            }
        }

        upload(norm_w, read("encoder.norm.weight", shape({dim})));
        upload(norm_b, read("encoder.norm.bias", shape({dim})));
        upload(head_ln_w, read("outputlayer.0.weight", shape({dim})));
        upload(head_ln_b, read("outputlayer.0.bias", shape({dim})));
        upload(head_w, read("outputlayer.1.weight", shape({classes, dim})));
        upload(head_b, read("outputlayer.1.bias", shape({classes})));

        for (size_t i = 0; i < config.depth; i++) {
            const std::string prefix = "encoder.blocks." + std::to_string(i) + ".";
            Block& block = blocks[i];
            upload(block.ln1_w, read(prefix + "norm1.weight", shape({dim})));
            upload(block.ln1_b, read(prefix + "norm1.bias", shape({dim})));
            // One Linear(dim, 3 * dim) holds query, key and value in that
            // order; three matrices here, so each projection is its own node.
            const std::span<const float> qkv_w =
                read(prefix + "attn.qkv.weight", shape({3 * dim, dim}));
            const std::span<const float> qkv_b = read(prefix + "attn.qkv.bias", shape({3 * dim}));
            upload(block.q_w, qkv_w.subspan(0, dim * dim));
            upload(block.k_w, qkv_w.subspan(dim * dim, dim * dim));
            upload(block.v_w, qkv_w.subspan(2 * dim * dim, dim * dim));
            upload(block.q_b, qkv_b.subspan(0, dim));
            upload(block.k_b, qkv_b.subspan(dim, dim));
            upload(block.v_b, qkv_b.subspan(2 * dim, dim));
            upload(block.proj_w, read(prefix + "attn.proj.weight", shape({dim, dim})));
            upload(block.proj_b, read(prefix + "attn.proj.bias", shape({dim})));
            upload(block.ln2_w, read(prefix + "norm2.weight", shape({dim})));
            upload(block.ln2_b, read(prefix + "norm2.bias", shape({dim})));
            upload(block.fc1_w, read(prefix + "mlp.fc1.weight", shape({config.mlp_hidden, dim})));
            upload(block.fc1_b, read(prefix + "mlp.fc1.bias", shape({config.mlp_hidden})));
            upload(block.fc2_w, read(prefix + "mlp.fc2.weight", shape({dim, config.mlp_hidden})));
            upload(block.fc2_b, read(prefix + "mlp.fc2.bias", shape({dim})));
        }

        // BatchNorm2d over the mel bands in inference mode: one scale and
        // one shift per band, applied where the mel is computed.
        const std::span<const float> bn_weight = read("encoder.init_bn.weight", shape({config.n_mels}));
        const std::span<const float> bn_bias = read("encoder.init_bn.bias", shape({config.n_mels}));
        const std::span<const float> bn_mean =
            read("encoder.init_bn.running_mean", shape({config.n_mels}));
        const std::span<const float> bn_var =
            read("encoder.init_bn.running_var", shape({config.n_mels}));
        band_scale.resize(config.n_mels);
        band_shift.resize(config.n_mels);
        for (size_t m = 0; m < config.n_mels; m++) {
            if (!(bn_var[m] >= 0.0f)) {
                throw std::invalid_argument("weights file " + file.path() +
                                            ": encoder.init_bn.running_var is negative");
            }
            band_scale[m] = bn_weight[m] / std::sqrt(bn_var[m] + kBatchNormEps);
            band_shift[m] = bn_bias[m] - bn_mean[m] * band_scale[m];
        }
    }

    // norm(x) * weight + bias over the embedding dimension.
    static ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
                                   ggml_tensor* bias, float eps) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), weight), bias);
    }

    static ggml_tensor* linear(ggml_context* ctx, ggml_tensor* weight, ggml_tensor* bias,
                               ggml_tensor* x) {
        return ggml_add(ctx, ggml_mul_mat(ctx, weight, x), bias);
    }

    // The whole model, from flattened patches to the class logits, for the
    // token count of a full window. Every window runs this one graph: a
    // shorter window fills the first tokens and leaves the rest as padding,
    // which `key_bias` keeps every token from attending to and `pooling`
    // leaves out of the mean. A real token then sees exactly what it would
    // in a graph built for the shorter length, so the scores are those of
    // the reference at that length, and a device compiles and holds one
    // graph instead of one per length. Tensors are [embedding, tokens]:
    // ggml's first dimension is the one a matrix product and a
    // normalization run along.
    Graph build_graph() {
        ggml_init_params params{};
        params.mem_size = graph_meta.size();
        params.mem_buffer = graph_meta.data();
        params.no_alloc = true;
        Graph g;
        g.ctx = ggml_init(params);
        if (g.ctx == nullptr) {
            throw std::runtime_error("audio event model '" + id + "': graph context failed");
        }
        ggml_context* ctx = g.ctx;
        g.graph = ggml_new_graph_custom(ctx, max_nodes, false);

        const int64_t dim = static_cast<int64_t>(config.embed_dim);
        const int64_t heads = static_cast<int64_t>(config.num_heads);
        const int64_t head_dim = dim / heads;
        const int64_t n = static_cast<int64_t>(max_tokens);
        const float attention_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        g.patches = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(patch_elements), n);
        ggml_set_name(g.patches, "patches");
        ggml_set_input(g.patches);

        g.positions = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, n);
        ggml_set_name(g.positions, "positions");
        ggml_set_input(g.positions);

        // Added to the attention scores, [key, query]: 0 where the key is a
        // real token and -inf where it is padding, the same for every query.
        g.key_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, n);
        ggml_set_name(g.key_bias, "key_bias");
        ggml_set_input(g.key_bias);

        // 1 / (real tokens) for a real token and 0 for padding.
        g.pooling = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
        ggml_set_name(g.pooling, "pooling");
        ggml_set_input(g.pooling);

        ggml_tensor* x = ggml_add(ctx, linear(ctx, patch_w, patch_b, g.patches), g.positions);

        for (const Block& block : blocks) {
            ggml_tensor* normed = layer_norm(ctx, x, block.ln1_w, block.ln1_b, kEncoderNormEps);
            // [head_dim, tokens, heads] views of each projection, the form
            // ggml's attention node takes on every backend.
            const auto per_head = [&](ggml_tensor* weight, ggml_tensor* bias) {
                return ggml_permute(
                    ctx, ggml_reshape_3d(ctx, linear(ctx, weight, bias, normed), head_dim, heads, n),
                    0, 2, 1, 3);
            };
            // Keys and values go in as half floats, the form every ggml
            // backend's attention takes: the CUDA kernels are written for
            // it and the OpenVINO translation computes the node in f16
            // whatever it is given, refusing a mix.
            ggml_tensor* q = per_head(block.q_w, block.q_b);
            ggml_tensor* k = ggml_cast(ctx, per_head(block.k_w, block.k_b), GGML_TYPE_F16);
            ggml_tensor* v = ggml_cast(ctx, per_head(block.v_w, block.v_b), GGML_TYPE_F16);
            ggml_tensor* attended =
                ggml_flash_attn_ext(ctx, q, k, v, g.key_bias, attention_scale, 0.0f, 0.0f);
            attended = ggml_reshape_2d(ctx, attended, dim, n);
            x = ggml_add(ctx, x, linear(ctx, block.proj_w, block.proj_b, attended));

            normed = layer_norm(ctx, x, block.ln2_w, block.ln2_b, kEncoderNormEps);
            ggml_tensor* hidden = ggml_gelu_erf(ctx, linear(ctx, block.fc1_w, block.fc1_b, normed));
            x = ggml_add(ctx, x, linear(ctx, block.fc2_w, block.fc2_b, hidden));
        }
        x = layer_norm(ctx, x, norm_w, norm_b, kEncoderNormEps);

        // Mean over the real tokens (pooling "mean"), then LayerNorm and
        // Linear.
        ggml_tensor* pooled = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), g.pooling);
        pooled = ggml_reshape_1d(ctx, pooled, dim);
        pooled = layer_norm(ctx, pooled, head_ln_w, head_ln_b, kHeadNormEps);
        g.logits = linear(ctx, head_w, head_b, pooled);
        ggml_set_name(g.logits, "logits");
        ggml_set_output(g.logits);
        ggml_build_forward_expand(g.graph, g.logits);
        return g;
    }

    void create_scheduler() {
        max_nodes = 256 + 64 * config.depth;
        graph_meta.resize(ggml_tensor_overhead() * max_nodes +
                          ggml_graph_overhead_custom(max_nodes, false));
        std::vector<ggml_backend_t> backends{main_backend};
        if (cpu_backend != main_backend) {
            backends.push_back(cpu_backend);
        }
        sched = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()),
                                       max_nodes, false, true);
        if (sched == nullptr) {
            throw std::runtime_error("audio event model '" + id + "': ggml scheduler failed");
        }
        Graph full = build_graph();
        const bool reserved = ggml_backend_sched_reserve(sched, full.graph);
        ggml_free(full.ctx);
        if (!reserved) {
            throw std::runtime_error(device.requirement + ": audio event model '" + id +
                                     "' could not reserve its working memory on " + device.label);
        }
        compute_bytes = ggml_backend_sched_get_buffer_size(sched, main_backend);
        ggml_backend_sched_reset(sched);
    }

    void set_threads() {
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg == nullptr) {
                continue;
            }
            auto* set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            if (set_n_threads != nullptr) {
                set_n_threads(backend, threads);
            }
        }
    }

    // Log-mel of the window, normalized per band, cut into patches: one row
    // of patch_size * patch_size values per token, tokens time-major.
    std::vector<float> patches_of(std::span<const float> pcm, size_t* tokens) const {
        const size_t patch = config.patch_size;
        // Fewer samples than one patch column needs are padded with silence.
        const size_t min_samples = patch * config.hop;
        std::vector<float> padded;
        if (pcm.size() < min_samples) {
            padded.assign(pcm.begin(), pcm.end());
            padded.resize(min_samples, 0.0f);
            pcm = padded;
        }
        const LogMel mel = frontend->compute(pcm);
        // A full window yields target_length + 1 centered frames; the model
        // takes target_length.
        const size_t frames = std::min(mel.frames, config.target_length);
        const size_t time_patches = frames / patch;
        *tokens = time_patches * freq_patches;
        std::vector<float> out(*tokens * patch_elements);
        for (size_t t = 0; t < time_patches; t++) {
            for (size_t f = 0; f < freq_patches; f++) {
                float* row = out.data() + (t * freq_patches + f) * patch_elements;
                for (size_t kh = 0; kh < patch; kh++) {
                    const size_t band = f * patch + kh;
                    const float scale = band_scale[band];
                    const float shift = band_shift[band];
                    const float* source = mel.data.data() + band * mel.frames + t * patch;
                    for (size_t kw = 0; kw < patch; kw++) {
                        row[kh * patch + kw] = source[kw] * scale + shift;
                    }
                }
            }
        }
        return out;
    }

    // One inference. The caller holds `mutex`.
    std::vector<float> infer(std::span<const float> pcm, StagePlacement* seen) {
        size_t tokens = 0;
        std::vector<float> patches = patches_of(pcm, &tokens);
        patches.resize(max_tokens * patch_elements, 0.0f);
        std::vector<float> positions(max_tokens * config.embed_dim, 0.0f);
        std::copy_n(token_position.begin(), tokens * config.embed_dim, positions.begin());
        // One row of the key bias per query, all alike.
        const ggml_fp16_t open = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t closed = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        std::vector<ggml_fp16_t> key_bias(max_tokens * max_tokens, closed);
        for (size_t query = 0; query < max_tokens; query++) {
            std::fill_n(key_bias.begin() + static_cast<std::ptrdiff_t>(query * max_tokens), tokens, open);
        }
        std::vector<float> pooling(max_tokens, 0.0f);
        std::fill_n(pooling.begin(), tokens, 1.0f / static_cast<float>(tokens));
        Graph g = build_graph();
        std::vector<float> scores(config.labels.size());
        try {
            if (!ggml_backend_sched_alloc_graph(sched, g.graph)) {
                throw std::runtime_error("audio event model '" + id +
                                         "': could not allocate the graph on " + device.label);
            }
            ggml_backend_tensor_set(g.patches, patches.data(), 0, patches.size() * sizeof(float));
            ggml_backend_tensor_set(g.positions, positions.data(), 0,
                                    positions.size() * sizeof(float));
            ggml_backend_tensor_set(g.key_bias, key_bias.data(), 0,
                                    key_bias.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(g.pooling, pooling.data(), 0, pooling.size() * sizeof(float));
            set_threads();
            if (ggml_backend_sched_graph_compute(sched, g.graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("audio event model '" + id + "': inference failed on " +
                                         device.label);
            }
            // The scheduler's node placement is gone after the reset below.
            record_graph_placement(*seen, required_device, sched, g.graph);
            ggml_backend_tensor_get(g.logits, scores.data(), 0, scores.size() * sizeof(float));
        } catch (...) {
            ggml_backend_sched_reset(sched);
            ggml_free(g.ctx);
            throw;
        }
        ggml_backend_sched_reset(sched);
        ggml_free(g.ctx);
        // Classes are scored independently: a sigmoid each, no softmax.
        for (float& score : scores) {
            if (!std::isfinite(score)) {
                throw std::runtime_error("audio event model '" + id +
                                         "': inference produced a non-finite score");
            }
            score = sigmoid(score);
        }
        return scores;
    }
};

AudioEventModel::AudioEventModel(std::string id, const std::string& weights_path,
                                 const std::string& config_path, const AudioModelDevice& device,
                                 int threads)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    m.id = std::move(id);
    m.device = device;
    m.threads = std::max(1, threads);
    m.config = parse_ced_config(read_text_file(config_path), config_path);
    m.frontend.emplace(LogMelConfig{
        .sample_rate = media::kModelSampleRate,
        .n_fft = m.config.n_fft,
        .hop = m.config.hop,
        .n_mels = m.config.n_mels,
        .f_min = m.config.f_min,
        .f_max = m.config.f_max,
        .top_db = 120.0,
    });
    m.freq_patches = m.config.n_mels / m.config.patch_size;
    m.max_time_patches = m.config.target_length / m.config.patch_size;
    m.max_tokens = m.freq_patches * m.max_time_patches;
    m.patch_elements = m.config.patch_size * m.config.patch_size;

    const SafetensorsFile file(weights_path);
    m.open_backends();
    m.load_weights(file);
    m.create_scheduler();

    // One full window of silence: every node of the graph runs once, on the
    // device or not at all.
    const std::vector<float> silence(window_samples(), 0.0f);
    const auto start = std::chrono::steady_clock::now();
    m.infer(silence, &m.warmup);
    m.warmup_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                              start)
            .count());
    if (m.warmup.compute_nodes == 0 || m.warmup.on_device != m.warmup.compute_nodes) {
        std::string strays;
        for (const auto& [op_on_backend, count] : m.warmup.elsewhere) {
            strays += (strays.empty() ? "" : "; ") + std::to_string(count) + " x " + op_on_backend;
        }
        throw std::runtime_error(m.device.requirement + ": audio event model '" + m.id +
                                 "' does not run completely on " + m.device.label + ": " +
                                 (strays.empty() ? std::string("the graph has no compute nodes")
                                                 : strays) +
                                 " (compute nodes on the device: " +
                                 std::to_string(m.warmup.on_device) + "/" +
                                 std::to_string(m.warmup.compute_nodes) + ")");
    }
    m.armed = true;
}

AudioEventModel::~AudioEventModel() = default;

const std::string& AudioEventModel::id() const {
    return impl_->id;
}

const std::vector<std::string>& AudioEventModel::labels() const {
    return impl_->config.labels;
}

size_t AudioEventModel::sample_rate() const {
    return media::kModelSampleRate;
}

size_t AudioEventModel::window_samples() const {
    return impl_->config.target_length * impl_->config.hop;
}

std::vector<float> AudioEventModel::score(std::span<const float> pcm) {
    if (pcm.empty() || pcm.size() > window_samples()) {
        throw std::invalid_argument("audio event model '" + impl_->id + "': a window holds 1 to " +
                                    std::to_string(window_samples()) + " samples, got " +
                                    std::to_string(pcm.size()));
    }
    Impl& m = *impl_;
    const auto start = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(m.mutex);
    StagePlacement seen;
    std::vector<float> scores = m.infer(pcm, &seen);
    for (const auto& [op_on_backend, count] : seen.elsewhere) {
        m.off_device += count;
        metrics_add_audio_model_off_device_nodes(count);
        if (m.reported.insert(op_on_backend).second) {
            std::println(stderr,
                         "grpc-asr placement: audio event model {} ran {} outside {}; "
                         "grpc_asr_audio_model_off_device_nodes_total counts every such node",
                         m.id, op_on_backend, m.device.label);
        }
    }
    metrics_record_audio_event_window(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             start)
            .count()));
    return scores;
}

const std::string& AudioEventModel::device_label() const {
    return impl_->device.label;
}

uint64_t AudioEventModel::weights_bytes() const {
    return impl_->weights_bytes;
}

uint64_t AudioEventModel::compute_bytes() const {
    return impl_->compute_bytes;
}

const StagePlacement& AudioEventModel::warmup_placement() const {
    return impl_->warmup;
}

uint64_t AudioEventModel::off_device_nodes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->off_device;
}

uint64_t AudioEventModel::warmup_ms() const {
    return impl_->warmup_ms;
}

}  // namespace asr::engine
