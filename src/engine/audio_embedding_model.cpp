#include "engine/audio_embedding_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "engine/audio_features.h"
#include "engine/torch_checkpoint.h"
#include "ggml.h"
#include "metrics.h"

namespace asr::engine {

namespace {

// nn.BatchNorm2d and nn.LayerNorm defaults, which the model uses throughout.
constexpr float kBatchNormEps = 1e-5f;
constexpr float kLayerNormEps = 1e-5f;
// What the reference adds to the score of a pair of tokens that share a
// window only because the window wraps around the edge of the image.
constexpr float kWrappedPairBias = -100.0f;
// Where the publisher's checkpoint keeps the audio tower.
constexpr char kEncoder[] = "audio_model.audio_encoder.";

// One coefficient set of torch's bicubic interpolation (A = -0.75).
struct CubicTap {
    size_t index[4];
    float weight[4];
};

// nn.functional.interpolate(mode="bicubic", align_corners=True) along one
// axis from `in` to `out` points: for each output point the four input
// points it reads (clamped at the ends) and their weights.
std::vector<CubicTap> bicubic_taps(size_t in, size_t out) {
    constexpr double a = -0.75;
    const auto near = [](double t) { return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0; };
    const auto far = [](double t) { return ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a; };
    std::vector<CubicTap> taps(out);
    const double scale =
        out > 1 ? static_cast<double>(in - 1) / static_cast<double>(out - 1) : 0.0;
    for (size_t i = 0; i < out; i++) {
        const double position = scale * static_cast<double>(i);
        const double base = std::floor(position);
        const double t = position - base;
        const double weights[4] = {far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)};
        for (int k = 0; k < 4; k++) {
            const double at = base - 1.0 + static_cast<double>(k);
            taps[i].index[k] = static_cast<size_t>(
                std::clamp(at, 0.0, static_cast<double>(in - 1)));
            taps[i].weight[k] = static_cast<float>(weights[k]);
        }
    }
    return taps;
}

}  // namespace

struct AudioEmbeddingModel::Impl {
    struct Block {
        ggml_tensor* ln1_w = nullptr;
        ggml_tensor* ln1_b = nullptr;
        ggml_tensor* q_w = nullptr;
        ggml_tensor* q_b = nullptr;
        ggml_tensor* k_w = nullptr;
        ggml_tensor* k_b = nullptr;
        ggml_tensor* v_w = nullptr;
        ggml_tensor* v_b = nullptr;
        // Added to the attention scores, [key, query, head, window]: the
        // learned bias of the pair's relative position, and for a shifted
        // block the bar on pairs that only a wrapped window brings together.
        ggml_tensor* pair_bias = nullptr;
        ggml_tensor* proj_w = nullptr;
        ggml_tensor* proj_b = nullptr;
        ggml_tensor* ln2_w = nullptr;
        ggml_tensor* ln2_b = nullptr;
        ggml_tensor* fc1_w = nullptr;
        ggml_tensor* fc1_b = nullptr;
        ggml_tensor* fc2_w = nullptr;
        ggml_tensor* fc2_b = nullptr;
        // Tokens are moved by this many rows and columns before the windows
        // are cut, and back after: half a window in every other block, so
        // that neighbours across a window edge meet.
        size_t shift = 0;
    };

    struct Stage {
        size_t dim = 0;
        size_t heads = 0;
        // Tokens per side of the square grid, and per side of a window.
        size_t side = 0;
        size_t window = 0;
        std::vector<Block> blocks;
        // The patch merging after the stage, absent after the last: four
        // neighbouring tokens become one of twice the channels.
        ggml_tensor* merge_norm_w = nullptr;
        ggml_tensor* merge_norm_b = nullptr;
        ggml_tensor* merge_w = nullptr;
    };

    struct Tensors {
        ggml_tensor* patches = nullptr;
        ggml_tensor* embedding = nullptr;
    };

    std::string id;
    HtsatConfig config;
    std::optional<LogMelFrontend> frontend;
    // Input BatchNorm folded to one multiply and one add per mel band.
    std::vector<float> band_scale;
    std::vector<float> band_shift;
    // Frames of a window's spectrogram, and of the image's time axis it is
    // stretched to.
    size_t frames = 0;
    size_t image_frames = 0;
    std::vector<CubicTap> stretch;
    size_t patch_elements = 0;
    size_t tokens = 0;

    std::optional<AudioGraphRuntime> runtime;

    ggml_tensor* patch_w = nullptr;
    ggml_tensor* patch_b = nullptr;
    ggml_tensor* patch_norm_w = nullptr;
    ggml_tensor* patch_norm_b = nullptr;
    std::vector<Stage> stages;
    ggml_tensor* norm_w = nullptr;
    ggml_tensor* norm_b = nullptr;
    // 1 / tokens for every token of the last stage: the mean as a product.
    ggml_tensor* pooling = nullptr;
    ggml_tensor* proj1_w = nullptr;
    ggml_tensor* proj1_b = nullptr;
    ggml_tensor* proj2_w = nullptr;
    ggml_tensor* proj2_b = nullptr;

    std::mutex mutex;
    StagePlacement warmup;
    uint64_t warmup_ms = 0;

    size_t final_dim() const { return stages.back().dim; }

    // The stages' sizes, from the configuration alone.
    void lay_out() {
        const size_t count = config.depths.size();
        size_t side = config.spec_size / config.patch_size;
        size_t dim = config.embed_dim;
        stages.resize(count);
        for (size_t s = 0; s < count; s++) {
            Stage& stage = stages[s];
            stage.dim = dim;
            stage.heads = config.heads[s];
            stage.side = side;
            // A grid no larger than a window is one window, never shifted.
            const bool whole = side <= config.window;
            stage.window = whole ? side : config.window;
            stage.blocks.resize(config.depths[s]);
            for (size_t b = 0; b < stage.blocks.size(); b++) {
                stage.blocks[b].shift = (whole || b % 2 == 0) ? 0 : config.window / 2;
            }
            side /= 2;
            dim *= 2;
        }
    }

    void load_weights(const TorchCheckpointFile& file) {
        size_t tensor_count = 4 + 2 + 1 + 4;
        for (const Stage& stage : stages) {
            tensor_count += 17 * stage.blocks.size() + 3;
        }
        AudioGraphRuntime& rt = *runtime;
        rt.begin_weights(tensor_count);

        // Every weight has a name of its own: ggml's OpenVINO backend keys
        // the constants of a graph by tensor name.
        patch_w = rt.weight_2d("patch_w", config.embed_dim, patch_elements);
        patch_b = rt.weight_1d("patch_b", config.embed_dim);
        patch_norm_w = rt.weight_1d("patch_norm_w", config.embed_dim);
        patch_norm_b = rt.weight_1d("patch_norm_b", config.embed_dim);
        for (size_t s = 0; s < stages.size(); s++) {
            Stage& stage = stages[s];
            const size_t dim = stage.dim;
            const size_t hidden = dim * config.mlp_ratio;
            const size_t area = stage.window * stage.window;
            const size_t windows = (stage.side / stage.window) * (stage.side / stage.window);
            for (size_t b = 0; b < stage.blocks.size(); b++) {
                Block& block = stage.blocks[b];
                const std::string prefix =
                    "stage." + std::to_string(s) + ".blk." + std::to_string(b) + ".";
                block.ln1_w = rt.weight_1d(prefix + "ln1_w", dim);
                block.ln1_b = rt.weight_1d(prefix + "ln1_b", dim);
                block.q_w = rt.weight_2d(prefix + "q_w", dim, dim);
                block.q_b = rt.weight_1d(prefix + "q_b", dim);
                block.k_w = rt.weight_2d(prefix + "k_w", dim, dim);
                block.k_b = rt.weight_1d(prefix + "k_b", dim);
                block.v_w = rt.weight_2d(prefix + "v_w", dim, dim);
                block.v_b = rt.weight_1d(prefix + "v_b", dim);
                block.pair_bias = rt.weight_4d(prefix + "pair_bias", area, area, stage.heads,
                                               windows);
                block.proj_w = rt.weight_2d(prefix + "proj_w", dim, dim);
                block.proj_b = rt.weight_1d(prefix + "proj_b", dim);
                block.ln2_w = rt.weight_1d(prefix + "ln2_w", dim);
                block.ln2_b = rt.weight_1d(prefix + "ln2_b", dim);
                block.fc1_w = rt.weight_2d(prefix + "fc1_w", hidden, dim);
                block.fc1_b = rt.weight_1d(prefix + "fc1_b", hidden);
                block.fc2_w = rt.weight_2d(prefix + "fc2_w", dim, hidden);
                block.fc2_b = rt.weight_1d(prefix + "fc2_b", dim);
            }
            if (s + 1 < stages.size()) {
                const std::string prefix = "stage." + std::to_string(s) + ".merge.";
                stage.merge_norm_w = rt.weight_1d(prefix + "norm_w", 4 * dim);
                stage.merge_norm_b = rt.weight_1d(prefix + "norm_b", 4 * dim);
                stage.merge_w = rt.weight_2d(prefix + "w", 2 * dim, 4 * dim);
            }
        }
        const size_t last = final_dim();
        const size_t last_tokens = stages.back().side * stages.back().side;
        norm_w = rt.weight_1d("norm_w", last);
        norm_b = rt.weight_1d("norm_b", last);
        pooling = rt.weight_2d("pooling", 1, last_tokens);
        proj1_w = rt.weight_2d("proj1_w", config.projection, last);
        proj1_b = rt.weight_1d("proj1_b", config.projection);
        proj2_w = rt.weight_2d("proj2_w", config.projection, config.projection);
        proj2_b = rt.weight_1d("proj2_b", config.projection);

        rt.allocate_weights();

        const auto shape = [](std::initializer_list<size_t> dims) {
            return std::vector<size_t>(dims);
        };
        const auto read = [&](const std::string& name, const std::vector<size_t>& dims) {
            return file.f32(name, dims);
        };
        const std::string encoder = kEncoder;

        // The patch embedding is a convolution whose stride equals its
        // kernel, so it is a matrix over flattened patches; the weight's
        // [dim, 1, patch, patch] numbers are that matrix as they stand.
        rt.upload(patch_w, read(encoder + "patch_embed.proj.weight",
                                shape({config.embed_dim, 1, config.patch_size, config.patch_size})));
        rt.upload(patch_b, read(encoder + "patch_embed.proj.bias", shape({config.embed_dim})));
        rt.upload(patch_norm_w,
                  read(encoder + "patch_embed.norm.weight", shape({config.embed_dim})));
        rt.upload(patch_norm_b, read(encoder + "patch_embed.norm.bias", shape({config.embed_dim})));

        for (size_t s = 0; s < stages.size(); s++) {
            Stage& stage = stages[s];
            const size_t dim = stage.dim;
            const size_t hidden = dim * config.mlp_ratio;
            for (size_t b = 0; b < stage.blocks.size(); b++) {
                Block& block = stage.blocks[b];
                const std::string prefix =
                    encoder + "layers." + std::to_string(s) + ".blocks." + std::to_string(b) + ".";
                rt.upload(block.ln1_w, read(prefix + "layernorm_before.weight", shape({dim})));
                rt.upload(block.ln1_b, read(prefix + "layernorm_before.bias", shape({dim})));
                const std::string self = prefix + "attention.self.";
                rt.upload(block.q_w, read(self + "query.weight", shape({dim, dim})));
                rt.upload(block.q_b, read(self + "query.bias", shape({dim})));
                rt.upload(block.k_w, read(self + "key.weight", shape({dim, dim})));
                rt.upload(block.k_b, read(self + "key.bias", shape({dim})));
                rt.upload(block.v_w, read(self + "value.weight", shape({dim, dim})));
                rt.upload(block.v_b, read(self + "value.bias", shape({dim})));
                rt.upload(block.pair_bias, pair_bias_of(file, self, stage, block));
                rt.upload(block.proj_w,
                          read(prefix + "attention.output.dense.weight", shape({dim, dim})));
                rt.upload(block.proj_b, read(prefix + "attention.output.dense.bias", shape({dim})));
                rt.upload(block.ln2_w, read(prefix + "layernorm_after.weight", shape({dim})));
                rt.upload(block.ln2_b, read(prefix + "layernorm_after.bias", shape({dim})));
                rt.upload(block.fc1_w,
                          read(prefix + "intermediate.dense.weight", shape({hidden, dim})));
                rt.upload(block.fc1_b, read(prefix + "intermediate.dense.bias", shape({hidden})));
                rt.upload(block.fc2_w, read(prefix + "output.dense.weight", shape({dim, hidden})));
                rt.upload(block.fc2_b, read(prefix + "output.dense.bias", shape({dim})));
            }
            if (s + 1 < stages.size()) {
                // The reference lays the four merged tokens' channels out as
                // (row 0, col 0), (row 1, col 0), (row 0, col 1), (row 1,
                // col 1); the graph's reshape gives (0, 0), (0, 1), (1, 0),
                // (1, 1). The two middle groups of the weights change
                // places, which is the same function.
                const std::string prefix =
                    encoder + "layers." + std::to_string(s) + ".downsample.";
                const size_t graph_group[4] = {0, 2, 1, 3};
                const auto regroup = [&](std::span<const float> values, size_t rows) {
                    std::vector<float> out(values.size());
                    for (size_t row = 0; row < rows; row++) {
                        for (size_t group = 0; group < 4; group++) {
                            std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(
                                                             row * 4 * dim + group * dim),
                                        dim,
                                        out.begin() + static_cast<std::ptrdiff_t>(
                                                          row * 4 * dim + graph_group[group] * dim));
                        }
                    }
                    return out;
                };
                rt.upload(stage.merge_norm_w,
                          regroup(read(prefix + "norm.weight", shape({4 * dim})), 1));
                rt.upload(stage.merge_norm_b,
                          regroup(read(prefix + "norm.bias", shape({4 * dim})), 1));
                rt.upload(stage.merge_w,
                          regroup(read(prefix + "reduction.weight", shape({2 * dim, 4 * dim})),
                                  2 * dim));
            }
        }

        rt.upload(norm_w, read(encoder + "norm.weight", shape({last})));
        rt.upload(norm_b, read(encoder + "norm.bias", shape({last})));
        rt.upload(pooling,
                  std::vector<float>(last_tokens, 1.0f / static_cast<float>(last_tokens)));
        rt.upload(proj1_w,
                  read("audio_projection.linear1.weight", shape({config.projection, last})));
        rt.upload(proj1_b, read("audio_projection.linear1.bias", shape({config.projection})));
        rt.upload(proj2_w, read("audio_projection.linear2.weight",
                                shape({config.projection, config.projection})));
        rt.upload(proj2_b, read("audio_projection.linear2.bias", shape({config.projection})));

        // BatchNorm2d over the mel bands in inference mode: one scale and
        // one shift per band, applied where the spectrogram is computed.
        const std::vector<float> bn_weight = read(encoder + "batch_norm.weight", shape({config.n_mels}));
        const std::vector<float> bn_bias = read(encoder + "batch_norm.bias", shape({config.n_mels}));
        const std::vector<float> bn_mean =
            read(encoder + "batch_norm.running_mean", shape({config.n_mels}));
        const std::vector<float> bn_var =
            read(encoder + "batch_norm.running_var", shape({config.n_mels}));
        band_scale.resize(config.n_mels);
        band_shift.resize(config.n_mels);
        for (size_t m = 0; m < config.n_mels; m++) {
            if (!(bn_var[m] >= 0.0f)) {
                throw std::invalid_argument("weights file " + file.path() + ": " + encoder +
                                            "batch_norm.running_var is negative");
            }
            band_scale[m] = bn_weight[m] / std::sqrt(bn_var[m] + kBatchNormEps);
            band_shift[m] = bn_bias[m] - bn_mean[m] * band_scale[m];
        }
    }

    // The block's attention bias, [key, query, head, window] with the key
    // fastest. A token of a window is numbered row * window + column.
    std::vector<float> pair_bias_of(const TorchCheckpointFile& file, const std::string& self,
                                    const Stage& stage, const Block& block) const {
        const size_t ws = stage.window;
        const size_t area = ws * ws;
        const size_t span = 2 * ws - 1;
        const std::vector<size_t> table_shape = {span * span, stage.heads};
        const std::vector<float> table =
            file.f32(self + "relative_position_bias_table", table_shape);
        // The table row of a (query, key) pair: their offset in rows and in
        // columns, each from -(ws - 1) to ws - 1.
        const auto row_of = [&](size_t query, size_t key) {
            const size_t rows = query / ws + ws - 1 - key / ws;
            const size_t cols = query % ws + ws - 1 - key % ws;
            return rows * span + cols;
        };
        // The file carries the same numbering as a tensor of its own; a
        // checkpoint that numbers the pairs another way is not this model.
        const std::string index_name = self + "relative_position_index";
        const TorchTensor& index = file.tensor(index_name);
        if (index.dtype != "I64" || index.shape != std::vector<size_t>{area, area}) {
            throw std::invalid_argument("weights file " + file.path() + ": '" + index_name +
                                        "' is not an I64 [" + std::to_string(area) + ", " +
                                        std::to_string(area) + "] tensor");
        }
        for (size_t query = 0; query < area; query++) {
            for (size_t key = 0; key < area; key++) {
                int64_t stored = 0;
                std::copy_n(index.data.data() + (query * area + key) * sizeof(int64_t),
                            sizeof(int64_t), reinterpret_cast<std::byte*>(&stored));
                if (stored != static_cast<int64_t>(row_of(query, key))) {
                    throw std::invalid_argument("weights file " + file.path() + ": '" +
                                                index_name +
                                                "' does not number relative positions the way "
                                                "this model reads its bias table");
                }
            }
        }

        // Which of the nine regions of the shifted grid a row or column is
        // in: tokens of different regions sit in one window only because
        // the shift wrapped them around, and must not attend to each other.
        const auto region = [&](size_t at) {
            return (at >= stage.side - ws ? 1 : 0) + (at >= stage.side - block.shift ? 1 : 0);
        };
        const size_t per_side = stage.side / ws;
        const size_t windows = per_side * per_side;
        std::vector<float> bias(area * area * stage.heads * windows);
        for (size_t window = 0; window < windows; window++) {
            const size_t top = (window / per_side) * ws;
            const size_t left = (window % per_side) * ws;
            for (size_t head = 0; head < stage.heads; head++) {
                float* out = bias.data() + (window * stage.heads + head) * area * area;
                for (size_t query = 0; query < area; query++) {
                    for (size_t key = 0; key < area; key++) {
                        float value = table[row_of(query, key) * stage.heads + head];
                        if (block.shift > 0) {
                            const size_t query_region =
                                region(top + query / ws) * 3 + region(left + query % ws);
                            const size_t key_region =
                                region(top + key / ws) * 3 + region(left + key % ws);
                            if (query_region != key_region) {
                                value += kWrappedPairBias;
                            }
                        }
                        out[query * area + key] = value;
                    }
                }
            }
        }
        return bias;
    }

    // norm(x) * weight + bias over the channels.
    static ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
                                   ggml_tensor* bias) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, kLayerNormEps), weight), bias);
    }

    static ggml_tensor* linear(ggml_context* ctx, ggml_tensor* weight, ggml_tensor* bias,
                               ggml_tensor* x) {
        return ggml_add(ctx, ggml_mul_mat(ctx, weight, x), bias);
    }

    // One Swin block over x, [channels, tokens] with a token of the square
    // grid numbered row * side + column.
    ggml_tensor* block_of(ggml_context* ctx, const Stage& stage, const Block& block,
                          ggml_tensor* x) const {
        const int64_t dim = static_cast<int64_t>(stage.dim);
        const int64_t heads = static_cast<int64_t>(stage.heads);
        const int64_t head_dim = dim / heads;
        const int64_t side = static_cast<int64_t>(stage.side);
        const int64_t ws = static_cast<int64_t>(stage.window);
        const int64_t per_side = side / ws;
        const int64_t windows = per_side * per_side;
        const int64_t area = ws * ws;
        const int shift = static_cast<int>(block.shift);

        ggml_tensor* normed = layer_norm(ctx, x, block.ln1_w, block.ln1_b);
        if (shift > 0) {
            // Up and to the left by half a window, wrapping around.
            normed = ggml_roll(ctx, ggml_reshape_3d(ctx, normed, dim, side, side), 0, -shift,
                               -shift, 0);
        }
        // Cut into windows: [channels x column in window, window column,
        // row in window, window row], the two middle axes swapped, is
        // [channels, token in window, window].
        ggml_tensor* cut = ggml_reshape_4d(ctx, normed, dim * ws, per_side, ws, per_side);
        cut = ggml_cont(ctx, ggml_permute(ctx, cut, 0, 2, 1, 3));
        cut = ggml_reshape_3d(ctx, cut, dim, area, windows);

        // [head_dim, token, head, window] of a projection.
        const auto per_head = [&](ggml_tensor* weight, ggml_tensor* bias) {
            ggml_tensor* projected =
                ggml_reshape_4d(ctx, linear(ctx, weight, bias, cut), head_dim, heads, area, windows);
            return ggml_cont(ctx, ggml_permute(ctx, projected, 0, 2, 1, 3));
        };
        ggml_tensor* q = per_head(block.q_w, block.q_b);
        ggml_tensor* k = per_head(block.k_w, block.k_b);
        // The values with the token axis first: [token, head_dim, head,
        // window], the form the product with the attention weights takes.
        ggml_tensor* v = ggml_reshape_4d(ctx, linear(ctx, block.v_w, block.v_b, cut), head_dim,
                                         heads, area, windows);
        v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));

        // [key, query, head, window]: scores, then the weights each query
        // gives its keys.
        ggml_tensor* scores = ggml_scale(ctx, ggml_mul_mat(ctx, k, q),
                                         1.0f / std::sqrt(static_cast<float>(head_dim)));
        ggml_tensor* weights = ggml_soft_max(ctx, ggml_add(ctx, scores, block.pair_bias));
        // [head_dim, query, head, window], back to [channels, token, window].
        ggml_tensor* attended = ggml_mul_mat(ctx, v, weights);
        attended = ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3));
        attended = ggml_reshape_3d(ctx, attended, dim, area, windows);
        attended = linear(ctx, block.proj_w, block.proj_b, attended);

        // The windows back into the grid, the cut in reverse.
        ggml_tensor* grid = ggml_reshape_4d(ctx, attended, dim * ws, ws, per_side, per_side);
        grid = ggml_cont(ctx, ggml_permute(ctx, grid, 0, 2, 1, 3));
        if (shift > 0) {
            grid = ggml_roll(ctx, ggml_reshape_3d(ctx, grid, dim, side, side), 0, shift, shift, 0);
        }
        x = ggml_add(ctx, x, ggml_reshape_2d(ctx, grid, dim, side * side));

        ggml_tensor* hidden = ggml_gelu_erf(
            ctx, linear(ctx, block.fc1_w, block.fc1_b, layer_norm(ctx, x, block.ln2_w, block.ln2_b)));
        return ggml_add(ctx, x, linear(ctx, block.fc2_w, block.fc2_b, hidden));
    }

    // The whole audio tower, from flattened patches to the projected
    // embedding. One graph: every window is the same length.
    Tensors build_graph(AudioGraphRuntime::Graph& graph) {
        ggml_context* ctx = graph.ctx;
        Tensors g;
        g.patches = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(patch_elements),
                                       static_cast<int64_t>(tokens));
        ggml_set_name(g.patches, "patches");
        ggml_set_input(g.patches);

        ggml_tensor* x = layer_norm(ctx, linear(ctx, patch_w, patch_b, g.patches), patch_norm_w,
                                    patch_norm_b);
        for (size_t s = 0; s < stages.size(); s++) {
            const Stage& stage = stages[s];
            for (const Block& block : stage.blocks) {
                x = block_of(ctx, stage, block, x);
            }
            if (stage.merge_w != nullptr) {
                // Every second row and column apart: [channels x column
                // parity, column / 2, row parity, row / 2], the two middle
                // axes swapped, is [4 x channels, token of the half grid].
                const int64_t dim = static_cast<int64_t>(stage.dim);
                const int64_t half = static_cast<int64_t>(stage.side / 2);
                ggml_tensor* merged = ggml_reshape_4d(ctx, x, 2 * dim, half, 2, half);
                merged = ggml_cont(ctx, ggml_permute(ctx, merged, 0, 2, 1, 3));
                merged = ggml_reshape_2d(ctx, merged, 4 * dim, half * half);
                merged = layer_norm(ctx, merged, stage.merge_norm_w, stage.merge_norm_b);
                x = ggml_mul_mat(ctx, stage.merge_w, merged);
            }
        }
        x = layer_norm(ctx, x, norm_w, norm_b);

        // The mean over the tokens, then Linear, ReLU, Linear.
        const int64_t last = static_cast<int64_t>(final_dim());
        ggml_tensor* pooled = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), pooling);
        pooled = ggml_reshape_1d(ctx, pooled, last);
        ggml_tensor* hidden = ggml_relu(ctx, linear(ctx, proj1_w, proj1_b, pooled));
        g.embedding = linear(ctx, proj2_w, proj2_b, hidden);
        ggml_set_name(g.embedding, "embedding");
        ggml_set_output(g.embedding);
        ggml_build_forward_expand(graph.graph, g.embedding);
        return g;
    }

    // The window as the model's own preprocessing fills it: the clip as
    // often as it fits whole, then silence.
    std::vector<float> fill_window(std::span<const float> pcm) const {
        std::vector<float> window(config.window_samples, 0.0f);
        const size_t repeats = config.window_samples / pcm.size();
        for (size_t r = 0; r < repeats; r++) {
            std::copy(pcm.begin(), pcm.end(),
                      window.begin() + static_cast<std::ptrdiff_t>(r * pcm.size()));
        }
        return window;
    }

    // The window's spectrogram as the patches of the image the model reads:
    // each band normalized, the time axis stretched to image_frames and cut
    // into pieces that are stacked along frequency (piece p of band m is
    // row p * n_mels + m), and the image cut into patch_size by patch_size
    // patches, one row of values per token, tokens numbered row * side +
    // column.
    std::vector<float> patches_of(std::span<const float> window) const {
        const LogMel mel = frontend->compute(window);
        const size_t side = config.spec_size;
        std::vector<float> image(side * side);
        for (size_t band = 0; band < config.n_mels; band++) {
            const float* source = mel.data.data() + band * mel.frames;
            const float scale = band_scale[band];
            const float shift = band_shift[band];
            for (size_t t = 0; t < image_frames; t++) {
                float value = 0.0f;
                if (stretch.empty()) {
                    value = source[t];
                } else {
                    const CubicTap& tap = stretch[t];
                    for (int k = 0; k < 4; k++) {
                        value += tap.weight[k] * source[tap.index[k]];
                    }
                }
                const size_t piece = t / side;
                image[(piece * config.n_mels + band) * side + t % side] = value * scale + shift;
            }
        }
        const size_t patch = config.patch_size;
        const size_t grid = side / patch;
        std::vector<float> out(tokens * patch_elements);
        for (size_t row = 0; row < grid; row++) {
            for (size_t column = 0; column < grid; column++) {
                float* values = out.data() + (row * grid + column) * patch_elements;
                for (size_t kh = 0; kh < patch; kh++) {
                    const float* source = image.data() + (row * patch + kh) * side + column * patch;
                    std::copy_n(source, patch, values + kh * patch);
                }
            }
        }
        return out;
    }

    // One inference. The caller holds `mutex`.
    std::vector<float> infer(std::span<const float> pcm, StagePlacement* seen) {
        const std::vector<float> patches = patches_of(fill_window(pcm));
        std::vector<float> embedding(config.projection);
        AudioGraphRuntime::Graph graph = runtime->begin_graph();
        try {
            const Tensors g = build_graph(graph);
            runtime->compute(
                graph,
                [&] {
                    ggml_backend_tensor_set(g.patches, patches.data(), 0,
                                            patches.size() * sizeof(float));
                },
                [&] {
                    ggml_backend_tensor_get(g.embedding, embedding.data(), 0,
                                            embedding.size() * sizeof(float));
                },
                seen);
        } catch (...) {
            runtime->end_graph(graph);
            throw;
        }
        runtime->end_graph(graph);

        double squares = 0.0;
        for (const float value : embedding) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("audio embedding model '" + id +
                                         "': inference produced a non-finite value");
            }
            squares += static_cast<double>(value) * static_cast<double>(value);
        }
        const double length = std::sqrt(squares);
        if (!(length > 0.0)) {
            throw std::runtime_error("audio embedding model '" + id +
                                     "': inference produced a zero vector");
        }
        for (float& value : embedding) {
            value = static_cast<float>(static_cast<double>(value) / length);
        }
        return embedding;
    }
};

AudioEmbeddingModel::AudioEmbeddingModel(std::string id, const std::string& weights_path,
                                         const AudioModelDevice& device, int threads,
                                         HtsatConfig config)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    m.id = std::move(id);
    m.config = std::move(config);
    const HtsatConfig& c = m.config;
    const std::string what = "audio embedding model '" + m.id + "'";
    const auto require = [&](bool ok, const std::string& rule) {
        if (!ok) {
            throw std::invalid_argument(what + ": " + rule);
        }
    };
    require(c.n_mels > 0 && c.patch_size > 0 && c.window > 1 && c.embed_dim > 0 &&
                c.mlp_ratio > 0 && c.projection > 0 && c.hop > 0 && c.window_samples > 0,
            "every size of the configuration must be set");
    require(c.spec_size % c.n_mels == 0, "spec_size must be a multiple of n_mels");
    require(!c.depths.empty() && c.depths.size() == c.heads.size(),
            "depths and heads must name the same stages");
    const size_t grid = c.spec_size / c.patch_size;
    require(c.spec_size % c.patch_size == 0 && grid % c.window == 0 && c.window % 2 == 0,
            "the token grid must be whole windows of an even size");
    for (size_t s = 0; s < c.depths.size(); s++) {
        const size_t side = grid >> s;
        const size_t dim = c.embed_dim << s;
        require(c.depths[s] > 0 && c.heads[s] > 0 && dim % c.heads[s] == 0,
                "every stage needs blocks and a head count that divides its channels");
        require(side >= 2 && (side << s) == grid &&
                    (side <= c.window || side % c.window == 0),
                "every stage's grid must halve evenly into whole windows");
    }
    m.frames = 1 + c.window_samples / c.hop;
    m.image_frames = c.spec_size * (c.spec_size / c.n_mels);
    require(m.frames >= 4 && m.frames <= m.image_frames,
            "a window's spectrogram must fit the image's time axis");
    if (m.frames < m.image_frames) {
        m.stretch = bicubic_taps(m.frames, m.image_frames);
    }
    m.patch_elements = c.patch_size * c.patch_size;
    m.tokens = grid * grid;
    m.lay_out();

    m.frontend.emplace(LogMelConfig{
        .sample_rate = c.sample_rate,
        .n_fft = c.n_fft,
        .hop = c.hop,
        .n_mels = c.n_mels,
        .f_min = c.f_min,
        .f_max = c.f_max,
        .top_db = std::nullopt,
        .filters = MelFilters::kSlaney,
    });

    const TorchCheckpointFile file(weights_path);
    m.runtime.emplace(what, device, threads);
    m.load_weights(file);
    size_t blocks = 0;
    for (const Impl::Stage& stage : m.stages) {
        blocks += stage.blocks.size();
    }
    m.runtime->create_scheduler(256 + 96 * blocks,
                                [&](AudioGraphRuntime::Graph& graph) { m.build_graph(graph); });

    // One full window of silence: every node of the graph runs once, on the
    // device or not at all.
    const std::vector<float> silence(c.window_samples, 0.0f);
    const auto start = std::chrono::steady_clock::now();
    m.infer(silence, &m.warmup);
    m.warmup_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                              start)
            .count());
    m.runtime->require_whole_placement(m.warmup);
}

AudioEmbeddingModel::~AudioEmbeddingModel() = default;

const std::string& AudioEmbeddingModel::id() const {
    return impl_->id;
}

size_t AudioEmbeddingModel::sample_rate() const {
    return impl_->config.sample_rate;
}

size_t AudioEmbeddingModel::window_samples() const {
    return impl_->config.window_samples;
}

size_t AudioEmbeddingModel::dimensions() const {
    return impl_->config.projection;
}

std::vector<float> AudioEmbeddingModel::embed(std::span<const float> pcm) {
    if (pcm.empty() || pcm.size() > window_samples()) {
        throw std::invalid_argument("audio embedding model '" + impl_->id +
                                    "': a window holds 1 to " + std::to_string(window_samples()) +
                                    " samples, got " + std::to_string(pcm.size()));
    }
    Impl& m = *impl_;
    const auto start = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(m.mutex);
    StagePlacement seen;
    std::vector<float> embedding = m.infer(pcm, &seen);
    m.runtime->account(seen);
    metrics_record_audio_embedding_window(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             start)
            .count()));
    return embedding;
}

const std::string& AudioEmbeddingModel::device_label() const {
    return impl_->runtime->device().label;
}

uint64_t AudioEmbeddingModel::weights_bytes() const {
    return impl_->runtime->weights_bytes();
}

uint64_t AudioEmbeddingModel::compute_bytes() const {
    return impl_->runtime->compute_bytes();
}

const StagePlacement& AudioEmbeddingModel::warmup_placement() const {
    return impl_->warmup;
}

uint64_t AudioEmbeddingModel::off_device_nodes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->runtime->off_device_nodes();
}

uint64_t AudioEmbeddingModel::warmup_ms() const {
    return impl_->warmup_ms;
}

}  // namespace asr::engine
