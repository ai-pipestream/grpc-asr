#include "engine/ecapa_network.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "engine/audio_features.h"
#include "engine/torch_checkpoint.h"
#include "ggml.h"
#include "media/audio_decoder.h"

namespace asr::engine {

namespace {

// torch.nn.BatchNorm1d's default.
constexpr float kBatchNormEps = 1e-5f;
// AttentiveStatisticsPooling's floor under a variance.
constexpr float kVarianceFloor = 1e-12f;

}  // namespace

struct EcapaNetwork::Impl {
    // y = x * scale + shift per channel: a BatchNorm in inference mode.
    struct Norm {
        ggml_tensor* scale = nullptr;
        ggml_tensor* shift = nullptr;
    };
    // A convolution over time as one matrix per tap. Tap j reads the input
    // (j - taps / 2) * dilation frames away.
    struct Conv {
        std::vector<ggml_tensor*> taps;
        ggml_tensor* bias = nullptr;
        size_t dilation = 1;
    };
    struct Block {
        // tdnn1 (a 1x1 convolution, ReLU, BatchNorm), one piece per Res2Net
        // group: rows of its matrix, so that a group is computed where the
        // reference slices it out of the whole.
        std::vector<ggml_tensor*> in_w;
        std::vector<ggml_tensor*> in_b;
        std::vector<Norm> in_norm;
        // The Res2Net convolutions of groups 1 to scale - 1.
        std::vector<Conv> convs;
        std::vector<Norm> conv_norm;
        // tdnn2 over the groups put side by side: columns of its matrix, one
        // piece per group, summed.
        std::vector<ggml_tensor*> out_w;
        ggml_tensor* out_b = nullptr;
        Norm out_norm;
        // Squeeze and excitation.
        ggml_tensor* se1_w = nullptr;
        ggml_tensor* se1_b = nullptr;
        ggml_tensor* se2_w = nullptr;
        ggml_tensor* se2_b = nullptr;
    };

    // "speaker embedding model 'ecapa-voxceleb'", for messages.
    std::string what;
    EcapaConfig config;
    std::optional<EcapaClassifierConfig> classifier;
    std::optional<FbankFrontend> frontend;
    std::optional<AudioGraphRuntime> runtime;
    // Frames of one window.
    size_t frames = 0;

    Conv first;
    Norm first_norm;
    std::vector<Block> blocks;
    // The aggregation over the blocks' outputs put side by side: columns of
    // its matrix, one piece per block.
    std::vector<ggml_tensor*> mfa_w;
    ggml_tensor* mfa_b = nullptr;
    Norm mfa_norm;
    // Attention over [frames; mean; deviation]: columns of its matrix.
    ggml_tensor* att_x_w = nullptr;
    ggml_tensor* att_mean_w = nullptr;
    ggml_tensor* att_std_w = nullptr;
    ggml_tensor* att_b = nullptr;
    Norm att_norm;
    ggml_tensor* att_out_w = nullptr;
    ggml_tensor* att_out_b = nullptr;
    // The last layer with the BatchNorm before it folded in: columns for
    // the pooled mean and for the pooled deviation.
    ggml_tensor* fc_mean_w = nullptr;
    ggml_tensor* fc_std_w = nullptr;
    ggml_tensor* fc_b = nullptr;
    // The classifier on the embedding, when the model has one: two linear
    // layers, the BatchNorm before each folded into it.
    ggml_tensor* head_hidden_w = nullptr;
    ggml_tensor* head_hidden_b = nullptr;
    ggml_tensor* head_out_w = nullptr;
    ggml_tensor* head_out_b = nullptr;
    // For each distance a tap reads at, a [frames, frames] matrix of zeros
    // and ones that moves a window by it: output frame t takes input frame
    // t + distance, reflected at the ends of the window the way the
    // reference pads its convolutions. A matrix product, not a gather by
    // index: ggml's OpenVINO backend takes no integer constants, and reads a
    // gather over a computed tensor as a language model picking its output
    // tokens.
    std::vector<std::pair<int, ggml_tensor*>> shifts;

    std::mutex mutex;
    StagePlacement warmup;
    uint64_t warmup_ms = 0;

    ggml_tensor* shift_matrix(int distance) const {
        for (const auto& [known, tensor] : shifts) {
            if (known == distance) {
                return tensor;
            }
        }
        throw std::logic_error(what + ": no shift for a tap " + std::to_string(distance) +
                               " frames away");
    }

    void load_weights(const TorchCheckpointFile& file, const TorchCheckpointFile* head_file) {
        AudioGraphRuntime& rt = *runtime;
        const size_t channels = config.channels;
        const size_t scale = config.res2net_scale;
        const size_t group = channels / scale;
        const size_t mfa = config.mfa_channels;
        const size_t block_count = config.dilations.size();

        // Distances a tap reads at, 0 (the frame itself) left out.
        std::vector<int> distances;
        const auto need = [&](size_t taps, size_t dilation) {
            for (size_t j = 0; j < taps; j++) {
                const int distance =
                    (static_cast<int>(j) - static_cast<int>(taps / 2)) * static_cast<int>(dilation);
                if (distance != 0 &&
                    std::find(distances.begin(), distances.end(), distance) == distances.end()) {
                    distances.push_back(distance);
                }
            }
        };
        need(config.first_kernel, 1);
        for (const size_t dilation : config.dilations) {
            need(3, dilation);
        }

        const size_t per_block = scale * 4 + (scale - 1) * 6 + scale + 3 + 4;
        rt.begin_weights(config.first_kernel + 3 + block_count * per_block + block_count + 3 + 8 +
                         3 + distances.size() + (classifier.has_value() ? 4 : 0));

        const auto norm = [&](const std::string& name, size_t n) {
            return Norm{rt.weight_1d(name + ".scale", n), rt.weight_1d(name + ".shift", n)};
        };
        const auto conv = [&](const std::string& name, size_t out, size_t in, size_t taps,
                              size_t dilation) {
            Conv c;
            c.dilation = dilation;
            for (size_t j = 0; j < taps; j++) {
                c.taps.push_back(rt.weight_2d(name + ".tap" + std::to_string(j), out, in));
            }
            c.bias = rt.weight_1d(name + ".bias", out);
            return c;
        };

        first = conv("first", channels, config.n_mels, config.first_kernel, 1);
        first_norm = norm("first.norm", channels);
        blocks.resize(block_count);
        for (size_t b = 0; b < block_count; b++) {
            Block& block = blocks[b];
            const std::string prefix = "block" + std::to_string(b) + ".";
            for (size_t g = 0; g < scale; g++) {
                const std::string piece = prefix + "in" + std::to_string(g);
                block.in_w.push_back(rt.weight_2d(piece + ".w", group, channels));
                block.in_b.push_back(rt.weight_1d(piece + ".b", group));
                block.in_norm.push_back(norm(piece + ".norm", group));
                block.out_w.push_back(
                    rt.weight_2d(prefix + "out" + std::to_string(g) + ".w", channels, group));
            }
            for (size_t g = 1; g < scale; g++) {
                const std::string piece = prefix + "conv" + std::to_string(g);
                block.convs.push_back(conv(piece, group, group, 3, config.dilations[b]));
                block.conv_norm.push_back(norm(piece + ".norm", group));
            }
            block.out_b = rt.weight_1d(prefix + "out.b", channels);
            block.out_norm = norm(prefix + "out.norm", channels);
            block.se1_w = rt.weight_2d(prefix + "se1.w", config.se_channels, channels);
            block.se1_b = rt.weight_1d(prefix + "se1.b", config.se_channels);
            block.se2_w = rt.weight_2d(prefix + "se2.w", channels, config.se_channels);
            block.se2_b = rt.weight_1d(prefix + "se2.b", channels);
            mfa_w.push_back(rt.weight_2d("mfa" + std::to_string(b) + ".w", mfa, channels));
        }
        mfa_b = rt.weight_1d("mfa.b", mfa);
        mfa_norm = norm("mfa.norm", mfa);
        att_x_w = rt.weight_2d("att.x.w", config.attention_channels, mfa);
        att_mean_w = rt.weight_2d("att.mean.w", config.attention_channels, mfa);
        att_std_w = rt.weight_2d("att.std.w", config.attention_channels, mfa);
        att_b = rt.weight_1d("att.b", config.attention_channels);
        att_norm = norm("att.norm", config.attention_channels);
        att_out_w = rt.weight_2d("att.out.w", mfa, config.attention_channels);
        att_out_b = rt.weight_1d("att.out.b", mfa);
        fc_mean_w = rt.weight_2d("fc.mean.w", config.embedding, mfa);
        fc_std_w = rt.weight_2d("fc.std.w", config.embedding, mfa);
        fc_b = rt.weight_1d("fc.b", config.embedding);
        if (classifier.has_value()) {
            head_hidden_w = rt.weight_2d("head.hidden.w", classifier->hidden, config.embedding);
            head_hidden_b = rt.weight_1d("head.hidden.b", classifier->hidden);
            head_out_w = rt.weight_2d("head.out.w", classifier->classes, classifier->hidden);
            head_out_b = rt.weight_1d("head.out.b", classifier->classes);
        }
        for (const int distance : distances) {
            shifts.emplace_back(
                distance, rt.weight_2d("shift" + std::to_string(distance), frames, frames));
        }

        rt.allocate_weights();

        const TorchCheckpointFile* source = &file;
        const auto read = [&](const std::string& name, std::initializer_list<size_t> dims) {
            const std::vector<size_t> shape(dims);
            return source->f32(name, shape);
        };
        // weight / sqrt(running_var + eps) and bias - running_mean * that.
        const auto read_norm = [&](const std::string& name, size_t n, std::vector<float>* scale_out,
                                   std::vector<float>* shift_out) {
            const std::vector<float> weight = read(name + ".weight", {n});
            const std::vector<float> bias = read(name + ".bias", {n});
            const std::vector<float> mean = read(name + ".running_mean", {n});
            const std::vector<float> variance = read(name + ".running_var", {n});
            scale_out->resize(n);
            shift_out->resize(n);
            for (size_t i = 0; i < n; i++) {
                if (!(variance[i] >= 0.0f)) {
                    throw std::invalid_argument("weights file " + source->path() + ": " + name +
                                                ".running_var is negative");
                }
                (*scale_out)[i] = weight[i] / std::sqrt(variance[i] + kBatchNormEps);
                (*shift_out)[i] = bias[i] - mean[i] * (*scale_out)[i];
            }
        };
        const auto upload_norm = [&](const Norm& to, const std::string& name, size_t n) {
            std::vector<float> scale_values;
            std::vector<float> shift_values;
            read_norm(name, n, &scale_values, &shift_values);
            rt.upload(to.scale, scale_values);
            rt.upload(to.shift, shift_values);
        };
        // A Conv1d weight is [out, in, taps]; tap j of it is the matrix
        // [out, in] a frame j taps along is multiplied by.
        const auto upload_conv = [&](const Conv& to, const std::string& name, size_t out,
                                     size_t in) {
            const size_t taps = to.taps.size();
            const std::vector<float> weight = read(name + ".weight", {out, in, taps});
            std::vector<float> tap(out * in);
            for (size_t j = 0; j < taps; j++) {
                for (size_t i = 0; i < out * in; i++) {
                    tap[i] = weight[i * taps + j];
                }
                rt.upload(to.taps[j], tap);
            }
            rt.upload(to.bias, read(name + ".bias", {out}));
        };
        // Columns [from, from + count) of a row-major [rows, cols] matrix.
        const auto columns = [](const std::vector<float>& matrix, size_t rows, size_t cols,
                                size_t from, size_t count) {
            std::vector<float> out(rows * count);
            for (size_t r = 0; r < rows; r++) {
                std::copy_n(matrix.begin() + static_cast<std::ptrdiff_t>(r * cols + from), count,
                            out.begin() + static_cast<std::ptrdiff_t>(r * count));
            }
            return out;
        };
        const auto slice = [](const std::vector<float>& values, size_t from, size_t count) {
            return std::span<const float>(values).subspan(from, count);
        };

        upload_conv(first, "blocks.0.conv.conv", channels, config.n_mels);
        upload_norm(first_norm, "blocks.0.norm.norm", channels);

        for (size_t b = 0; b < block_count; b++) {
            const Block& block = blocks[b];
            const std::string prefix = "blocks." + std::to_string(b + 1) + ".";
            const std::vector<float> in_w = read(prefix + "tdnn1.conv.conv.weight", {channels, channels, 1});
            const std::vector<float> in_b = read(prefix + "tdnn1.conv.conv.bias", {channels});
            std::vector<float> in_scale;
            std::vector<float> in_shift;
            read_norm(prefix + "tdnn1.norm.norm", channels, &in_scale, &in_shift);
            const std::vector<float> out_w = read(prefix + "tdnn2.conv.conv.weight", {channels, channels, 1});
            for (size_t g = 0; g < scale; g++) {
                rt.upload(block.in_w[g], slice(in_w, g * group * channels, group * channels));
                rt.upload(block.in_b[g], slice(in_b, g * group, group));
                rt.upload(block.in_norm[g].scale, slice(in_scale, g * group, group));
                rt.upload(block.in_norm[g].shift, slice(in_shift, g * group, group));
                rt.upload(block.out_w[g], columns(out_w, channels, channels, g * group, group));
            }
            for (size_t g = 1; g < scale; g++) {
                const std::string name =
                    prefix + "res2net_block.blocks." + std::to_string(g - 1) + ".";
                upload_conv(block.convs[g - 1], name + "conv.conv", group, group);
                upload_norm(block.conv_norm[g - 1], name + "norm.norm", group);
            }
            rt.upload(block.out_b, read(prefix + "tdnn2.conv.conv.bias", {channels}));
            upload_norm(block.out_norm, prefix + "tdnn2.norm.norm", channels);
            rt.upload(block.se1_w, read(prefix + "se_block.conv1.conv.weight", {config.se_channels, channels, 1}));
            rt.upload(block.se1_b, read(prefix + "se_block.conv1.conv.bias", {config.se_channels}));
            rt.upload(block.se2_w, read(prefix + "se_block.conv2.conv.weight", {channels, config.se_channels, 1}));
            rt.upload(block.se2_b, read(prefix + "se_block.conv2.conv.bias", {channels}));
        }

        const size_t stacked = channels * block_count;
        const std::vector<float> mfa_weight = read("mfa.conv.conv.weight", {mfa, stacked, 1});
        for (size_t b = 0; b < block_count; b++) {
            rt.upload(mfa_w[b], columns(mfa_weight, mfa, stacked, b * channels, channels));
        }
        rt.upload(mfa_b, read("mfa.conv.conv.bias", {mfa}));
        upload_norm(mfa_norm, "mfa.norm.norm", mfa);

        const size_t attention = config.attention_channels;
        const std::vector<float> att_weight = read("asp.tdnn.conv.conv.weight", {attention, 3 * mfa, 1});
        rt.upload(att_x_w, columns(att_weight, attention, 3 * mfa, 0, mfa));
        rt.upload(att_mean_w, columns(att_weight, attention, 3 * mfa, mfa, mfa));
        rt.upload(att_std_w, columns(att_weight, attention, 3 * mfa, 2 * mfa, mfa));
        rt.upload(att_b, read("asp.tdnn.conv.conv.bias", {attention}));
        upload_norm(att_norm, "asp.tdnn.norm.norm", attention);
        rt.upload(att_out_w, read("asp.conv.conv.weight", {mfa, attention, 1}));
        rt.upload(att_out_b, read("asp.conv.conv.bias", {mfa}));

        // A linear layer after a BatchNorm, W (v * scale + shift) + b, as
        // one linear layer: the scale goes into the columns of W and the
        // shift into the bias.
        const auto fold_norm = [&](const std::string& norm_name, std::vector<float>* weight,
                                   std::vector<float>* bias, size_t out, size_t in) {
            std::vector<float> scale_values;
            std::vector<float> shift_values;
            read_norm(norm_name, in, &scale_values, &shift_values);
            for (size_t o = 0; o < out; o++) {
                double moved = 0.0;
                for (size_t c = 0; c < in; c++) {
                    float& value = (*weight)[o * in + c];
                    moved += static_cast<double>(value) * static_cast<double>(shift_values[c]);
                    value *= scale_values[c];
                }
                (*bias)[o] += static_cast<float>(moved);
            }
        };
        std::vector<float> fc_weight = read("fc.conv.weight", {config.embedding, 2 * mfa, 1});
        std::vector<float> fc_bias = read("fc.conv.bias", {config.embedding});
        fold_norm("asp_bn.norm", &fc_weight, &fc_bias, config.embedding, 2 * mfa);
        rt.upload(fc_mean_w, columns(fc_weight, config.embedding, 2 * mfa, 0, mfa));
        rt.upload(fc_std_w, columns(fc_weight, config.embedding, 2 * mfa, mfa, mfa));
        rt.upload(fc_b, fc_bias);

        if (classifier.has_value()) {
            // SpeechBrain's Xvector.Classifier with one block: activation,
            // BatchNorm, linear, activation, BatchNorm, linear.
            source = head_file;
            const size_t hidden = classifier->hidden;
            const size_t classes = classifier->classes;
            std::vector<float> hidden_w =
                read("DNN.block_0.linear.w.weight", {hidden, config.embedding});
            std::vector<float> hidden_b = read("DNN.block_0.linear.w.bias", {hidden});
            fold_norm("norm.norm", &hidden_w, &hidden_b, hidden, config.embedding);
            std::vector<float> out_w = read("out.w.weight", {classes, hidden});
            std::vector<float> out_b = read("out.w.bias", {classes});
            fold_norm("DNN.block_0.norm.norm", &out_w, &out_b, classes, hidden);
            rt.upload(head_hidden_w, hidden_w);
            rt.upload(head_hidden_b, hidden_b);
            rt.upload(head_out_w, out_w);
            rt.upload(head_out_b, out_b);
            source = &file;
        }

        // torch's "reflect" padding: the frames beyond an end mirror the
        // ones before it, the end frame itself not repeated. Row t of a
        // shift matrix has its one in the column of the frame output frame t
        // takes.
        const int last = static_cast<int>(frames) - 1;
        std::vector<float> matrix(frames * frames);
        for (const auto& [distance, tensor] : shifts) {
            std::fill(matrix.begin(), matrix.end(), 0.0f);
            for (int t = 0; t <= last; t++) {
                int source = t + distance;
                if (source < 0) {
                    source = -source;
                }
                if (source > last) {
                    source = 2 * last - source;
                }
                matrix[static_cast<size_t>(t) * frames + static_cast<size_t>(source)] = 1.0f;
            }
            rt.upload(tensor, matrix);
        }
    }

    static ggml_tensor* linear(ggml_context* ctx, ggml_tensor* weight, ggml_tensor* bias,
                               ggml_tensor* x) {
        return ggml_add(ctx, ggml_mul_mat(ctx, weight, x), bias);
    }

    // BatchNorm(ReLU(x)), the order of the reference's TDNN block.
    static ggml_tensor* activate(ggml_context* ctx, ggml_tensor* x, const Norm& norm) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_relu(ctx, x), norm.scale), norm.shift);
    }

    // A convolution over time of x [channels, frames]: each tap is a matrix
    // product over the input moved by the tap's distance, with the ends of
    // the window reflected.
    ggml_tensor* convolve(ggml_context* ctx, const Conv& conv, ggml_tensor* x) const {
        // [frames, channels], the side a product with a shift matrix takes.
        ggml_tensor* by_frame = nullptr;
        ggml_tensor* sum = nullptr;
        for (size_t j = 0; j < conv.taps.size(); j++) {
            const int distance = (static_cast<int>(j) - static_cast<int>(conv.taps.size() / 2)) *
                                 static_cast<int>(conv.dilation);
            ggml_tensor* moved = x;
            if (distance != 0) {
                if (by_frame == nullptr) {
                    by_frame = ggml_cont(ctx, ggml_transpose(ctx, x));
                }
                moved = ggml_mul_mat(ctx, by_frame, shift_matrix(distance));
            }
            ggml_tensor* term = ggml_mul_mat(ctx, conv.taps[j], moved);
            sum = sum == nullptr ? term : ggml_add(ctx, sum, term);
        }
        return ggml_add(ctx, sum, conv.bias);
    }

    // Mean over the frames of x [frames, channels] as [channels, 1].
    ggml_tensor* mean_over_frames(ggml_context* ctx, ggml_tensor* by_frame) const {
        const int64_t channels = by_frame->ne[1];
        return ggml_reshape_2d(
            ctx, ggml_scale(ctx, ggml_sum_rows(ctx, by_frame), 1.0f / static_cast<float>(frames)),
            channels, 1);
    }

    // x where it is positive and x * slope where it is not, from
    // operations every backend here has.
    static ggml_tensor* leaky_relu(ggml_context* ctx, ggml_tensor* x, float slope) {
        return ggml_add(ctx, ggml_scale(ctx, ggml_relu(ctx, x), 1.0f - slope),
                        ggml_scale(ctx, x, slope));
    }

    struct Tensors {
        ggml_tensor* features = nullptr;
        // The embedding, or the classifier's logits when the model has one.
        ggml_tensor* output = nullptr;
    };

    size_t outputs() const {
        return classifier.has_value() ? classifier->classes : config.embedding;
    }

    // The whole network for one window. Tensors are [channels, frames]:
    // ggml's first dimension is the one a matrix product runs along.
    Tensors build_graph(AudioGraphRuntime::Graph& graph) const {
        ggml_context* ctx = graph.ctx;
        const int64_t n = static_cast<int64_t>(frames);
        const int64_t mfa = static_cast<int64_t>(config.mfa_channels);
        const size_t scale = config.res2net_scale;
        Tensors g;

        g.features = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(config.n_mels), n);
        ggml_set_name(g.features, "features");
        ggml_set_input(g.features);

        ggml_tensor* x = activate(ctx, convolve(ctx, first, g.features), first_norm);

        ggml_tensor* aggregated = nullptr;
        for (size_t b = 0; b < blocks.size(); b++) {
            const Block& block = blocks[b];
            // Group 0 passes through; each later group is convolved after
            // the group before it is added to it.
            ggml_tensor* mixed = nullptr;
            ggml_tensor* previous = nullptr;
            for (size_t i = 0; i < scale; i++) {
                ggml_tensor* piece =
                    activate(ctx, linear(ctx, block.in_w[i], block.in_b[i], x), block.in_norm[i]);
                if (i >= 1) {
                    if (i >= 2) {
                        piece = ggml_add(ctx, piece, previous);
                    }
                    piece = activate(ctx, convolve(ctx, block.convs[i - 1], piece),
                                     block.conv_norm[i - 1]);
                    previous = piece;
                }
                ggml_tensor* term = ggml_mul_mat(ctx, block.out_w[i], piece);
                mixed = mixed == nullptr ? term : ggml_add(ctx, mixed, term);
            }
            ggml_tensor* y = activate(ctx, ggml_add(ctx, mixed, block.out_b), block.out_norm);

            // Squeeze and excitation: each channel scaled by a gate computed
            // from every channel's mean over the window.
            ggml_tensor* squeezed =
                mean_over_frames(ctx, ggml_cont(ctx, ggml_transpose(ctx, y)));
            ggml_tensor* gate = ggml_relu(ctx, linear(ctx, block.se1_w, block.se1_b, squeezed));
            gate = ggml_sigmoid(ctx, linear(ctx, block.se2_w, block.se2_b, gate));
            x = ggml_add(ctx, ggml_mul(ctx, y, gate), x);

            ggml_tensor* term = ggml_mul_mat(ctx, mfa_w[b], x);
            aggregated = aggregated == nullptr ? term : ggml_add(ctx, aggregated, term);
        }
        ggml_tensor* h = activate(ctx, ggml_add(ctx, aggregated, mfa_b), mfa_norm);

        // Attentive statistics pooling. First the plain mean and deviation
        // of each channel over the window, which the attention sees beside
        // each frame.
        ggml_tensor* by_frame = ggml_cont(ctx, ggml_transpose(ctx, h));  // [frames, mfa]
        const float per_frame = 1.0f / static_cast<float>(frames);
        ggml_tensor* mean = ggml_scale(ctx, ggml_sum_rows(ctx, by_frame), per_frame);  // [1, mfa]
        ggml_tensor* variance = ggml_scale(
            ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, ggml_sub(ctx, by_frame, mean))), per_frame);
        ggml_tensor* deviation = ggml_sqrt(
            ctx, ggml_clamp(ctx, variance, kVarianceFloor, std::numeric_limits<float>::max()));
        ggml_tensor* context =
            ggml_add(ctx,
                     ggml_add(ctx, ggml_mul_mat(ctx, att_mean_w, ggml_reshape_2d(ctx, mean, mfa, 1)),
                              ggml_mul_mat(ctx, att_std_w,
                                           ggml_reshape_2d(ctx, deviation, mfa, 1))),
                     att_b);
        ggml_tensor* attention =
            activate(ctx, ggml_add(ctx, ggml_mul_mat(ctx, att_x_w, h), context), att_norm);
        attention = linear(ctx, att_out_w, att_out_b, ggml_tanh(ctx, attention));  // [mfa, frames]
        // A weight per frame and channel, summing to one over the frames.
        ggml_tensor* weights = ggml_soft_max(ctx, ggml_cont(ctx, ggml_transpose(ctx, attention)));

        ggml_tensor* pooled_mean = ggml_sum_rows(ctx, ggml_mul(ctx, weights, by_frame));
        ggml_tensor* pooled_variance = ggml_sum_rows(
            ctx, ggml_mul(ctx, weights, ggml_sqr(ctx, ggml_sub(ctx, by_frame, pooled_mean))));
        ggml_tensor* pooled_deviation = ggml_sqrt(
            ctx,
            ggml_clamp(ctx, pooled_variance, kVarianceFloor, std::numeric_limits<float>::max()));

        g.output = ggml_add(
            ctx,
            ggml_add(ctx, ggml_mul_mat(ctx, fc_mean_w, ggml_reshape_2d(ctx, pooled_mean, mfa, 1)),
                     ggml_mul_mat(ctx, fc_std_w, ggml_reshape_2d(ctx, pooled_deviation, mfa, 1))),
            fc_b);
        if (classifier.has_value()) {
            ggml_tensor* hidden = linear(ctx, head_hidden_w, head_hidden_b,
                                         leaky_relu(ctx, g.output, classifier->negative_slope));
            g.output = linear(ctx, head_out_w, head_out_b,
                              leaky_relu(ctx, hidden, classifier->negative_slope));
        }
        ggml_set_name(g.output, "output");
        ggml_set_output(g.output);
        ggml_build_forward_expand(graph.graph, g.output);
        return g;
    }

    // Filterbank features of the window, each band's mean over the window
    // taken out (SpeechBrain's sentence normalization), as [band][frame]
    // laid out frame-major for the graph's [n_mels, frames] input.
    std::vector<float> features_of(std::span<const float> pcm) const {
        std::vector<float> window(config.window_samples);
        for (size_t i = 0; i < window.size(); i++) {
            window[i] = pcm[i % pcm.size()];
        }
        const LogMel mel = frontend->compute(window);
        std::vector<float> out(config.n_mels * frames);
        for (size_t m = 0; m < config.n_mels; m++) {
            double sum = 0.0;
            for (size_t t = 0; t < frames; t++) {
                sum += mel.at(m, t);
            }
            const float mean = static_cast<float>(sum / static_cast<double>(frames));
            for (size_t t = 0; t < frames; t++) {
                out[t * config.n_mels + m] = mel.at(m, t) - mean;
            }
        }
        return out;
    }

    // One inference. The caller holds `mutex`.
    std::vector<float> infer(std::span<const float> pcm, StagePlacement* seen) {
        const std::vector<float> features = features_of(pcm);
        std::vector<float> output(outputs());
        AudioGraphRuntime::Graph graph = runtime->begin_graph();
        try {
            const Tensors g = build_graph(graph);
            runtime->compute(
                graph,
                [&] {
                    ggml_backend_tensor_set(g.features, features.data(), 0,
                                            features.size() * sizeof(float));
                },
                [&] {
                    ggml_backend_tensor_get(g.output, output.data(), 0,
                                            output.size() * sizeof(float));
                },
                seen);
        } catch (...) {
            runtime->end_graph(graph);
            throw;
        }
        runtime->end_graph(graph);
        for (const float value : output) {
            if (!std::isfinite(value)) {
                throw std::runtime_error(what + ": inference produced a non-finite value");
            }
        }
        return output;
    }
};

EcapaNetwork::EcapaNetwork(std::string what, const std::string& weights_path,
                           const std::string& classifier_path, const AudioModelDevice& device,
                           int threads, EcapaConfig config,
                           std::optional<EcapaClassifierConfig> classifier)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    m.what = std::move(what);
    m.config = std::move(config);
    m.classifier = classifier;
    const EcapaConfig& c = m.config;
    if (c.n_mels == 0 || c.channels == 0 || c.res2net_scale < 2 ||
        c.channels % c.res2net_scale != 0 || c.first_kernel % 2 == 0 || c.dilations.empty() ||
        c.se_channels == 0 || c.mfa_channels == 0 || c.attention_channels == 0 ||
        c.embedding == 0 ||
        (classifier.has_value() && (classifier->hidden == 0 || classifier->classes == 0))) {
        throw std::invalid_argument(m.what + ": the network's sizes are not ones this code runs");
    }
    const FbankConfig fbank{.sample_rate = media::kModelSampleRate, .n_mels = c.n_mels};
    m.frontend.emplace(fbank);
    m.frames = 1 + c.window_samples / fbank.hop;
    // A reflected end reads at most the largest tap distance into the
    // window.
    const size_t reach =
        std::max(c.first_kernel / 2, *std::max_element(c.dilations.begin(), c.dilations.end()));
    if (m.frames <= reach) {
        throw std::invalid_argument(m.what + ": a window of " + std::to_string(c.window_samples) +
                                    " samples is shorter than the network's reach");
    }

    const TorchCheckpointFile file(weights_path);
    std::optional<TorchCheckpointFile> head_file;
    if (classifier.has_value()) {
        head_file.emplace(classifier_path);
    }
    m.runtime.emplace(m.what, device, threads);
    m.load_weights(file, head_file.has_value() ? &*head_file : nullptr);
    m.runtime->create_scheduler(512 + 256 * c.dilations.size(),
                                [&](AudioGraphRuntime::Graph& graph) { m.build_graph(graph); });

    // One window of silence: every node of the graph runs once, on the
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

EcapaNetwork::~EcapaNetwork() = default;

size_t EcapaNetwork::sample_rate() const {
    return media::kModelSampleRate;
}

size_t EcapaNetwork::window_samples() const {
    return impl_->config.window_samples;
}

size_t EcapaNetwork::outputs() const {
    return impl_->outputs();
}

std::vector<float> EcapaNetwork::run(std::span<const float> pcm) {
    Impl& m = *impl_;
    if (pcm.empty() || pcm.size() > m.config.window_samples) {
        throw std::invalid_argument(m.what + ": a window holds 1 to " +
                                    std::to_string(m.config.window_samples) + " samples, got " +
                                    std::to_string(pcm.size()));
    }
    std::lock_guard<std::mutex> lock(m.mutex);
    StagePlacement seen;
    std::vector<float> output = m.infer(pcm, &seen);
    m.runtime->account(seen);
    return output;
}

const std::string& EcapaNetwork::device_label() const {
    return impl_->runtime->device().label;
}

uint64_t EcapaNetwork::weights_bytes() const {
    return impl_->runtime->weights_bytes();
}

uint64_t EcapaNetwork::compute_bytes() const {
    return impl_->runtime->compute_bytes();
}

const StagePlacement& EcapaNetwork::warmup_placement() const {
    return impl_->warmup;
}

uint64_t EcapaNetwork::off_device_nodes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->runtime->off_device_nodes();
}

uint64_t EcapaNetwork::warmup_ms() const {
    return impl_->warmup_ms;
}

}  // namespace asr::engine
