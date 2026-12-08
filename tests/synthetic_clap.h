#pragma once

// A CLAP audio tower small enough to author in a test: the real
// architecture and the real file format (a PyTorch checkpoint with the
// tensor names of laion/clap-htsat-unfused), with a 64 by 64 image, two
// stages and a two-second window. The first stage is four windows, so its
// second block is shifted and masked; the second is one window. The weights
// are a fixed pseudo-random sequence, so the embeddings mean nothing but
// are the same on every run. It exercises the loader, the graph and the
// windowing without any downloaded file; parity with the published weights
// is audio-embedding-model-test's job.

#include <cstdint>
#include <string>
#include <vector>

#include "engine/audio_embedding_model.h"
#include "synthetic_torch.h"

// The sizes of the synthetic model: 201 frames of 16 mel bands stretched to
// 256 and folded into a 64 by 64 image, 16 by 16 tokens of 8 channels, then
// 8 by 8 tokens of 16, and 8 values out.
inline asr::engine::HtsatConfig synthetic_clap_config() {
    asr::engine::HtsatConfig config;
    config.window_samples = 96000;
    config.hop = 960;
    config.n_mels = 16;
    config.spec_size = 64;
    config.patch_size = 4;
    config.window = 8;
    config.embed_dim = 8;
    config.depths = {2, 2};
    config.heads = {2, 4};
    config.mlp_ratio = 2;
    config.projection = 8;
    return config;
}

// What the synthetic checkpoint gets wrong, for the loader's refusals.
enum class SyntheticClapFault {
    kNone,
    // relative_position_index numbers the pairs of a window column first.
    kTransposedPositionIndex,
    // relative_position_index is a float tensor.
    kFloatPositionIndex,
    // A mel band's running variance is negative.
    kNegativeVariance,
    // The text tower is there and the audio projection is not.
    kNoProjection,
};

// The bytes of a pytorch_model.bin for `config`.
inline std::string synthetic_clap_checkpoint(const asr::engine::HtsatConfig& config,
                                             SyntheticClapFault fault = SyntheticClapFault::kNone) {
    using synthetic_torch::Tensor;
    std::vector<Tensor> tensors;
    uint32_t state = 2463534242U;
    // Values in [-scale, scale], or in [low, low + scale] when positive.
    const auto fill = [&](const std::string& name, std::vector<size_t> shape, float scale,
                          float low = 0.0f, bool positive = false) {
        size_t count = 1;
        for (const size_t dim : shape) {
            count *= dim;
        }
        std::vector<float> values(count);
        for (float& value : values) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            const float unit = static_cast<float>(state >> 8) / 16777216.0f;  // [0, 1)
            value = positive ? low + unit * scale : (unit * 2.0f - 1.0f) * scale;
        }
        tensors.push_back({name, std::move(shape), std::move(values)});
    };
    const auto linear = [&](const std::string& name, size_t out, size_t in) {
        fill(name + ".weight", {out, in}, 1.0f / static_cast<float>(in));
        fill(name + ".bias", {out}, 0.1f);
    };
    const auto layer_norm = [&](const std::string& name, size_t n) {
        fill(name + ".weight", {n}, 0.5f, 0.75f, true);
        fill(name + ".bias", {n}, 0.1f);
    };

    // A text tower's tensor, which the reader must pass over.
    fill("text_model.embeddings.word_embeddings.weight", {4, 8}, 1.0f);

    const std::string encoder = "audio_model.audio_encoder.";
    fill(encoder + "batch_norm.weight", {config.n_mels}, 0.5f, 0.75f, true);
    fill(encoder + "batch_norm.bias", {config.n_mels}, 0.1f);
    // Log-mel values are tens of decibels below zero.
    fill(encoder + "batch_norm.running_mean", {config.n_mels}, 10.0f, -40.0f, true);
    fill(encoder + "batch_norm.running_var", {config.n_mels}, 100.0f, 300.0f, true);
    if (fault == SyntheticClapFault::kNegativeVariance) {
        tensors.back().values[3] = -1.0f;
    }
    fill(encoder + "patch_embed.proj.weight",
         {config.embed_dim, 1, config.patch_size, config.patch_size},
         1.0f / static_cast<float>(config.patch_size));
    fill(encoder + "patch_embed.proj.bias", {config.embed_dim}, 0.1f);
    layer_norm(encoder + "patch_embed.norm", config.embed_dim);

    size_t side = config.spec_size / config.patch_size;
    size_t dim = config.embed_dim;
    for (size_t s = 0; s < config.depths.size(); s++) {
        const size_t window = side <= config.window ? side : config.window;
        const size_t area = window * window;
        const size_t span = 2 * window - 1;
        for (size_t b = 0; b < config.depths[s]; b++) {
            const std::string prefix =
                encoder + "layers." + std::to_string(s) + ".blocks." + std::to_string(b) + ".";
            layer_norm(prefix + "layernorm_before", dim);
            const std::string self = prefix + "attention.self.";
            linear(self + "query", dim, dim);
            linear(self + "key", dim, dim);
            linear(self + "value", dim, dim);
            fill(self + "relative_position_bias_table", {span * span, config.heads[s]}, 0.5f);
            // The index of a (query, key) pair of window tokens, a token
            // numbered row * window + column: the pair's row offset and
            // column offset, each moved to start at zero.
            std::vector<int64_t> index(area * area);
            for (size_t query = 0; query < area; query++) {
                for (size_t key = 0; key < area; key++) {
                    const size_t rows = query / window + window - 1 - key / window;
                    const size_t columns = query % window + window - 1 - key % window;
                    index[query * area + key] =
                        fault == SyntheticClapFault::kTransposedPositionIndex
                            ? static_cast<int64_t>(columns * span + rows)
                            : static_cast<int64_t>(rows * span + columns);
                }
            }
            if (fault == SyntheticClapFault::kFloatPositionIndex) {
                tensors.push_back({self + "relative_position_index", {area, area},
                                   std::vector<float>(index.begin(), index.end())});
            } else {
                tensors.push_back(
                    {self + "relative_position_index", {area, area}, {}, std::move(index)});
            }
            linear(prefix + "attention.output.dense", dim, dim);
            layer_norm(prefix + "layernorm_after", dim);
            linear(prefix + "intermediate.dense", dim * config.mlp_ratio, dim);
            linear(prefix + "output.dense", dim, dim * config.mlp_ratio);
        }
        if (s + 1 < config.depths.size()) {
            const std::string prefix = encoder + "layers." + std::to_string(s) + ".downsample.";
            layer_norm(prefix + "norm", 4 * dim);
            fill(prefix + "reduction.weight", {2 * dim, 4 * dim},
                 1.0f / static_cast<float>(4 * dim));
            side /= 2;
            dim *= 2;
        }
    }
    layer_norm(encoder + "norm", dim);
    if (fault == SyntheticClapFault::kNoProjection) {
        linear("text_projection.linear1", config.projection, dim);
        linear("text_projection.linear2", config.projection, config.projection);
    } else {
        linear("audio_projection.linear1", config.projection, dim);
        linear("audio_projection.linear2", config.projection, config.projection);
    }
    return synthetic_torch::checkpoint(tensors);
}
