#pragma once

// An ECAPA-TDNN speaker encoder small enough to author in a test: the real
// architecture and the real file format (a PyTorch checkpoint with
// SpeechBrain's tensor names), with narrow layers, one block and a
// one-second window. The weights are a fixed pseudo-random sequence, so
// the embeddings mean nothing but are the same on every run. It exercises
// the loader, the graph and the windowing without any downloaded file;
// parity with the published weights is speaker-embedding-model-test's job.

#include <cstdint>
#include <string>
#include <vector>

#include "engine/speaker_embedding_model.h"
#include "synthetic_torch.h"

// The sizes of the synthetic model: 16 channels in 8 groups, one block.
inline asr::engine::EcapaConfig synthetic_ecapa_config() {
    asr::engine::EcapaConfig config;
    config.channels = 16;
    config.dilations = {2};
    config.se_channels = 4;
    config.mfa_channels = 24;
    config.attention_channels = 4;
    config.embedding = 8;
    config.window_samples = 16000;
    return config;
}

// The bytes of an embedding_model.ckpt for `config`.
inline std::string synthetic_ecapa_checkpoint(const asr::engine::EcapaConfig& config) {
    using synthetic_torch::Tensor;
    std::vector<Tensor> tensors;
    uint32_t state = 2463534242U;
    // Values in [-scale, scale], or in [low, low + scale] for a variance.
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
    const auto conv = [&](const std::string& name, size_t out, size_t in, size_t taps) {
        fill(name + ".weight", {out, in, taps}, 1.0f / static_cast<float>(in));
        fill(name + ".bias", {out}, 0.1f);
    };
    const auto norm = [&](const std::string& name, size_t n) {
        fill(name + ".weight", {n}, 0.5f, 0.75f, true);
        fill(name + ".bias", {n}, 0.1f);
        fill(name + ".running_mean", {n}, 0.1f);
        fill(name + ".running_var", {n}, 0.5f, 0.75f, true);
    };

    const size_t channels = config.channels;
    const size_t group = channels / config.res2net_scale;
    const size_t mfa = config.mfa_channels;
    conv("blocks.0.conv.conv", channels, config.n_mels, config.first_kernel);
    norm("blocks.0.norm.norm", channels);
    for (size_t b = 0; b < config.dilations.size(); b++) {
        const std::string prefix = "blocks." + std::to_string(b + 1) + ".";
        conv(prefix + "tdnn1.conv.conv", channels, channels, 1);
        norm(prefix + "tdnn1.norm.norm", channels);
        for (size_t g = 1; g < config.res2net_scale; g++) {
            const std::string piece =
                prefix + "res2net_block.blocks." + std::to_string(g - 1) + ".";
            conv(piece + "conv.conv", group, group, 3);
            norm(piece + "norm.norm", group);
        }
        conv(prefix + "tdnn2.conv.conv", channels, channels, 1);
        norm(prefix + "tdnn2.norm.norm", channels);
        conv(prefix + "se_block.conv1.conv", config.se_channels, channels, 1);
        conv(prefix + "se_block.conv2.conv", channels, config.se_channels, 1);
    }
    conv("mfa.conv.conv", mfa, channels * config.dilations.size(), 1);
    norm("mfa.norm.norm", mfa);
    conv("asp.tdnn.conv.conv", config.attention_channels, 3 * mfa, 1);
    norm("asp.tdnn.norm.norm", config.attention_channels);
    conv("asp.conv.conv", mfa, config.attention_channels, 1);
    norm("asp_bn.norm", 2 * mfa);
    conv("fc.conv", config.embedding, 2 * mfa, 1);
    return synthetic_torch::checkpoint(tensors);
}
