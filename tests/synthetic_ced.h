#pragma once

// A CED model small enough to author in a test: the real architecture and
// the real file formats (safetensors weights, config.json), with a narrow
// width, one block and a handful of classes. The weights are a fixed
// pseudo-random sequence, so the scores mean nothing but are the same on
// every run. It exercises the loader, the graph and the windowing without
// any downloaded file; parity with the published weights is
// audio-event-model-test's job.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

struct SyntheticCed {
    size_t embed_dim = 16;
    size_t num_heads = 2;
    size_t depth = 1;
    std::vector<std::string> labels = {"Speech", "Music", "Dog", "Silence"};
};

// Writes model.safetensors and config.json into `dir` (created).
inline void write_synthetic_ced(const std::filesystem::path& dir, const SyntheticCed& model = {}) {
    std::filesystem::create_directories(dir);
    const size_t dim = model.embed_dim;
    const size_t classes = model.labels.size();
    const size_t hidden = dim * 4;

    std::vector<std::pair<std::string, std::vector<size_t>>> tensors = {
        {"encoder.init_bn.weight", {64}},
        {"encoder.init_bn.bias", {64}},
        {"encoder.init_bn.running_mean", {64}},
        {"encoder.init_bn.running_var", {64}},
        {"encoder.patch_embed.proj.weight", {dim, 1, 16, 16}},
        {"encoder.patch_embed.proj.bias", {dim}},
        {"encoder.time_pos_embed", {1, dim, 1, 63}},
        {"encoder.freq_pos_embed", {1, dim, 4, 1}},
        {"encoder.norm.weight", {dim}},
        {"encoder.norm.bias", {dim}},
        {"outputlayer.0.weight", {dim}},
        {"outputlayer.0.bias", {dim}},
        {"outputlayer.1.weight", {classes, dim}},
        {"outputlayer.1.bias", {classes}},
    };
    for (size_t i = 0; i < model.depth; i++) {
        const std::string prefix = "encoder.blocks." + std::to_string(i) + ".";
        tensors.push_back({prefix + "norm1.weight", {dim}});
        tensors.push_back({prefix + "norm1.bias", {dim}});
        tensors.push_back({prefix + "attn.qkv.weight", {3 * dim, dim}});
        tensors.push_back({prefix + "attn.qkv.bias", {3 * dim}});
        tensors.push_back({prefix + "attn.proj.weight", {dim, dim}});
        tensors.push_back({prefix + "attn.proj.bias", {dim}});
        tensors.push_back({prefix + "norm2.weight", {dim}});
        tensors.push_back({prefix + "norm2.bias", {dim}});
        tensors.push_back({prefix + "mlp.fc1.weight", {hidden, dim}});
        tensors.push_back({prefix + "mlp.fc1.bias", {hidden}});
        tensors.push_back({prefix + "mlp.fc2.weight", {dim, hidden}});
        tensors.push_back({prefix + "mlp.fc2.bias", {dim}});
    }

    std::string header = "{";
    std::vector<float> data;
    uint32_t state = 0x9E3779B9U;
    for (const auto& [name, shape] : tensors) {
        size_t count = 1;
        std::string shape_text;
        for (const size_t extent : shape) {
            count *= extent;
            shape_text += (shape_text.empty() ? "" : ",") + std::to_string(extent);
        }
        const size_t begin = data.size() * sizeof(float);
        const bool variance = name.ends_with("running_var");
        const bool scale = name.ends_with("norm.weight") || name.ends_with("norm1.weight") ||
                           name.ends_with("norm2.weight") || name == "outputlayer.0.weight" ||
                           name == "encoder.init_bn.weight";
        for (size_t i = 0; i < count; i++) {
            state = state * 1664525U + 1013904223U;
            // Uniform in [-0.5, 0.5).
            const float noise = static_cast<float>(state >> 8) / 16777216.0f - 0.5f;
            float value = noise * 0.2f;
            if (variance) {
                value = 400.0f + noise * 100.0f;
            } else if (scale) {
                value = 1.0f + noise * 0.1f;
            } else if (name == "encoder.init_bn.running_mean") {
                value = -40.0f + noise * 10.0f;
            }
            data.push_back(value);
        }
        header += (header.size() > 1 ? "," : "") + std::string("\"") + name +
                  "\":{\"dtype\":\"F32\",\"shape\":[" + shape_text + "],\"data_offsets\":[" +
                  std::to_string(begin) + "," + std::to_string(data.size() * sizeof(float)) + "]}";
    }
    header += "}";
    // The format pads the header with spaces so the data starts aligned.
    while (header.size() % 8 != 0) {
        header.push_back(' ');
    }
    {
        std::ofstream out(dir / "model.safetensors", std::ios::binary);
        const uint64_t length = header.size();
        out.write(reinterpret_cast<const char*>(&length), sizeof(length));
        out << header;
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size() * sizeof(float)));
    }

    std::string labels;
    for (size_t i = 0; i < classes; i++) {
        labels += (i == 0 ? "" : ",") + std::string("\"") + std::to_string(i) + "\":\"" +
                  model.labels[i] + "\"";
    }
    std::ofstream config(dir / "config.json", std::ios::binary);
    config << R"({"model_type":"ced","embed_dim":)" << dim << R"(,"depth":)" << model.depth
           << R"(,"num_heads":)" << model.num_heads
           << R"(,"mlp_ratio":4.0,"n_mels":64,"patch_size":16,"patch_stride":16,)"
           << R"("target_length":1012,"n_fft":512,"win_size":512,"hop_size":160,"f_min":0,)"
           << R"("f_max":8000,"center":true,"pooling":"mean","qkv_bias":true,"outputdim":)"
           << classes << R"(,"id2label":{)" << labels << "}}";
}
