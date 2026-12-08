#pragma once

// A spoken language classifier small enough to author in a test: the
// synthetic ECAPA encoder (synthetic_ecapa.h) with a classifier head and a
// label file in the publisher's formats, five made-up languages. The
// weights are a fixed pseudo-random sequence, so the probabilities mean
// nothing but are the same on every run. Parity with the published weights
// is language-id-model-test's job.

#include <cstdint>
#include <string>
#include <vector>

#include "engine/language_id_model.h"
#include "synthetic_ecapa.h"
#include "synthetic_torch.h"

// The head of the synthetic classifier: 6 hidden units, 5 languages.
inline asr::engine::EcapaClassifierConfig synthetic_classifier_config() {
    asr::engine::EcapaClassifierConfig classifier;
    classifier.hidden = 6;
    classifier.classes = 5;
    return classifier;
}

// The bytes of a classifier.ckpt for `config` and `classifier`.
inline std::string synthetic_classifier_checkpoint(
    const asr::engine::EcapaConfig& config, const asr::engine::EcapaClassifierConfig& classifier) {
    using synthetic_torch::Tensor;
    std::vector<Tensor> tensors;
    uint32_t state = 88172645U;
    // Values in [-scale, scale], or in [low, low + scale] when `positive`.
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
    const auto norm = [&](const std::string& name, size_t n) {
        fill(name + ".weight", {n}, 0.5f, 0.75f, true);
        fill(name + ".bias", {n}, 0.1f);
        fill(name + ".running_mean", {n}, 0.1f);
        fill(name + ".running_var", {n}, 0.5f, 0.75f, true);
    };
    norm("norm.norm", config.embedding);
    fill("DNN.block_0.linear.w.weight", {classifier.hidden, config.embedding}, 0.5f);
    fill("DNN.block_0.linear.w.bias", {classifier.hidden}, 0.1f);
    norm("DNN.block_0.norm.norm", classifier.hidden);
    fill("out.w.weight", {classifier.classes, classifier.hidden}, 0.5f);
    fill("out.w.bias", {classifier.classes}, 0.1f);
    return synthetic_torch::checkpoint(tensors);
}

// A label_encoder.txt for the five languages, written out of index order
// as the publisher's file is.
inline std::string synthetic_language_labels() {
    return "'cc: Gamma' => 2\n"
           "'aa: Alpha' => 0\n"
           "'ee: Epsilon' => 4\n"
           "'bb: Beta' => 1\n"
           "'dd: Delta' => 3\n"
           "================\n"
           "'starting_index' => 0\n";
}
