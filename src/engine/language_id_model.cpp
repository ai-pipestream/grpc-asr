#include "engine/language_id_model.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>

#include "metrics.h"

namespace asr::engine {

EcapaConfig voxlingua107_ecapa_config() {
    EcapaConfig config;
    config.n_mels = 60;
    config.embedding = 256;
    return config;
}

std::vector<LanguageLabel> read_language_labels(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::invalid_argument("cannot open the language labels " + path);
    }
    const auto malformed = [&](size_t number, const std::string& why) {
        return std::invalid_argument("language labels " + path + " line " +
                                     std::to_string(number) + ": " + why);
    };
    // Far more than any model here tells apart; a file with more lines is
    // not a label file.
    constexpr size_t kMaxLabels = 4096;
    std::vector<std::optional<LanguageLabel>> by_index;
    std::string line;
    size_t number = 0;
    while (std::getline(file, line)) {
        number++;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        // The labels end at a line of equals signs; what follows are the
        // encoder's own settings.
        if (line.find_first_not_of('=') == std::string::npos) {
            break;
        }
        // 'code: name' => index
        const size_t arrow = line.rfind("' => ");
        if (line.front() != '\'' || arrow == std::string::npos || arrow < 1) {
            throw malformed(number, "expected 'code: name' => index");
        }
        const std::string label = line.substr(1, arrow - 1);
        const std::string digits = line.substr(arrow + 5);
        size_t index = 0;
        const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), index);
        if (digits.empty() || parsed.ec != std::errc() ||
            parsed.ptr != digits.data() + digits.size()) {
            throw malformed(number, "the index is not a number");
        }
        const size_t colon = label.find(": ");
        if (colon == std::string::npos || colon == 0 || colon + 2 >= label.size()) {
            throw malformed(number, "the label is not 'code: name'");
        }
        if (index >= kMaxLabels) {
            throw malformed(number, "index " + std::to_string(index) + " is out of range");
        }
        if (by_index.size() <= index) {
            by_index.resize(index + 1);
        }
        if (by_index[index].has_value()) {
            throw malformed(number, "index " + std::to_string(index) + " is given twice");
        }
        by_index[index] = LanguageLabel{label.substr(0, colon), label.substr(colon + 2)};
    }
    if (file.bad()) {
        throw std::invalid_argument("cannot read the language labels " + path);
    }
    std::vector<LanguageLabel> labels;
    labels.reserve(by_index.size());
    for (size_t i = 0; i < by_index.size(); i++) {
        if (!by_index[i].has_value()) {
            throw std::invalid_argument("language labels " + path + ": no label has index " +
                                        std::to_string(i));
        }
        labels.push_back(std::move(*by_index[i]));
    }
    if (labels.empty()) {
        throw std::invalid_argument("language labels " + path + ": the file names no language");
    }
    return labels;
}

namespace {

// Read and checked before the network is built, so that a label file that
// does not fit the classifier costs no device memory.
std::vector<LanguageLabel> labels_for(const std::string& id, const std::string& path,
                                      const EcapaClassifierConfig& classifier) {
    std::vector<LanguageLabel> labels = read_language_labels(path);
    if (labels.size() != classifier.classes) {
        throw std::invalid_argument("language model '" + id + "': " + path + " names " +
                                    std::to_string(labels.size()) +
                                    " languages, the classifier has " +
                                    std::to_string(classifier.classes) + " classes");
    }
    return labels;
}

}  // namespace

LanguageIdModel::LanguageIdModel(std::string id, const std::string& weights_path,
                                 const std::string& classifier_path,
                                 const std::string& labels_path, const AudioModelDevice& device,
                                 int threads, EcapaConfig config, EcapaClassifierConfig classifier)
    : id_(std::move(id)),
      labels_(labels_for(id_, labels_path, classifier)),
      network_("language model '" + id_ + "'", weights_path, classifier_path, device, threads,
               std::move(config), classifier) {}

std::vector<float> LanguageIdModel::score(std::span<const float> pcm) {
    const auto start = std::chrono::steady_clock::now();
    const std::vector<float> logits = network_.run(pcm);
    // Softmax in double: the largest logit taken out first, so no exponent
    // overflows.
    const double highest = *std::max_element(logits.begin(), logits.end());
    std::vector<double> weights(logits.size());
    double total = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        weights[i] = std::exp(static_cast<double>(logits[i]) - highest);
        total += weights[i];
    }
    std::vector<float> scores(logits.size());
    for (size_t i = 0; i < logits.size(); i++) {
        scores[i] = static_cast<float>(weights[i] / total);
    }
    metrics_record_language_id_window(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                             start)
            .count()));
    return scores;
}

}  // namespace asr::engine
