#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "engine/ecapa_network.h"

namespace asr::engine {

// One language a spoken language model tells apart, as its publisher names
// it: the code before the colon of a label ("en") and the name after it
// ("English").
struct LanguageLabel {
    std::string code;
    std::string name;
};

// The encoder sizes of speechbrain/lang-id-voxlingua107-ecapa: an ECAPA-TDNN
// over 60 mel bands with a 256-value embedding.
EcapaConfig voxlingua107_ecapa_config();

// Reads a SpeechBrain CategoricalEncoder file ("'en: English' => 20" per
// line, then a separator and settings) into labels ordered by index. Throws
// std::invalid_argument when the file cannot be read, a label line is not of
// that form, or the indexes are not 0 to n - 1, each once.
std::vector<LanguageLabel> read_language_labels(const std::string& path);

// A spoken language classifier: an ECAPA-TDNN encoder and the classifier on
// its embedding (engine/ecapa_network.h), both on the device, and a softmax
// over the classes on the CPU.
//
// score() is safe to call from several streams; inferences are serialized.
class LanguageIdModel {
  public:
    // Loads the encoder (`weights_path`, embedding_model.ckpt), the
    // classifier (`classifier_path`, classifier.ckpt) and the labels
    // (`labels_path`, label_encoder.txt) on `device`. Throws as
    // EcapaNetwork does, and std::invalid_argument when the labels are
    // malformed or are not one per class.
    LanguageIdModel(std::string id, const std::string& weights_path,
                    const std::string& classifier_path, const std::string& labels_path,
                    const AudioModelDevice& device, int threads,
                    EcapaConfig config = voxlingua107_ecapa_config(),
                    EcapaClassifierConfig classifier = {});

    const std::string& id() const { return id_; }
    // Sample rate the model hears, in hertz. Always the service's model rate.
    size_t sample_rate() const { return network_.sample_rate(); }
    // Samples of one window: the only length the network runs at.
    size_t window_samples() const { return network_.window_samples(); }
    // The languages, in class order.
    const std::vector<LanguageLabel>& labels() const { return labels_; }

    // The probability of each language for one window of mono PCM at
    // sample_rate(): 1 to window_samples() samples, a shorter window
    // repeated to fill the window. One value per label, summing to 1: the
    // languages are exclusive. Throws std::invalid_argument on an empty or
    // over-long window and std::runtime_error when the graph cannot be
    // computed.
    std::vector<float> score(std::span<const float> pcm);

    const std::string& device_label() const { return network_.device_label(); }
    uint64_t weights_bytes() const { return network_.weights_bytes(); }
    uint64_t compute_bytes() const { return network_.compute_bytes(); }
    const StagePlacement& warmup_placement() const { return network_.warmup_placement(); }
    uint64_t off_device_nodes() const { return network_.off_device_nodes(); }
    uint64_t warmup_ms() const { return network_.warmup_ms(); }

  private:
    std::string id_;
    std::vector<LanguageLabel> labels_;
    EcapaNetwork network_;
};

}  // namespace asr::engine
