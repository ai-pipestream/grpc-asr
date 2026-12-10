#pragma once

#include <span>
#include <string>
#include <string_view>

namespace asr::engine {

// What an audio model that runs beside the transcript produces.
enum class AudioModelTask {
    kEventTags,
    kSpeakerEmbedding,
    kLanguageId,
    kAudioEmbedding,
    kAudioCaption,
};

// One published audio model this build knows how to run: where its weights
// are published, at which revision, what the files hash to, and the terms
// they are published under.
//
// The weights of these models are never part of an image or a release of
// this project, whatever their licence. An operator downloads them from the
// publisher with scripts/fetch-audio-models.sh, which shows the licence and
// asks for an OK first; a non-commercial licence is marked as such there and
// in GetServiceInfo. The server loads a file only when its SHA-256 is the
// one pinned here, so what it reports about a model's origin and licence is
// a statement about the bytes it actually runs.
struct AudioModelCatalogEntry {
    std::string_view id;
    AudioModelTask task;
    // Hugging Face repository and the commit the hashes below were taken at.
    std::string_view repository;
    std::string_view revision;
    std::string_view weights_file;
    std::string_view weights_sha256;
    // The model's own description of its sizes, read beside the weights.
    // Both empty for a model whose sizes are in the weights file alone.
    std::string_view config_file;
    std::string_view config_sha256;
    // A second weights file, for a model published as an encoder and a head
    // on it (a classifier). Both empty for a model in one weights file.
    std::string_view head_file;
    std::string_view head_sha256;
    // SPDX identifier of the licence the publisher states for the weights.
    std::string_view license;
    bool non_commercial;
    // The data the publisher says the weights were trained on.
    std::string_view training_data;
    // True for a small model of the same construction as a larger one of
    // its task, kept to test the runtime and to prove it on a device the
    // large one does not fit. What it writes is not what the task promises:
    // qwen3-asr-0.6b writes the words that are spoken, not a description.
    bool stand_in = false;

    // "https://huggingface.co/<repository>/tree/<revision>".
    std::string source_url() const;
    // "https://huggingface.co/<repository>/resolve/<revision>/<file>".
    std::string download_url(std::string_view file) const;
};

// Every model this build can run, in a fixed order.
std::span<const AudioModelCatalogEntry> audio_model_catalog();

// The entry for `id`, or nullptr when this build does not know the model.
const AudioModelCatalogEntry* find_audio_model(std::string_view id);

// "ced-tiny, ced-mini, ..." for messages.
std::string audio_model_ids(AudioModelTask task);

// Lower-case hex SHA-256 of a file. Throws std::invalid_argument when the
// file cannot be read.
std::string sha256_file_hex(const std::string& path);

// The directory an audio model's files live in: <models_dir>/audio/<id>.
std::string audio_model_dir(const std::string& models_dir, std::string_view id);

}  // namespace asr::engine
