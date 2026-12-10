#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ai/pipestream/asr/v1/asr_service.pb.h"
#include "config.h"
#include "engine/audio_caption_model.h"
#include "engine/audio_embedding_model.h"
#include "engine/audio_event_model.h"
#include "engine/audio_model_catalog.h"
#include "engine/language_id_model.h"
#include "engine/speaker_embedding_model.h"

namespace asr::engine {

class ModelPool;

// The audio models that run beside Whisper, loaded once at startup on the
// device the server's backend selects. Like the Whisper pool, a model that
// cannot be loaded as configured stops the process: an id this build does
// not know, files that are missing or are not the pinned ones, or a model
// whose graph does not run completely on the device.
class AudioModels {
  public:
    // Loads config.audio_event_models, then
    // config.speaker_embedding_models, then config.language_id_models, then
    // config.audio_embedding_models, then config.audio_caption_models, each
    // in order. `pool` names the device; it must outlive this object.
    AudioModels(const Config& config, const ModelPool& pool);
    ~AudioModels();

    AudioModels(const AudioModels&) = delete;
    AudioModels& operator=(const AudioModels&) = delete;

    // The loaded audio event model called `id`, or the first configured one
    // when `id` is empty. nullptr when there is no such model.
    AudioEventModel* event_model(std::string_view id) const;

    // "ced-base, ced-tiny" for messages; empty when none is loaded.
    std::string event_model_ids() const;

    // The loaded speaker embedding model called `id`, or the first
    // configured one when `id` is empty. nullptr when there is no such
    // model.
    SpeakerEmbeddingModel* speaker_model(std::string_view id) const;

    // "ecapa-voxceleb" for messages; empty when none is loaded.
    std::string speaker_model_ids() const;

    // The loaded language identification model called `id`, or the first
    // configured one when `id` is empty. nullptr when there is no such
    // model.
    LanguageIdModel* language_model(std::string_view id) const;

    // "voxlingua107-ecapa" for messages; empty when none is loaded.
    std::string language_model_ids() const;

    // The loaded audio embedding model called `id`, or the first configured
    // one when `id` is empty. nullptr when there is no such model.
    AudioEmbeddingModel* embedding_model(std::string_view id) const;

    // "clap-htsat-unfused" for messages; empty when none is loaded.
    std::string embedding_model_ids() const;

    // The loaded audio caption model called `id`, or the first configured
    // one when `id` is empty. nullptr when there is no such model.
    AudioCaptionModel* caption_model(std::string_view id) const;

    // "qwen3-omni-captioner" for messages; empty when none is loaded.
    std::string caption_model_ids() const;

    // One AudioModelInfo per loaded model, in configuration order.
    void describe(ai::pipestream::asr::v1::GetServiceInfoResponse* response) const;

  private:
    template <typename Model>
    struct Loaded {
        const AudioModelCatalogEntry* catalog = nullptr;
        std::unique_ptr<Model> model;
    };
    std::vector<Loaded<AudioEventModel>> event_models_;
    std::vector<Loaded<SpeakerEmbeddingModel>> speaker_models_;
    std::vector<Loaded<LanguageIdModel>> language_models_;
    std::vector<Loaded<AudioEmbeddingModel>> embedding_models_;
    std::vector<Loaded<AudioCaptionModel>> caption_models_;
};

}  // namespace asr::engine
