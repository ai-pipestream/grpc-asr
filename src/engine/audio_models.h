#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ai/pipestream/asr/v1/asr_service.pb.h"
#include "config.h"
#include "engine/audio_event_model.h"
#include "engine/audio_model_catalog.h"

namespace asr::engine {

class ModelPool;

// The audio models that run beside Whisper, loaded once at startup on the
// device the server's backend selects. Like the Whisper pool, a model that
// cannot be loaded as configured stops the process: an id this build does
// not know, files that are missing or are not the pinned ones, or a model
// whose graph does not run completely on the device.
class AudioModels {
  public:
    // Loads config.audio_event_models, in order. `pool` names the device;
    // it must outlive this object.
    AudioModels(const Config& config, const ModelPool& pool);
    ~AudioModels();

    AudioModels(const AudioModels&) = delete;
    AudioModels& operator=(const AudioModels&) = delete;

    // The loaded audio event model called `id`, or the first configured one
    // when `id` is empty. nullptr when there is no such model.
    AudioEventModel* event_model(std::string_view id) const;

    // "ced-base, ced-tiny" for messages; empty when none is loaded.
    std::string event_model_ids() const;

    // One AudioModelInfo per loaded model, in configuration order.
    void describe(ai::pipestream::asr::v1::GetServiceInfoResponse* response) const;

  private:
    struct Loaded {
        const AudioModelCatalogEntry* catalog = nullptr;
        std::unique_ptr<AudioEventModel> model;
    };
    std::vector<Loaded> event_models_;
};

}  // namespace asr::engine
