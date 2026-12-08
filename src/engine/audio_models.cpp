#include "engine/audio_models.h"

#include <filesystem>
#include <print>
#include <stdexcept>

#include "engine/model_pool.h"

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

namespace {

constexpr std::string_view kFetchScript = "scripts/fetch-audio-models.sh";

double mebibytes(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

// The file must be the pinned one: what the server says about a model's
// origin and licence is only true of those bytes.
void require_pinned(const std::string& path, std::string_view expected,
                    const AudioModelCatalogEntry& entry, const std::string& models_dir) {
    if (!std::filesystem::is_regular_file(path)) {
        throw std::invalid_argument(
            "GRPC_ASR_AUDIO_EVENT_MODELS: model '" + std::string(entry.id) + "' has no file at " +
            path + ". Its weights are not part of this image: download them from " +
            entry.source_url() + " with " + std::string(kFetchScript) + " " +
            std::string(entry.id) + " " + models_dir + ", which shows the licence (" +
            std::string(entry.license) + ") and asks for an OK first");
    }
    const std::string actual = sha256_file_hex(path);
    if (actual != expected) {
        throw std::invalid_argument(
            "GRPC_ASR_AUDIO_EVENT_MODELS: " + path + " is not the file this build pins for '" +
            std::string(entry.id) + "' (sha256 " + actual + ", expected " + std::string(expected) +
            " from " + entry.source_url() + "); download it again with " +
            std::string(kFetchScript));
    }
}

}  // namespace

AudioModels::AudioModels(const Config& config, const ModelPool& pool) {
    if (config.audio_event_models.empty()) {
        return;
    }
    AudioModelDevice device;
    device.device = pool.compute_device();
    device.label = pool.compute_device_label();
    device.requirement = pool.compute_device_requirement();
    if (pool.backend() != "cpu" && device.device == nullptr) {
        // OpenVINO in encoder mode runs Whisper's encoder from an IR and
        // starts no ggml device; there is nothing for a ggml graph to run
        // on but the CPU, which nobody asked for.
        throw std::invalid_argument(
            "GRPC_ASR_AUDIO_EVENT_MODELS needs GRPC_ASR_OPENVINO_MODE=full under "
            "GRPC_ASR_BACKEND=openvino: the encoder mode has no OpenVINO device for an audio "
            "model's graph, and nothing runs on the CPU instead");
    }

    for (const std::string& id : config.audio_event_models) {
        const AudioModelCatalogEntry* entry = find_audio_model(id);
        if (entry == nullptr || entry->task != AudioModelTask::kEventTags) {
            throw std::invalid_argument("GRPC_ASR_AUDIO_EVENT_MODELS: '" + id +
                                        "' is not an audio event model this build knows (known: " +
                                        audio_model_ids(AudioModelTask::kEventTags) + ")");
        }
        const std::filesystem::path dir = audio_model_dir(config.models_dir, id);
        const std::string weights = (dir / entry->weights_file).string();
        const std::string model_config = (dir / entry->config_file).string();
        require_pinned(weights, entry->weights_sha256, *entry, config.models_dir);
        require_pinned(model_config, entry->config_sha256, *entry, config.models_dir);

        Loaded loaded;
        loaded.catalog = entry;
        loaded.model = std::make_unique<AudioEventModel>(id, weights, model_config, device,
                                                         static_cast<int>(config.threads));
        const AudioEventModel& model = *loaded.model;
        std::println("grpc-asr audio model loaded: {} (sound event tags, {} classes) on {}; "
                     "weights {:.1f} MiB and working memory {:.1f} MiB on the device; compute "
                     "nodes on the device: {}/{}; warmup {}ms",
                     id, model.labels().size(), model.device_label(),
                     mebibytes(model.weights_bytes()), mebibytes(model.compute_bytes()),
                     model.warmup_placement().on_device, model.warmup_placement().compute_nodes,
                     model.warmup_ms());
        std::println("grpc-asr audio model licence: {} weights are {}{} from {} (sha256 {}), "
                     "downloaded by the operator, never part of this image",
                     id, entry->license, entry->non_commercial ? " (non-commercial use only)" : "",
                     entry->source_url(), entry->weights_sha256);
        event_models_.push_back(std::move(loaded));
    }
}

AudioModels::~AudioModels() = default;

AudioEventModel* AudioModels::event_model(std::string_view id) const {
    if (id.empty()) {
        return event_models_.empty() ? nullptr : event_models_.front().model.get();
    }
    for (const Loaded& loaded : event_models_) {
        if (loaded.catalog->id == id) {
            return loaded.model.get();
        }
    }
    return nullptr;
}

std::string AudioModels::event_model_ids() const {
    std::string ids;
    for (const Loaded& loaded : event_models_) {
        ids += (ids.empty() ? "" : ", ") + std::string(loaded.catalog->id);
    }
    return ids;
}

void AudioModels::describe(asrv1::GetServiceInfoResponse* response) const {
    for (const Loaded& loaded : event_models_) {
        const AudioEventModel& model = *loaded.model;
        asrv1::AudioModelInfo* info = response->add_audio_models();
        info->set_id(std::string(loaded.catalog->id));
        info->set_task(asrv1::AUDIO_MODEL_TASK_EVENT_TAGS);
        info->set_device(model.device_label());
        info->set_weights_bytes(model.weights_bytes());
        info->set_compute_bytes(model.compute_bytes());
        info->set_compute_nodes(static_cast<uint32_t>(model.warmup_placement().compute_nodes));
        info->set_compute_nodes_on_device(
            static_cast<uint32_t>(model.warmup_placement().on_device));
        info->set_license(std::string(loaded.catalog->license));
        info->set_non_commercial(loaded.catalog->non_commercial);
        info->set_source_url(loaded.catalog->source_url());
        info->set_weights_sha256(std::string(loaded.catalog->weights_sha256));
        info->set_class_count(static_cast<uint32_t>(model.labels().size()));
    }
}

}  // namespace asr::engine
