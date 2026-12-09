#include "engine/audio_models.h"

#include <filesystem>
#include <print>
#include <stdexcept>

#include "engine/model_pool.h"

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

namespace {

constexpr std::string_view kFetchScript = "scripts/fetch-audio-models.sh";
constexpr std::string_view kEventSetting = "GRPC_ASR_AUDIO_EVENT_MODELS";
constexpr std::string_view kSpeakerSetting = "GRPC_ASR_SPEAKER_EMBEDDING_MODELS";
constexpr std::string_view kLanguageSetting = "GRPC_ASR_LANGUAGE_ID_MODELS";
constexpr std::string_view kEmbeddingSetting = "GRPC_ASR_AUDIO_EMBEDDING_MODELS";
constexpr std::string_view kCaptionSetting = "GRPC_ASR_AUDIO_CAPTION_MODELS";

double mebibytes(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

// The file must be the pinned one: what the server says about a model's
// origin and licence is only true of those bytes. `setting` is the
// environment variable that named the model.
void require_pinned(const std::string& path, std::string_view expected,
                    const AudioModelCatalogEntry& entry, const std::string& models_dir,
                    std::string_view setting) {
    if (!std::filesystem::is_regular_file(path)) {
        throw std::invalid_argument(
            std::string(setting) + ": model '" + std::string(entry.id) + "' has no file at " +
            path + ". Its weights are not part of this image: download them from " +
            entry.source_url() + " with " + std::string(kFetchScript) + " " +
            std::string(entry.id) + " " + models_dir + ", which shows the licence (" +
            std::string(entry.license) + ") and asks for an OK first");
    }
    const std::string actual = sha256_file_hex(path);
    if (actual != expected) {
        throw std::invalid_argument(
            std::string(setting) + ": " + path + " is not the file this build pins for '" +
            std::string(entry.id) + "' (sha256 " + actual + ", expected " + std::string(expected) +
            " from " + entry.source_url() + "); download it again with " +
            std::string(kFetchScript));
    }
}

// The catalogue entry of a configured id, which must be a model of `task`.
const AudioModelCatalogEntry& known_model(const std::string& id, AudioModelTask task,
                                          std::string_view setting, std::string_view kind) {
    const AudioModelCatalogEntry* entry = find_audio_model(id);
    if (entry == nullptr || entry->task != task) {
        throw std::invalid_argument(std::string(setting) + ": '" + id + "' is not " +
                                    std::string(kind) + " this build knows (known: " +
                                    audio_model_ids(task) + ")");
    }
    return *entry;
}

// The path of the entry's weights, and of its config and its head when it
// has them (else empty), each checked against its pin.
struct PinnedFiles {
    std::string weights;
    std::string config;
    std::string head;
};

PinnedFiles pinned_files(const AudioModelCatalogEntry& entry, const std::string& models_dir,
                         std::string_view setting) {
    const std::filesystem::path dir = audio_model_dir(models_dir, entry.id);
    PinnedFiles files;
    files.weights = (dir / entry.weights_file).string();
    require_pinned(files.weights, entry.weights_sha256, entry, models_dir, setting);
    if (!entry.config_file.empty()) {
        files.config = (dir / entry.config_file).string();
        require_pinned(files.config, entry.config_sha256, entry, models_dir, setting);
    }
    if (!entry.head_file.empty()) {
        files.head = (dir / entry.head_file).string();
        require_pinned(files.head, entry.head_sha256, entry, models_dir, setting);
    }
    return files;
}

void print_licence(const AudioModelCatalogEntry& entry) {
    std::println("grpc-asr audio model licence: {} weights are {}{} from {} (sha256 {}), "
                 "downloaded by the operator, never part of this image",
                 entry.id, entry.license, entry.non_commercial ? " (non-commercial use only)" : "",
                 entry.source_url(), entry.weights_sha256);
}

template <typename Loaded>
auto* find_loaded(const std::vector<Loaded>& models, std::string_view id) {
    if (id.empty()) {
        return models.empty() ? nullptr : models.front().model.get();
    }
    for (const Loaded& loaded : models) {
        if (loaded.catalog->id == id) {
            return loaded.model.get();
        }
    }
    return static_cast<decltype(models.front().model.get())>(nullptr);
}

template <typename Loaded>
std::string loaded_ids(const std::vector<Loaded>& models) {
    std::string ids;
    for (const Loaded& loaded : models) {
        ids += (ids.empty() ? "" : ", ") + std::string(loaded.catalog->id);
    }
    return ids;
}

// What every audio model reports about itself in GetServiceInfo.
template <typename Model>
asrv1::AudioModelInfo* describe_model(const AudioModelCatalogEntry& catalog, const Model& model,
                                      asrv1::AudioModelTask task,
                                      asrv1::GetServiceInfoResponse* response) {
    asrv1::AudioModelInfo* info = response->add_audio_models();
    info->set_id(std::string(catalog.id));
    info->set_task(task);
    info->set_device(model.device_label());
    info->set_weights_bytes(model.weights_bytes());
    info->set_compute_bytes(model.compute_bytes());
    info->set_compute_nodes(static_cast<uint32_t>(model.warmup_placement().compute_nodes));
    info->set_compute_nodes_on_device(static_cast<uint32_t>(model.warmup_placement().on_device));
    info->set_license(std::string(catalog.license));
    info->set_non_commercial(catalog.non_commercial);
    info->set_source_url(catalog.source_url());
    info->set_weights_sha256(std::string(catalog.weights_sha256));
    info->set_window_ms(
        static_cast<uint32_t>(model.window_samples() * 1000ULL / model.sample_rate()));
    info->set_sample_rate_hz(static_cast<uint32_t>(model.sample_rate()));
    return info;
}

}  // namespace

AudioModels::AudioModels(const Config& config, const ModelPool& pool) {
    if (config.audio_event_models.empty() && config.speaker_embedding_models.empty() &&
        config.language_id_models.empty() && config.audio_embedding_models.empty() &&
        config.audio_caption_models.empty()) {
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
        const std::string_view setting = !config.audio_event_models.empty() ? kEventSetting
                                         : !config.speaker_embedding_models.empty()
                                             ? kSpeakerSetting
                                         : !config.language_id_models.empty() ? kLanguageSetting
                                         : !config.audio_embedding_models.empty()
                                             ? kEmbeddingSetting
                                             : kCaptionSetting;
        throw std::invalid_argument(
            std::string(setting) +
            " needs GRPC_ASR_OPENVINO_MODE=full under GRPC_ASR_BACKEND=openvino: the encoder "
            "mode has no OpenVINO device for an audio model's graph, and nothing runs on the "
            "CPU instead");
    }
    const int threads = static_cast<int>(config.threads);

    for (const std::string& id : config.audio_event_models) {
        const AudioModelCatalogEntry& entry =
            known_model(id, AudioModelTask::kEventTags, kEventSetting, "an audio event model");
        const PinnedFiles files = pinned_files(entry, config.models_dir, kEventSetting);

        Loaded<AudioEventModel> loaded;
        loaded.catalog = &entry;
        loaded.model =
            std::make_unique<AudioEventModel>(id, files.weights, files.config, device, threads);
        const AudioEventModel& model = *loaded.model;
        std::println("grpc-asr audio model loaded: {} (sound event tags, {} classes) on {}; "
                     "weights {:.1f} MiB and working memory {:.1f} MiB on the device; compute "
                     "nodes on the device: {}/{}; warmup {}ms",
                     id, model.labels().size(), model.device_label(),
                     mebibytes(model.weights_bytes()), mebibytes(model.compute_bytes()),
                     model.warmup_placement().on_device, model.warmup_placement().compute_nodes,
                     model.warmup_ms());
        print_licence(entry);
        event_models_.push_back(std::move(loaded));
    }

    for (const std::string& id : config.speaker_embedding_models) {
        const AudioModelCatalogEntry& entry = known_model(
            id, AudioModelTask::kSpeakerEmbedding, kSpeakerSetting, "a speaker embedding model");
        const PinnedFiles files = pinned_files(entry, config.models_dir, kSpeakerSetting);

        Loaded<SpeakerEmbeddingModel> loaded;
        loaded.catalog = &entry;
        loaded.model = std::make_unique<SpeakerEmbeddingModel>(id, files.weights, device, threads);
        const SpeakerEmbeddingModel& model = *loaded.model;
        std::println("grpc-asr audio model loaded: {} (speaker embeddings, {} values) on {}; "
                     "weights {:.1f} MiB and working memory {:.1f} MiB on the device; compute "
                     "nodes on the device: {}/{}; warmup {}ms",
                     id, model.dimensions(), model.device_label(),
                     mebibytes(model.weights_bytes()), mebibytes(model.compute_bytes()),
                     model.warmup_placement().on_device, model.warmup_placement().compute_nodes,
                     model.warmup_ms());
        print_licence(entry);
        speaker_models_.push_back(std::move(loaded));
    }

    for (const std::string& id : config.language_id_models) {
        const AudioModelCatalogEntry& entry = known_model(
            id, AudioModelTask::kLanguageId, kLanguageSetting, "a language identification model");
        const PinnedFiles files = pinned_files(entry, config.models_dir, kLanguageSetting);

        Loaded<LanguageIdModel> loaded;
        loaded.catalog = &entry;
        loaded.model = std::make_unique<LanguageIdModel>(id, files.weights, files.head,
                                                         files.config, device, threads);
        const LanguageIdModel& model = *loaded.model;
        std::println("grpc-asr audio model loaded: {} (spoken language, {} languages) on {}; "
                     "weights {:.1f} MiB and working memory {:.1f} MiB on the device; compute "
                     "nodes on the device: {}/{}; warmup {}ms",
                     id, model.labels().size(), model.device_label(),
                     mebibytes(model.weights_bytes()), mebibytes(model.compute_bytes()),
                     model.warmup_placement().on_device, model.warmup_placement().compute_nodes,
                     model.warmup_ms());
        print_licence(entry);
        language_models_.push_back(std::move(loaded));
    }

    for (const std::string& id : config.audio_embedding_models) {
        const AudioModelCatalogEntry& entry = known_model(
            id, AudioModelTask::kAudioEmbedding, kEmbeddingSetting, "an audio embedding model");
        const PinnedFiles files = pinned_files(entry, config.models_dir, kEmbeddingSetting);

        Loaded<AudioEmbeddingModel> loaded;
        loaded.catalog = &entry;
        loaded.model = std::make_unique<AudioEmbeddingModel>(id, files.weights, device, threads);
        const AudioEmbeddingModel& model = *loaded.model;
        std::println("grpc-asr audio model loaded: {} (audio embeddings, {} values, hears {} Hz) "
                     "on {}; weights {:.1f} MiB and working memory {:.1f} MiB on the device; "
                     "compute nodes on the device: {}/{}; warmup {}ms",
                     id, model.dimensions(), model.sample_rate(), model.device_label(),
                     mebibytes(model.weights_bytes()), mebibytes(model.compute_bytes()),
                     model.warmup_placement().on_device, model.warmup_placement().compute_nodes,
                     model.warmup_ms());
        print_licence(entry);
        embedding_models_.push_back(std::move(loaded));
    }

    // A caption model runs on the server's card like every model here, but
    // not always through the server's backend: ggml's OpenVINO backend runs
    // text models and not llama.cpp's audio input, so under openvino the
    // model is loaded on the Vulkan device that is the same card, found by
    // its PCI address. Under cuda and cpu it is the server's own device.
    AudioModelDevice caption_device = device;
    if (!config.audio_caption_models.empty() && pool.backend() == "openvino") {
        const std::string requirement =
            std::string(kCaptionSetting) + " under GRPC_ASR_BACKEND=openvino";
        if (pool.compute_device_pci().empty()) {
            throw std::invalid_argument(
                requirement + ": a caption model runs on the OpenVINO device's card through "
                              "ggml's Vulkan backend, and " +
                device.label + " is not a card on the PCI bus; nothing runs on the CPU instead");
        }
        const VulkanGgmlDevice vulkan =
            find_vulkan_ggml_device(pool.compute_device_pci(), requirement);
        caption_device = {.device = vulkan.device,
                          .label = vulkan.name + " (" + vulkan.description + " at " +
                                   pool.compute_device_pci() + ")",
                          .requirement = requirement};
    }

    for (const std::string& id : config.audio_caption_models) {
        const AudioModelCatalogEntry& entry = known_model(
            id, AudioModelTask::kAudioCaption, kCaptionSetting, "an audio caption model");
        const PinnedFiles files = pinned_files(entry, config.models_dir, kCaptionSetting);

        Loaded<AudioCaptionModel> loaded;
        loaded.catalog = &entry;
        loaded.model =
            std::make_unique<AudioCaptionModel>(id, files.weights, files.head, caption_device,
                                                threads);
        const AudioCaptionModel& model = *loaded.model;
        std::println("grpc-asr audio model loaded: {} (audio captions{}) on {}; weights {:.1f} "
                     "MiB and working memory {:.1f} MiB on the device, {:.1f} MiB in host "
                     "memory; compute nodes on the device: {}/{}",
                     id, entry.stand_in ? ", a stand-in that writes what is spoken" : "",
                     model.device_label(), mebibytes(model.weights_bytes()),
                     mebibytes(model.compute_bytes()), mebibytes(model.host_bytes()),
                     model.compute_nodes_on_device(), model.compute_nodes());
        print_licence(entry);
        caption_models_.push_back(std::move(loaded));
    }
}

AudioModels::~AudioModels() = default;

AudioEventModel* AudioModels::event_model(std::string_view id) const {
    return find_loaded(event_models_, id);
}

std::string AudioModels::event_model_ids() const {
    return loaded_ids(event_models_);
}

SpeakerEmbeddingModel* AudioModels::speaker_model(std::string_view id) const {
    return find_loaded(speaker_models_, id);
}

std::string AudioModels::speaker_model_ids() const {
    return loaded_ids(speaker_models_);
}

LanguageIdModel* AudioModels::language_model(std::string_view id) const {
    return find_loaded(language_models_, id);
}

std::string AudioModels::language_model_ids() const {
    return loaded_ids(language_models_);
}

AudioEmbeddingModel* AudioModels::embedding_model(std::string_view id) const {
    return find_loaded(embedding_models_, id);
}

std::string AudioModels::embedding_model_ids() const {
    return loaded_ids(embedding_models_);
}

AudioCaptionModel* AudioModels::caption_model(std::string_view id) const {
    return find_loaded(caption_models_, id);
}

std::string AudioModels::caption_model_ids() const {
    return loaded_ids(caption_models_);
}

void AudioModels::describe(asrv1::GetServiceInfoResponse* response) const {
    for (const auto& loaded : event_models_) {
        describe_model(*loaded.catalog, *loaded.model, asrv1::AUDIO_MODEL_TASK_EVENT_TAGS, response)
            ->set_class_count(static_cast<uint32_t>(loaded.model->labels().size()));
    }
    for (const auto& loaded : speaker_models_) {
        describe_model(*loaded.catalog, *loaded.model, asrv1::AUDIO_MODEL_TASK_SPEAKER_EMBEDDING,
                       response)
            ->set_embedding_dimensions(static_cast<uint32_t>(loaded.model->dimensions()));
    }
    for (const auto& loaded : language_models_) {
        describe_model(*loaded.catalog, *loaded.model, asrv1::AUDIO_MODEL_TASK_LANGUAGE_ID,
                       response)
            ->set_class_count(static_cast<uint32_t>(loaded.model->labels().size()));
    }
    for (const auto& loaded : embedding_models_) {
        describe_model(*loaded.catalog, *loaded.model, asrv1::AUDIO_MODEL_TASK_AUDIO_EMBEDDING,
                       response)
            ->set_embedding_dimensions(static_cast<uint32_t>(loaded.model->dimensions()));
    }
    for (const auto& loaded : caption_models_) {
        // A caption model is not one graph of one size, so it describes
        // itself: its window is the request's choice.
        const AudioModelCatalogEntry& catalog = *loaded.catalog;
        const AudioCaptionModel& model = *loaded.model;
        asrv1::AudioModelInfo* info = response->add_audio_models();
        info->set_id(std::string(catalog.id));
        info->set_task(asrv1::AUDIO_MODEL_TASK_AUDIO_CAPTION);
        info->set_device(model.device_label());
        info->set_weights_bytes(model.weights_bytes());
        info->set_compute_bytes(model.compute_bytes());
        info->set_host_bytes(model.host_bytes());
        info->set_compute_nodes(static_cast<uint32_t>(model.compute_nodes()));
        info->set_compute_nodes_on_device(static_cast<uint32_t>(model.compute_nodes_on_device()));
        info->set_license(std::string(catalog.license));
        info->set_non_commercial(catalog.non_commercial);
        info->set_source_url(catalog.source_url());
        info->set_weights_sha256(std::string(catalog.weights_sha256));
        info->set_window_ms(static_cast<uint32_t>(model.limits().max_window_samples * 1000ULL /
                                                  model.sample_rate()));
        info->set_sample_rate_hz(static_cast<uint32_t>(model.sample_rate()));
        info->set_stand_in(catalog.stand_in);
    }
}

}  // namespace asr::engine
