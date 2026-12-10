// Environment parsing: defaults, the models list, and the fail-loud
// contract on malformed values. Every case pins the full GRPC_ASR_*
// environment first so ambient variables cannot leak into a check.

#include "config.h"

#include <cstdlib>
#include <print>
#include <stdexcept>
#include <string>

#include "fixture.h"

using asr::Config;
using asr::load_config_from_env;

namespace {

void clear_env() {
    for (const char* name :
         {"GRPC_ASR_LISTEN_ADDRESS", "GRPC_ASR_BACKEND", "GRPC_ASR_CUDA_DEVICE",
          "GRPC_ASR_OPENVINO_MODE", "GRPC_ASR_OPENVINO_DEVICE", "GRPC_ASR_OPENVINO_CACHE_DIR",
          "GRPC_ASR_METAL_DEVICE",
          "GRPC_ASR_MODELS_DIR", "GRPC_ASR_MODELS", "GRPC_ASR_AUDIO_EVENT_MODELS",
          "GRPC_ASR_SPEAKER_EMBEDDING_MODELS", "GRPC_ASR_LANGUAGE_ID_MODELS",
          "GRPC_ASR_AUDIO_EMBEDDING_MODELS", "GRPC_ASR_AUDIO_CAPTION_MODELS",
          "GRPC_ASR_CONCURRENCY",
          "GRPC_ASR_WARMUP", "GRPC_ASR_QUEUE_TIMEOUT_SECONDS",
          "GRPC_ASR_MAX_MEDIA_BYTES", "GRPC_ASR_MAX_DURATION_SECONDS",
          "GRPC_ASR_WINDOW_SECONDS", "GRPC_ASR_MIN_WINDOW_SECONDS",
          "GRPC_ASR_WINDOW_STALL_MS", "GRPC_ASR_MAX_CHANNELS",
          "GRPC_ASR_THREADS", "GRPC_ASR_KEYFRAME_INTERVAL_SECONDS",
          "GRPC_ASR_METRICS_INTERVAL_SECONDS", "GRPC_ASR_METRICS_ADDRESS",
          "GRPC_ASR_REMOTE_ALLOWED_HOSTS", "GRPC_ASR_TOOL_INACTIVITY_SECONDS",
          "GRPC_ASR_DOCUMENT_WORD_PROVENANCE", "GRPC_ASR_FFMPEG", "GRPC_ASR_FFPROBE"}) {
        ::unsetenv(name);
    }
}

// True when load_config_from_env throws std::invalid_argument naming the
// offending variable.
bool rejects(const char* name, const char* value) {
    clear_env();
    ::setenv(name, value, 1);
    try {
        (void)load_config_from_env();
    } catch (const std::invalid_argument& error) {
        return std::string(error.what()).contains(name);
    }
    return false;
}

void verify_defaults() {
    clear_env();
    const Config config = load_config_from_env();
    require(config.listen_address == "0.0.0.0:50055", "default listen address");
    require(config.backend == "cuda", "cuda is the default backend");
    require(config.openvino_mode == "full",
            "the openvino backend runs the whole Whisper graph on the device by default");
    require(config.openvino_device == "GPU", "OpenVINO targets the GPU by default");
    require(config.openvino_cache_dir == "/tmp/grpc-asr-openvino-cache",
            "default OpenVINO compile cache dir");
    require(config.models_dir == "/models", "default models dir");
    require(config.models.empty(), "no models named means discovery");
    require(config.concurrency == 2, "default concurrency");
    require(config.warmup, "startup warmup is enabled by default");
    require(config.queue_timeout_seconds == 1800, "default queue timeout");
    require(config.max_media_bytes == 256ULL * 1024 * 1024, "default media cap");
    require(config.window_seconds == 480, "default window");
    require(config.min_window_seconds == 30, "default min window");
    require(config.window_stall_ms == 500, "default window stall threshold");
    require(config.max_channels == 2, "default per-channel cap");
    require(config.metrics_address.empty(), "Prometheus listener is off by default");
    require(config.remote_allowed_hosts.empty(), "remote transcription is off by default");
    require(config.ffmpeg == "ffmpeg" && config.ffprobe == "ffprobe", "default tool names");
    require(config.document_word_provenance, "word provenance is on unless turned off");
}

void verify_word_provenance_switch() {
    for (const char* off : {"0", "false", "FALSE"}) {
        clear_env();
        ::setenv("GRPC_ASR_DOCUMENT_WORD_PROVENANCE", off, 1);
        require(!load_config_from_env().document_word_provenance,
                std::string("word provenance off via ") + off);
    }
    for (const char* on : {"1", "true", "True"}) {
        clear_env();
        ::setenv("GRPC_ASR_DOCUMENT_WORD_PROVENANCE", on, 1);
        require(load_config_from_env().document_word_provenance,
                std::string("word provenance on via ") + on);
    }
    require(rejects("GRPC_ASR_DOCUMENT_WORD_PROVENANCE", "maybe"),
            "a non-boolean word provenance switch fails loud");
}

void verify_overrides() {
    clear_env();
    ::setenv("GRPC_ASR_BACKEND", "cpu", 1);
    ::setenv("GRPC_ASR_LISTEN_ADDRESS", "127.0.0.1:9", 1);
    ::setenv("GRPC_ASR_CONCURRENCY", "5", 1);
    ::setenv("GRPC_ASR_THREADS", "8", 1);
    ::setenv("GRPC_ASR_OPENVINO_DEVICE", "NPU", 1);
    const Config config = load_config_from_env();
    require(config.backend == "cpu", "backend override");
    require(config.listen_address == "127.0.0.1:9", "listen address override");
    require(config.concurrency == 5, "concurrency override");
    require(config.threads == 8, "threads override");
    require(config.openvino_device == "NPU", "OpenVINO device override");
}

void verify_models_list() {
    clear_env();
    ::setenv("GRPC_ASR_MODELS", " tiny.en , large-v3 ,", 1);
    const Config config = load_config_from_env();
    require(config.models.size() == 2, "two models parsed");
    require(config.models[0] == "tiny.en" && config.models[1] == "large-v3",
            "names are trimmed and empty items dropped");
}

void verify_rejects() {
    require(rejects("GRPC_ASR_BACKEND", "unknown"), "unknown backend fails loud");
    clear_env();
    ::setenv("GRPC_ASR_BACKEND", "metal", 1);
    ::setenv("GRPC_ASR_METAL_DEVICE", "1", 1);
    require(load_config_from_env().backend == "metal", "explicit Metal backend accepted");
    require(load_config_from_env().metal_device == 1, "Metal device override");
    require(rejects("GRPC_ASR_METAL_DEVICE", "-1"), "negative Metal device rejected");
    require(rejects("GRPC_ASR_METAL_DEVICE", "64"), "out-of-range Metal device rejected");
    require(rejects("GRPC_ASR_MODELS", " , "), "a models list naming no models fails loud");
    require(rejects("GRPC_ASR_CONCURRENCY", "0"), "below-minimum concurrency fails loud");
    require(rejects("GRPC_ASR_CONCURRENCY", "65"), "above-maximum concurrency fails loud");
    require(rejects("GRPC_ASR_CONCURRENCY", "two"), "non-numeric size fails loud");
    require(rejects("GRPC_ASR_CONCURRENCY", "2x"), "trailing junk fails loud");
    require(rejects("GRPC_ASR_WINDOW_SECONDS", "5"), "sub-minimum window fails loud");
    require(rejects("GRPC_ASR_MAX_MEDIA_BYTES", "512"), "sub-minimum media cap fails loud");
    for (const char* device : {"AUTO:GPU,CPU", "AUTO", "HETERO:GPU,CPU", "MULTI:GPU,CPU",
                               "BATCH:GPU", "GPU.", "GPU.x", "GPUX", "gpu"}) {
        require(rejects("GRPC_ASR_OPENVINO_DEVICE", device),
                std::string("an OpenVINO device list or malformed device fails loud: ") + device);
    }
    for (const char* device : {"GPU", "GPU.1", "NPU", "NPU.0", "CPU"}) {
        clear_env();
        ::setenv("GRPC_ASR_OPENVINO_DEVICE", device, 1);
        require(load_config_from_env().openvino_device == device,
                std::string("a single OpenVINO device is accepted: ") + device);
    }
}

// The mode is a closed choice between two named placements; nothing else is
// accepted, and neither is reached by default from the other.
void verify_openvino_mode() {
    for (const char* mode : {"full", "encoder"}) {
        clear_env();
        ::setenv("GRPC_ASR_OPENVINO_MODE", mode, 1);
        require(load_config_from_env().openvino_mode == mode,
                std::string("OpenVINO mode is accepted: ") + mode);
    }
    clear_env();
    ::setenv("GRPC_ASR_OPENVINO_MODE", "", 1);
    require(load_config_from_env().openvino_mode == "full",
            "an empty mode is the default, the full graph");
    for (const char* mode : {"FULL", "Encoder", "decoder", "auto", "encoder,full", "cpu", " full"}) {
        require(rejects("GRPC_ASR_OPENVINO_MODE", mode),
                std::string("an unknown OpenVINO mode fails loud: ") + mode);
    }
    // The mode is validated whatever the backend, so a typo cannot wait for
    // the day the backend is switched.
    clear_env();
    ::setenv("GRPC_ASR_BACKEND", "cpu", 1);
    ::setenv("GRPC_ASR_OPENVINO_MODE", "gpu", 1);
    bool threw = false;
    try {
        (void)load_config_from_env();
    } catch (const std::invalid_argument& error) {
        threw = std::string(error.what()).contains("GRPC_ASR_OPENVINO_MODE must be full or encoder");
    }
    require(threw, "the mode is checked under every backend and the message lists the choices");
}

void verify_queue_timeout() {
    clear_env();
    ::setenv("GRPC_ASR_QUEUE_TIMEOUT_SECONDS", "30", 1);
    require(load_config_from_env().queue_timeout_seconds == 30, "queue timeout override");
    clear_env();
    ::setenv("GRPC_ASR_QUEUE_TIMEOUT_SECONDS", "0", 1);
    require(load_config_from_env().queue_timeout_seconds == 0,
            "queue timeout 0 waits as long as the client does");
    require(rejects("GRPC_ASR_QUEUE_TIMEOUT_SECONDS", "-1"), "a negative queue timeout fails loud");
    require(rejects("GRPC_ASR_QUEUE_TIMEOUT_SECONDS", "soon"),
            "a non-numeric queue timeout fails loud");
}

void verify_metrics_can_be_disabled() {
    clear_env();
    ::setenv("GRPC_ASR_METRICS_INTERVAL_SECONDS", "0", 1);
    require(load_config_from_env().metrics_interval_seconds == 0,
            "metrics interval 0 is a valid off switch");
}

void verify_warmup_and_openvino_cache() {
    clear_env();
    ::setenv("GRPC_ASR_WARMUP", "0", 1);
    ::setenv("GRPC_ASR_OPENVINO_CACHE_DIR", "/var/cache/openvino", 1);
    const Config config = load_config_from_env();
    require(!config.warmup, "warmup disabled via 0");
    require(config.openvino_cache_dir == "/var/cache/openvino",
            "OpenVINO cache dir overridden");
    require(rejects("GRPC_ASR_WARMUP", "later"), "non-boolean warmup fails loud");
}

void verify_window_and_channel_knobs() {
    clear_env();
    ::setenv("GRPC_ASR_WINDOW_SECONDS", "15", 1);
    const Config auto_clamped = load_config_from_env();
    require(auto_clamped.window_seconds == 15 && auto_clamped.min_window_seconds == 15,
            "default min_window_seconds clamps down to window_seconds when unset");

    clear_env();
    ::setenv("GRPC_ASR_WINDOW_SECONDS", "120", 1);
    ::setenv("GRPC_ASR_MIN_WINDOW_SECONDS", "20", 1);
    ::setenv("GRPC_ASR_WINDOW_STALL_MS", "250", 1);
    ::setenv("GRPC_ASR_MAX_CHANNELS", "4", 1);
    const Config tuned = load_config_from_env();
    require(tuned.min_window_seconds == 20, "explicit min_window_seconds");
    require(tuned.window_stall_ms == 250, "explicit window_stall_ms");
    require(tuned.max_channels == 4, "explicit max_channels");

    clear_env();
    ::setenv("GRPC_ASR_WINDOW_SECONDS", "20", 1);
    ::setenv("GRPC_ASR_MIN_WINDOW_SECONDS", "30", 1);
    bool inverted_rejected = false;
    try {
        (void)load_config_from_env();
    } catch (const std::invalid_argument& error) {
        inverted_rejected = std::string(error.what()).contains("GRPC_ASR_MIN_WINDOW_SECONDS");
    }
    require(inverted_rejected, "min_window_seconds above window_seconds fails loud");
    require(rejects("GRPC_ASR_MAX_CHANNELS", "0"), "zero max_channels fails loud");
    require(rejects("GRPC_ASR_MAX_CHANNELS", "17"), "above-cap max_channels fails loud");
}

void verify_metrics_and_remote_allowlist() {
    clear_env();
    ::setenv("GRPC_ASR_METRICS_ADDRESS", "127.0.0.1:0", 1);
    ::setenv("GRPC_ASR_REMOTE_ALLOWED_HOSTS", " whisper:8000 , api.example.com , [::1]:9000 ", 1);
    const Config config = load_config_from_env();
    require(config.metrics_address == "127.0.0.1:0", "metrics address parsed");
    require(config.remote_allowed_hosts.size() == 3 &&
                config.remote_allowed_hosts[0] == "whisper:8000" &&
                config.remote_allowed_hosts[1] == "api.example.com" &&
                config.remote_allowed_hosts[2] == "[::1]:9000",
            "remote allowlist trimmed and split");

    clear_env();
    ::setenv("GRPC_ASR_REMOTE_ALLOWED_HOSTS", "", 1);
    require(load_config_from_env().remote_allowed_hosts.empty(),
            "empty GRPC_ASR_REMOTE_ALLOWED_HOSTS disables remote cleanly");

    require(rejects("GRPC_ASR_METRICS_ADDRESS", "9090"), "port-only metrics address fails loud");
    require(rejects("GRPC_ASR_METRICS_ADDRESS", "0.0.0.0:99999"),
            "out-of-range metrics port fails loud");
    require(rejects("GRPC_ASR_REMOTE_ALLOWED_HOSTS", " , "),
            "blank non-empty remote allowlist fails loud");
    require(rejects("GRPC_ASR_REMOTE_ALLOWED_HOSTS", "https://api.example.com"),
            "scheme in remote allowlist fails loud");
    require(rejects("GRPC_ASR_REMOTE_ALLOWED_HOSTS", "api.example.com:70000"),
            "bad port in remote allowlist fails loud");
}

// GRPC_ASR_AUDIO_EVENT_MODELS: off unless set, a trimmed list when set.
// Whether an id is a model this build can run is the model loader's
// question (it knows the catalogue); the configuration only refuses what no
// catalogue could make sense of.
void verify_audio_event_models() {
    clear_env();
    require(load_config_from_env().audio_event_models.empty(),
            "no audio event model is loaded unless one is named");
    ::setenv("GRPC_ASR_AUDIO_EVENT_MODELS", "", 1);
    require(load_config_from_env().audio_event_models.empty(),
            "an empty GRPC_ASR_AUDIO_EVENT_MODELS turns tagging off cleanly");
    ::setenv("GRPC_ASR_AUDIO_EVENT_MODELS", " ced-base , ced-tiny ,", 1);
    const Config config = load_config_from_env();
    require(config.audio_event_models.size() == 2 && config.audio_event_models[0] == "ced-base" &&
                config.audio_event_models[1] == "ced-tiny",
            "audio event models trimmed and split, first one first");
    require(rejects("GRPC_ASR_AUDIO_EVENT_MODELS", " , "),
            "a list naming no audio event model fails loud");
    require(rejects("GRPC_ASR_AUDIO_EVENT_MODELS", "ced-tiny,ced-base,ced-tiny"),
            "an audio event model named twice fails loud");
}

// GRPC_ASR_SPEAKER_EMBEDDING_MODELS follows the same rules and is its own
// list: naming a model in one does not load it for the other.
void verify_speaker_embedding_models() {
    clear_env();
    require(load_config_from_env().speaker_embedding_models.empty(),
            "no speaker embedding model is loaded unless one is named");
    ::setenv("GRPC_ASR_SPEAKER_EMBEDDING_MODELS", "", 1);
    require(load_config_from_env().speaker_embedding_models.empty(),
            "an empty GRPC_ASR_SPEAKER_EMBEDDING_MODELS turns embeddings off cleanly");
    ::setenv("GRPC_ASR_SPEAKER_EMBEDDING_MODELS", " ecapa-voxceleb ,", 1);
    ::setenv("GRPC_ASR_AUDIO_EVENT_MODELS", "ced-tiny", 1);
    const Config config = load_config_from_env();
    require(config.speaker_embedding_models.size() == 1 &&
                config.speaker_embedding_models[0] == "ecapa-voxceleb",
            "speaker embedding models trimmed and split");
    require(config.audio_event_models.size() == 1 && config.audio_event_models[0] == "ced-tiny",
            "the two lists are separate");
    ::unsetenv("GRPC_ASR_AUDIO_EVENT_MODELS");
    require(rejects("GRPC_ASR_SPEAKER_EMBEDDING_MODELS", " , "),
            "a list naming no speaker embedding model fails loud");
    require(rejects("GRPC_ASR_SPEAKER_EMBEDDING_MODELS", "ecapa-voxceleb,ecapa-voxceleb"),
            "a speaker embedding model named twice fails loud");
}

// GRPC_ASR_LANGUAGE_ID_MODELS is the third list, under the same rules.
void verify_language_id_models() {
    clear_env();
    require(load_config_from_env().language_id_models.empty(),
            "no spoken language model is loaded unless one is named");
    ::setenv("GRPC_ASR_LANGUAGE_ID_MODELS", "", 1);
    require(load_config_from_env().language_id_models.empty(),
            "an empty GRPC_ASR_LANGUAGE_ID_MODELS turns language identification off cleanly");
    ::setenv("GRPC_ASR_LANGUAGE_ID_MODELS", " voxlingua107-ecapa ,", 1);
    ::setenv("GRPC_ASR_SPEAKER_EMBEDDING_MODELS", "ecapa-voxceleb", 1);
    const Config config = load_config_from_env();
    require(config.language_id_models.size() == 1 &&
                config.language_id_models[0] == "voxlingua107-ecapa",
            "spoken language models trimmed and split");
    require(config.speaker_embedding_models.size() == 1 &&
                config.speaker_embedding_models[0] == "ecapa-voxceleb" &&
                config.audio_event_models.empty(),
            "the three lists are separate");
    ::unsetenv("GRPC_ASR_SPEAKER_EMBEDDING_MODELS");
    require(rejects("GRPC_ASR_LANGUAGE_ID_MODELS", " , "),
            "a list naming no spoken language model fails loud");
    require(rejects("GRPC_ASR_LANGUAGE_ID_MODELS", "voxlingua107-ecapa,voxlingua107-ecapa"),
            "a spoken language model named twice fails loud");
}

// GRPC_ASR_AUDIO_EMBEDDING_MODELS is the fourth list, under the same rules.
void verify_audio_embedding_models() {
    clear_env();
    require(load_config_from_env().audio_embedding_models.empty(),
            "no audio embedding model is loaded unless one is named");
    ::setenv("GRPC_ASR_AUDIO_EMBEDDING_MODELS", "", 1);
    require(load_config_from_env().audio_embedding_models.empty(),
            "an empty GRPC_ASR_AUDIO_EMBEDDING_MODELS turns audio embeddings off cleanly");
    ::setenv("GRPC_ASR_AUDIO_EMBEDDING_MODELS", " clap-htsat-unfused ,", 1);
    ::setenv("GRPC_ASR_LANGUAGE_ID_MODELS", "voxlingua107-ecapa", 1);
    const Config config = load_config_from_env();
    require(config.audio_embedding_models.size() == 1 &&
                config.audio_embedding_models[0] == "clap-htsat-unfused",
            "audio embedding models trimmed and split");
    require(config.language_id_models.size() == 1 &&
                config.language_id_models[0] == "voxlingua107-ecapa" &&
                config.audio_event_models.empty() && config.speaker_embedding_models.empty(),
            "the four lists are separate");
    ::unsetenv("GRPC_ASR_LANGUAGE_ID_MODELS");
    require(rejects("GRPC_ASR_AUDIO_EMBEDDING_MODELS", " , "),
            "a list naming no audio embedding model fails loud");
    require(rejects("GRPC_ASR_AUDIO_EMBEDDING_MODELS", "clap-htsat-unfused,clap-htsat-unfused"),
            "an audio embedding model named twice fails loud");
}

// GRPC_ASR_AUDIO_CAPTION_MODELS is the fifth list, under the same rules.
void verify_audio_caption_models() {
    clear_env();
    require(load_config_from_env().audio_caption_models.empty(),
            "no audio caption model is loaded unless one is named");
    ::setenv("GRPC_ASR_AUDIO_CAPTION_MODELS", "", 1);
    require(load_config_from_env().audio_caption_models.empty(),
            "an empty GRPC_ASR_AUDIO_CAPTION_MODELS turns captions off cleanly");
    ::setenv("GRPC_ASR_AUDIO_CAPTION_MODELS", " qwen3-omni-captioner ,", 1);
    ::setenv("GRPC_ASR_AUDIO_EMBEDDING_MODELS", "clap-htsat-unfused", 1);
    const Config config = load_config_from_env();
    require(config.audio_caption_models.size() == 1 &&
                config.audio_caption_models[0] == "qwen3-omni-captioner",
            "audio caption models trimmed and split");
    require(config.audio_embedding_models.size() == 1 &&
                config.audio_embedding_models[0] == "clap-htsat-unfused" &&
                config.audio_event_models.empty() && config.speaker_embedding_models.empty() &&
                config.language_id_models.empty(),
            "the five lists are separate");
    ::unsetenv("GRPC_ASR_AUDIO_EMBEDDING_MODELS");
    require(rejects("GRPC_ASR_AUDIO_CAPTION_MODELS", " , "),
            "a list naming no audio caption model fails loud");
    require(rejects("GRPC_ASR_AUDIO_CAPTION_MODELS", "qwen3-asr-0.6b,qwen3-asr-0.6b"),
            "an audio caption model named twice fails loud");
}

}  // namespace

int main() {
    try {
        verify_audio_event_models();
        verify_speaker_embedding_models();
        verify_language_id_models();
        verify_audio_embedding_models();
        verify_audio_caption_models();
        verify_defaults();
        verify_overrides();
        verify_models_list();
        verify_rejects();
        verify_openvino_mode();
        verify_word_provenance_switch();
        verify_queue_timeout();
        verify_metrics_can_be_disabled();
        verify_warmup_and_openvino_cache();
        verify_window_and_channel_knobs();
        verify_metrics_and_remote_allowlist();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("config-test passed");
    return 0;
}
