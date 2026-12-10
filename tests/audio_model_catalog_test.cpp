// The audio model catalogue and the download script pin the same files.
//
// The server loads a weights file only when its SHA-256 is the one in
// src/engine/audio_model_catalog.cpp; scripts/fetch-audio-models.sh
// downloads a file only from the revision, and keeps it only with the
// SHA-256, on its own list. If the two lists drift apart, an operator
// accepts a licence and downloads a file the server then refuses. This test
// reads the script (GRPC_ASR_FETCH_AUDIO_MODELS_SCRIPT) and fails on any
// difference. Needs no model and no network.

#include "engine/audio_model_catalog.h"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"

using asr::engine::audio_model_catalog;
using asr::engine::AudioModelCatalogEntry;
using asr::engine::AudioModelTask;

namespace {

bool is_lower_hex(std::string_view text, size_t length) {
    return text.size() == length && std::ranges::all_of(text, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

void verify_catalogue() {
    const auto catalogue = audio_model_catalog();
    require(!catalogue.empty(), "the catalogue names at least one model");
    std::map<std::string, int> seen;
    for (const AudioModelCatalogEntry& entry : catalogue) {
        const std::string id(entry.id);
        require(++seen[id] == 1, id + " is listed once");
        require(asr::engine::find_audio_model(id) == &entry, id + " is found by id");
        // Pinned to a commit, never a branch: "main" would let the bytes
        // behind a licence statement change.
        require(is_lower_hex(entry.revision, 40), id + " is pinned to a full commit id");
        require(is_lower_hex(entry.weights_sha256, 64), id + " pins its weights' SHA-256");
        // A model has a config file with a pinned digest, or neither.
        require(entry.config_file.empty() ? entry.config_sha256.empty()
                                          : is_lower_hex(entry.config_sha256, 64),
                id + " pins its config's SHA-256 when it has a config");
        require(!entry.license.empty() && !entry.training_data.empty(),
                id + " states its licence and training data");
        require(entry.head_file.empty() ? entry.head_sha256.empty()
                                        : is_lower_hex(entry.head_sha256, 64),
                id + " pins its head's SHA-256 when it has a head");
        for (const std::string_view file :
             {entry.weights_file, entry.config_file, entry.head_file}) {
            require(!file.contains('/') && !file.starts_with('.'), id + " names plain files");
        }
        require(entry.weights_file != entry.config_file && entry.weights_file != entry.head_file &&
                    (entry.head_file.empty() || entry.head_file != entry.config_file),
                id + " names each file once");
        require(entry.source_url() == "https://huggingface.co/" + std::string(entry.repository) +
                                          "/tree/" + std::string(entry.revision),
                id + " source_url");
        require(entry.download_url(entry.weights_file) ==
                    "https://huggingface.co/" + std::string(entry.repository) + "/resolve/" +
                        std::string(entry.revision) + "/" + std::string(entry.weights_file),
                id + " download_url");
        // A licence that forbids commercial use is flagged; the SPDX ids
        // that do so all carry "NC".
        require(entry.non_commercial == entry.license.contains("NC"),
                id + ": non_commercial matches the licence id " + std::string(entry.license));
    }
    require(asr::engine::find_audio_model("ced-base") != nullptr, "ced-base is known");
    require(asr::engine::find_audio_model("") == nullptr &&
                asr::engine::find_audio_model("CED-BASE") == nullptr &&
                asr::engine::find_audio_model("ced-base ") == nullptr,
            "ids match exactly");
    const std::string ids = asr::engine::audio_model_ids(AudioModelTask::kEventTags);
    require(ids.contains("ced-tiny") && ids.contains("ced-base") && !ids.contains("ecapa"),
            "ids are listed by task: " + ids);
    require(asr::engine::audio_model_ids(AudioModelTask::kSpeakerEmbedding) == "ecapa-voxceleb",
            "the speaker embedding models are listed");
    require(asr::engine::audio_model_ids(AudioModelTask::kLanguageId) == "voxlingua107-ecapa",
            "the spoken language models are listed");
    require(asr::engine::audio_model_ids(AudioModelTask::kAudioEmbedding) == "clap-htsat-unfused",
            "the audio embedding models are listed");
    require(asr::engine::audio_model_ids(AudioModelTask::kAudioCaption) ==
                "qwen3-omni-captioner, qwen3-asr-0.6b",
            "the audio caption models are listed");
    // A stand-in is marked, and only the small caption model is one.
    for (const AudioModelCatalogEntry& entry : audio_model_catalog()) {
        require(entry.stand_in == (entry.id == "qwen3-asr-0.6b"),
                std::string(entry.id) + ": the stand-in mark");
        // A caption model is two GGUF files: the text model and the audio
        // encoder with its projection.
        if (entry.task == AudioModelTask::kAudioCaption) {
            require(entry.weights_file.ends_with(".gguf") && entry.head_file.ends_with(".gguf") &&
                        entry.head_file.starts_with("mmproj-") && entry.config_file.empty(),
                    std::string(entry.id) + " pins a text model and an audio encoder");
        }
    }
}

// The "pin a|b|c..." lines of the script, split on '|'.
std::vector<std::vector<std::string>> script_pins(const std::string& script) {
    std::vector<std::vector<std::string>> pins;
    std::istringstream lines(script);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.starts_with("pin ")) {
            continue;
        }
        std::vector<std::string> fields;
        std::istringstream row(line.substr(4));
        std::string field;
        while (std::getline(row, field, '|')) {
            fields.push_back(field);
        }
        pins.push_back(std::move(fields));
    }
    return pins;
}

void verify_script(const std::string& path) {
    const std::string script = slurp(path);
    require(!script.empty(), "the download script is at " + path);
    const auto pins = script_pins(script);
    const auto catalogue = audio_model_catalog();
    require(pins.size() == catalogue.size(),
            "the script pins " + std::to_string(pins.size()) + " models, the catalogue " +
                std::to_string(catalogue.size()));
    for (size_t i = 0; i < catalogue.size(); i++) {
        const AudioModelCatalogEntry& entry = catalogue[i];
        const std::vector<std::string>& pin = pins[i];
        const std::string id(entry.id);
        require(pin.size() == 13, id + ": the script's pin has thirteen fields");
        const auto same = [&](size_t field, std::string_view expected, const char* what) {
            require(pin[field] == expected, id + ": the script's " + what + " is '" + pin[field] +
                                                "', the catalogue's '" + std::string(expected) +
                                                "'");
        };
        same(0, entry.id, "id");
        same(1, entry.repository, "repository");
        same(2, entry.revision, "revision");
        same(3, entry.weights_file, "weights file");
        same(4, entry.weights_sha256, "weights SHA-256");
        same(5, entry.config_file, "config file");
        same(6, entry.config_sha256, "config SHA-256");
        same(7, entry.head_file, "head file");
        same(8, entry.head_sha256, "head SHA-256");
        same(9, entry.license, "licence");
        same(10, entry.non_commercial ? "true" : "false", "non-commercial mark");
        same(12, entry.stand_in ? "true" : "false", "stand-in mark");
    }
    // The script asks before it downloads, and has a separate flag for a
    // non-commercial licence.
    require(script.contains("Type OK to accept the licence and download"),
            "the script asks for an OK");
    require(script.contains("--accept-non-commercial-license") &&
                script.contains("NON-COMMERCIAL USE ONLY"),
            "the script marks non-commercial models");
}

void verify_hashing() {
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-audio-model-catalog-test-" +
                                        std::to_string(::getpid()));
    std::filesystem::create_directories(work);
    {
        std::ofstream(work / "abc") << "abc";
        std::ofstream(work / "empty");
        // Longer than the read buffer, so the digest spans several updates.
        std::ofstream big(work / "big", std::ios::binary);
        big << std::string(3 * 1024 * 1024 + 17, 'a');
    }
    const std::string abc = asr::engine::sha256_file_hex((work / "abc").string());
    const std::string empty = asr::engine::sha256_file_hex((work / "empty").string());
    const std::string big = asr::engine::sha256_file_hex((work / "big").string());
    bool refused = false;
    try {
        (void)asr::engine::sha256_file_hex((work / "absent").string());
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    std::filesystem::remove_all(work);
    require(abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "SHA-256 of \"abc\" (FIPS 180-2 vector), got " + abc);
    require(empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "SHA-256 of nothing, got " + empty);
    require(big == "8cb91458835f2fefeb12cf01e67a7ea18523a0567d4835a974dc04c2ddbb955b",
            "SHA-256 of 3145745 times 'a', got " + big);
    require(refused, "a missing file is refused, not hashed as empty");

    require(asr::engine::audio_model_dir("/models", "ced-base") == "/models/audio/ced-base",
            "audio models live under <models_dir>/audio/<id>");
}

}  // namespace

int main() {
    const char* script = env_or_null("GRPC_ASR_FETCH_AUDIO_MODELS_SCRIPT");
    try {
        verify_catalogue();
        verify_hashing();
        require(script != nullptr, "GRPC_ASR_FETCH_AUDIO_MODELS_SCRIPT names the download script");
        verify_script(script);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("audio-model-catalog-test: ok");
    return 0;
}
