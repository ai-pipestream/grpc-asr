#include "engine/audio_model_catalog.h"

#include <openssl/evp.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace asr::engine {

namespace {

// Licences and hashes were read from each model's Hugging Face page and
// files on 2026-12-08. scripts/fetch-audio-models.sh carries the same pins;
// tests/audio_model_catalog_test.cpp fails when the two disagree.
//
// CED (Dinkel et al., "CED: Consistent ensemble distillation for audio
// tagging", arXiv 2308.11957): ViT audio taggers over 64-bin log-mel
// patches, 527 AudioSet classes. Weights Apache-2.0 (model cards of
// mispeech/ced-*), trained on AudioSet.
//
// ECAPA-TDNN (Desplanques et al., "ECAPA-TDNN: Emphasized Channel
// Attention, Propagation and Aggregation in TDNN Based Speaker
// Verification", arXiv 2005.07143) as trained and published by SpeechBrain:
// a 192-value speaker embedding from 80 mel bands. Weights Apache-2.0
// (model card of speechbrain/spkrec-ecapa-voxceleb), trained on VoxCeleb1
// and VoxCeleb2. The file is a PyTorch checkpoint, read as data only
// (src/engine/torch_checkpoint.h).
//
// The VoxLingua107 spoken language classifier (Valk and Alumäe, "VoxLingua107:
// a Dataset for Spoken Language Recognition", arXiv 2011.12998) as trained
// and published by SpeechBrain: the same ECAPA-TDNN over 60 mel bands with
// a classifier over 107 languages on its 256-value embedding. Weights
// Apache-2.0 (model card of speechbrain/lang-id-voxlingua107-ecapa), trained
// on VoxLingua107. The encoder and the classifier are two checkpoints; the
// config file is the publisher's list of the languages.
//
// CLAP (Wu et al., "Large-scale Contrastive Language-Audio Pretraining with
// Feature Fusion and Keyword-to-Caption Augmentation", arXiv 2211.06687) as
// published by LAION: the HTSAT audio tower (a Swin transformer over a
// 64-band mel spectrogram of 48 kHz audio) and its projection to the 512
// values the audio shares with the model's text tower. Weights Apache-2.0
// (model card of laion/clap-htsat-unfused), trained on LAION-Audio-630K.
// The file is a PyTorch checkpoint, read as data only; it also holds the
// text tower, which this build does not load.
//
// Qwen3-Omni-30B-A3B-Captioner (Alibaba Qwen; the model family is described
// in the publisher's "Qwen3-Omni Technical Report"): Qwen's audio encoder
// in front of the Qwen3 30B-A3B text model, fine-tuned to describe audio in
// words. The publisher's repository holds the weights as safetensors for
// PyTorch; the runtime here is llama.cpp, which reads GGUF, and the
// publisher has released no GGUF of this model. The pin is therefore a
// conversion made by a third party with llama.cpp's own converter
// (presencesw/Qwen3-Omni-30B-A3B-Captioner-GGUF: the text model at 4 bits,
// Q4_K_M, and the audio encoder with its projection, which llama.cpp calls
// the mmproj and which is the entry's head file). Licence Apache-2.0: the
// publisher's model card names it (license_name: apache-2.0) and the
// conversion's card repeats it. About 21 GiB on a device.
//
// Qwen3-ASR-0.6B (Alibaba Qwen), as converted and published by ggml-org
// (ggml-org/Qwen3-ASR-0.6B-GGUF, Apache-2.0): the same construction at a
// small fraction of the size, trained to write what is spoken. It is here
// as the stand-in of the caption task (AudioModelCatalogEntry::stand_in): what the
// tests run, and what proves the caption runtime on a device the captioner
// does not fit.
constexpr std::array<AudioModelCatalogEntry, 9> kCatalog{{
    {
        .id = "ced-tiny",
        .task = AudioModelTask::kEventTags,
        .repository = "mispeech/ced-tiny",
        .revision = "ace276d29dd0bb3f3517b0fa8cf300738c409019",
        .weights_file = "model.safetensors",
        .weights_sha256 = "0e086f0cd62814c6def89001f3f25193f75955696f6975ef6800af31d00d6dd7",
        .config_file = "config.json",
        .config_sha256 = "3a060c57c28b8138cf66bbab2c0dcab79f07c871b600f52a06f2652bf3cad2bd",
        .head_file = "",
        .head_sha256 = "",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "AudioSet",
    },
    {
        .id = "ced-mini",
        .task = AudioModelTask::kEventTags,
        .repository = "mispeech/ced-mini",
        .revision = "26c3ebcae85d4330f4fc26763f029539a3afcda0",
        .weights_file = "model.safetensors",
        .weights_sha256 = "e4070d02ca53ec7a1df83bbf779a0e70bc2bbc0a9bacde6330e1dc37c990b215",
        .config_file = "config.json",
        .config_sha256 = "4036cba16f3759f5588e731029327969ff30a475fe23268fa698530cd7fd10ea",
        .head_file = "",
        .head_sha256 = "",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "AudioSet",
    },
    {
        .id = "ced-small",
        .task = AudioModelTask::kEventTags,
        .repository = "mispeech/ced-small",
        .revision = "06bb40c5ec089e96867ebc5246be02441f4a71e4",
        .weights_file = "model.safetensors",
        .weights_sha256 = "a495e319a620dec4c8b7ca7bb927667ed68169a9efc1a943ccbf5d5c6f9c0c71",
        .config_file = "config.json",
        .config_sha256 = "8b76f3ed8b7a443cbcc7d124d23c7faf222e690f338e4753920697282978cac9",
        .head_file = "",
        .head_sha256 = "",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "AudioSet",
    },
    {
        .id = "ced-base",
        .task = AudioModelTask::kEventTags,
        .repository = "mispeech/ced-base",
        .revision = "db3e14a8db4c21b56b165261c39649741a900e7f",
        .weights_file = "model.safetensors",
        .weights_sha256 = "314935693ed1dcef07576ca0c41277c51c642f3847bc5eb03918c5277eb79af9",
        .config_file = "config.json",
        .config_sha256 = "ac55e3cecfd75f3cd2e1b1a22ad3f74b4b197655efd7e3a14dd5228293b32dfb",
        .head_file = "",
        .head_sha256 = "",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "AudioSet",
    },
    {
        .id = "ecapa-voxceleb",
        .task = AudioModelTask::kSpeakerEmbedding,
        .repository = "speechbrain/spkrec-ecapa-voxceleb",
        .revision = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
        .weights_file = "embedding_model.ckpt",
        .weights_sha256 = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
        .config_file = "",
        .config_sha256 = "",
        .head_file = "",
        .head_sha256 = "",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "VoxCeleb1 and VoxCeleb2",
    },
    {
        .id = "voxlingua107-ecapa",
        .task = AudioModelTask::kLanguageId,
        .repository = "speechbrain/lang-id-voxlingua107-ecapa",
        .revision = "0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9",
        .weights_file = "embedding_model.ckpt",
        .weights_sha256 = "ab750d5c06d713477045fa798fab5d33e959dbc0dfe4de510a9a47844c79a19a",
        .config_file = "label_encoder.txt",
        .config_sha256 = "9f566d83c4f19168be4a0bf86c0c7dac7d3264a95105bcbf33a7c32b83ccc17f",
        .head_file = "classifier.ckpt",
        .head_sha256 = "a50d9024ff58d317031c9787d4c6c614d454a87a8ef32f9d36338cd3ff57adbc",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "VoxLingua107",
    },
    {
        .id = "clap-htsat-unfused",
        .task = AudioModelTask::kAudioEmbedding,
        .repository = "laion/clap-htsat-unfused",
        .revision = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
        .weights_file = "pytorch_model.bin",
        .weights_sha256 = "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb",
        .config_file = "",
        .config_sha256 = "",
        .head_file = "",
        .head_sha256 = "",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "LAION-Audio-630K",
    },
    {
        .id = "qwen3-omni-captioner",
        .task = AudioModelTask::kAudioCaption,
        .repository = "presencesw/Qwen3-Omni-30B-A3B-Captioner-GGUF",
        .revision = "99db9183f4063d8664eb2124f3a1a26590a4ac94",
        .weights_file = "Qwen3-Omni-30B-A3B-Captioner-Q4_K_M.gguf",
        .weights_sha256 = "f6b443caefee34c82edc51278bbd410ad58146baf6fca53d09035322300034cf",
        .config_file = "",
        .config_sha256 = "",
        .head_file = "mmproj-Qwen3-Omni-30B-A3B-Captioner-BF16.gguf",
        .head_sha256 = "81d4d92662eb7f387f09b0a6679e945bf61dd0f2ef5ab8d36be6cc9580bb6252",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "not stated by the publisher",
    },
    {
        .id = "qwen3-asr-0.6b",
        .task = AudioModelTask::kAudioCaption,
        .repository = "ggml-org/Qwen3-ASR-0.6B-GGUF",
        .revision = "b98bf4381df3b400b929dcaff0dc83b6dafe221b",
        .weights_file = "Qwen3-ASR-0.6B-Q8_0.gguf",
        .weights_sha256 = "05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d",
        .config_file = "",
        .config_sha256 = "",
        .head_file = "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
        .head_sha256 = "3b5e371a03e7d14bc1b5a66f38ff3c5eec3a99b3f96deb72b3814da9adafb16d",
        .license = "Apache-2.0",
        .non_commercial = false,
        .training_data = "not stated by the publisher",
        .stand_in = true,
    },
}};

}  // namespace

std::string AudioModelCatalogEntry::source_url() const {
    return "https://huggingface.co/" + std::string(repository) + "/tree/" + std::string(revision);
}

std::string AudioModelCatalogEntry::download_url(std::string_view file) const {
    return "https://huggingface.co/" + std::string(repository) + "/resolve/" +
           std::string(revision) + "/" + std::string(file);
}

std::span<const AudioModelCatalogEntry> audio_model_catalog() {
    return kCatalog;
}

const AudioModelCatalogEntry* find_audio_model(std::string_view id) {
    for (const AudioModelCatalogEntry& entry : kCatalog) {
        if (entry.id == id) {
            return &entry;
        }
    }
    return nullptr;
}

std::string audio_model_ids(AudioModelTask task) {
    std::string ids;
    for (const AudioModelCatalogEntry& entry : kCatalog) {
        if (entry.task == task) {
            ids += (ids.empty() ? "" : ", ") + std::string(entry.id);
        }
    }
    return ids;
}

std::string sha256_file_hex(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::invalid_argument("cannot open " + path);
    }
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),
                                                                 &EVP_MD_CTX_free);
    if (ctx == nullptr || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("SHA-256 is not available");
    }
    std::vector<char> buffer(1 << 20);
    while (file) {
        file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = file.gcount();
        if (got > 0 && EVP_DigestUpdate(ctx.get(), buffer.data(), static_cast<size_t>(got)) != 1) {
            throw std::runtime_error("SHA-256 failed over " + path);
        }
    }
    if (file.bad()) {
        throw std::invalid_argument("cannot read " + path);
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest.data(), &length) != 1) {
        throw std::runtime_error("SHA-256 failed over " + path);
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(length * 2);
    for (unsigned int i = 0; i < length; i++) {
        hex.push_back(kHex[digest[i] >> 4]);
        hex.push_back(kHex[digest[i] & 0x0F]);
    }
    return hex;
}

std::string audio_model_dir(const std::string& models_dir, std::string_view id) {
    return (std::filesystem::path(models_dir) / "audio" / id).string();
}

}  // namespace asr::engine
